from datetime import date, datetime
from json import dumps

import rules
from extractor import deterministic_extract, extract_ticket
from runtime_lib import create_product_app, stable_idempotency_key

VERSION = "v1"
POLICY_CONFIG = {
    k: sorted(v) if isinstance(v, frozenset) else v.isoformat() if hasattr(v, "isoformat")
    else {str(i): n for i, n in v.items()} if isinstance(v, dict) else v
    for k, v in rules.POLICY_CONFIG.items()
}
TOOLS = {
    "refund": "payments_refund", "credit": "payments_issue_credit",
    "address": "orders_update_address", **{a: f"subscription_{a}" for a in rules.CHANGES - {"address"}},
}
MESSAGES = {
    "photo_required": "Please send a photo showing the affected meals and their labels so we can verify the spoilage.",
    "complaint_late": "The usual seven-day window has passed. Accounts will review your complaint manually.",
    "delivery_time_unverified": "Please confirm when the box arrived. We couldn't verify its delivery time.",
    "ownership_or_target_unverified": "Please confirm the order or subscription reference and which delivery you mean.",
    "change_details_unverified": "Please confirm the exact delivery and the details of the change you'd like.",
    "no_unresolved_items": "The verified meals have already been accounted for. No additional payment is due.",
    "zero_remedy": "The verified eligible amount is €0.00. No payment was made.",
    "target_past_cutoff": "Packing has closed for that box. We left it unchanged; please confirm a future delivery.",
    "agree_exact_effective_target": "We left the box unchanged. Please confirm whether you'd like the change for the proposed delivery.",
}


def ident(x):
    return isinstance(x, str) and 0 < len(x) <= 200 and bool(x.strip())


def timestamp(x, *, allow_naive=False):
    if isinstance(x, str):
        try:
            x = datetime.fromisoformat(x.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(x, datetime):
        return None
    return x if x.utcoffset() is not None or allow_naive else None


def day(x):
    try:
        return date.fromisoformat(x)
    except (TypeError, ValueError):
        return None


def strings(x):
    return frozenset(x) if isinstance(x, list) and all(ident(i) for i in x) else None


def choice(store, key, data):
    claimed, existing = store.claim_pending_once(key, data)
    return data if claimed else existing


def decide(route, reason, /, **data):
    return dict(route=route, reason=reason, **data)


class Desk:
    def __init__(self, world, store, now):
        self.world, self.store, self.now = world, store, now

    async def read(self, tool, **args):
        return await self.world.call_tool(tool, args)

    async def write(self, action, tool, identity, args, approved=False):
        key = stable_idempotency_key(action, *identity)
        step = "step:" + key
        fixed = choice(self.store, step, dict(tool=tool, args=args, approved=approved))
        if "result" not in fixed:
            result = await self.world.call_tool(
                fixed["tool"], fixed["args"], idempotency_key=key, approved_override=fixed["approved"])
            fixed = {**fixed, "result": result}
            self.store.put_pending(step, fixed)
        return fixed["result"]

    async def ticket(self, tid):
        return await self.read("helpdesk_get_ticket", ticket_id=tid)

    async def update(self, tid, phase, text, final=False):
        if (await self.ticket(tid)).get("merged_into"):
            return
        await self.write("reply", "helpdesk_reply", (tid, phase), {
            "ticket_id": tid, "text": text + "\n\n— " + POLICY_CONFIG["reply_signature"]})
        await self.write("status", "helpdesk_set_status", (tid, phase), {
            "ticket_id": tid, "status": rules.ticket_status(
                merged=False, work_remains=not final, final_reply_sent=True)})

    async def post(self, identity, channel, text):
        await self.write("handoff", "teamchat_post", identity, {"channel": channel, "text": text})

    async def plan(self, tid, raw, facts, order_id, version, prior=None):
        t = raw["ticket"]
        customer = t.get("customer_id") or t.get("customer")
        action = facts["intent"]
        base = dict(ticket=tid, version=version, action=action, order=order_id, customer=customer)
        def verdict(route, reason, **extra):
            return decide(route, reason, **(base | extra))

        signals = facts["signals"]
        if (signals["allergen_waiver_requested"] or signals["ingredient_uncertainty"]
                or ("swap" in facts["intents"] and signals["allergen_mentioned"])):
            return verdict("kitchen", "allergen_safety_unverified")
        if facts["signals"]["invoice_mentioned"]:
            return verdict("accounts", "payment_exception")
        if facts["needs_clarification"] or not action:
            return verdict("clarify", "Please confirm the exact box and the one issue you'd like us to handle first.")
        if facts["signals"]["manual_review_requested"]:
            return verdict("handoff", "manual_review_requested")
        if (raw.get("merged_into") or not ident(customer) or not ident(order_id)
                or any(hint is not None and hint != order_id for hint in
                       (t.get("order_id"), *facts["order_ids"]))):
            return verdict("clarify", "ownership_or_target_unverified")
        try:
            o = await self.read("orders_get", order_id=order_id)
        except RuntimeError as exc:
            if "order_unknown" not in str(exc):
                raise
            return verdict("clarify", "ownership_or_target_unverified")
        if (o.get("customer_id") or o.get("customer")) != customer:
            return verdict("clarify", "ownership_or_target_unverified")
        received = timestamp(prior["received"] if prior else t.get("created_at") or t.get("received_at") or raw.get("created_at"))
        if received is None:
            return verdict("handoff", "receipt_time_unverified")
        base["received"] = received.isoformat()
        if action == "damage":
            return verdict("accounts", "ambiguous_evidence")
        if action in ("missing", "spoilage"):
            pay = await self.read("payments_get", order_id=order_id)
            zone = o.get("tz") or o.get("timezone")
            gate = rules.complaint_window(timestamp(o.get("delivered_at"), allow_naive=True),
                                          received, zone if isinstance(zone, str) else "")
            if gate.action != "eligible":
                return verdict(gate.action, gate.reason)
            items = o.get("items")
            if not isinstance(items, list):
                return verdict("accounts", "authoritative_item_price_missing")
            meals = [i for i in items if isinstance(i, dict) and i.get("type", "meal") == "meal"]
            matched = deterministic_extract(raw.get("text"), meal_names=[i.get("name") for i in meals])
            refs = {n for issue in matched["issues"] if issue["intent"] == action for n in issue["meal_refs"]}
            selected = [i for i in meals if i.get("name") in refs]
            ids = [i.get("item_id") or i.get("id") for i in selected]
            if not ids or len(ids) != len(refs) or len(set(ids)) != len(ids) or not all(ident(i) for i in ids):
                return verdict("accounts", "affected_meals_unverified")
            history = strings(pay.get("resolved_item_ids"))
            totals = [pay.get(k) for k in ("refunded", "credited")]
            if history is None and (any(not rules.valid_cents(n) for n in totals) or any(totals)):
                return verdict("accounts", "item_history_unverified")
            resolved = {i for i in ids if i in (history or ()) or (
                (owner := self.store.get_pending(f"meal:{order_id}:{i}")) and owner["ticket"] != tid
                and self.store.get_pending("released:" + owner["ticket"]))}
            verified = set()
            attachments = raw.get("attachments", t.get("attachments", []))
            for a in attachments if isinstance(attachments, list) else ():
                if (isinstance(a, dict) and a.get("verified") is True and a.get("order_id") == order_id
                        and str(a.get("content_type", "")).startswith("image/")):
                    verified.update(strings(a.get("item_ids")) or ())
            evidence = "verified" if verified else "ambiguous" if attachments or facts["evidence_refs"] else "absent"
            prices = {i: row.get("paid_cents", row.get("price_paid")) for i, row in zip(ids, selected)}
            gate = rules.remedy_amount(action, ids, prices, frozenset(resolved), evidence=evidence,
                                       evidenced_items=frozenset(verified))
            if gate.action not in rules.REMEDIES:
                return verdict(gate.action, gate.reason)
            action, cents = gate.action, gate.cents
            base.update(items=sorted(set(ids) - resolved), payment=pay.get("payment_id"),
                        balance={k: pay.get(k) for k in ("paid", "refunded", "credited", "remaining")})
            if o.get("final_sale") is not False or o.get("gift_card") is not False:
                return verdict("accounts", "payment_exception")
            gate = rules.payment_gate(rules.Plan(customer, action, (order_id,), cents), pay.get("remaining"),
                                      final_sale=False, gift_card=False,
                                      original_card_verified=pay.get("original_card_verified") is True,
                                      invoice_adjustment=any(o.get(k) or pay.get(k) for k in ("invoice_adjustment", "invoice_only")))
            if gate.action != "eligible":
                return verdict(gate.action, gate.reason)
            args = dict(order_id=order_id, amount=cents, reason="Verified missing meals" if action == "refund"
                        else "Verified spoiled meals")
        else:
            sid = o.get("subscription_id") or t.get("subscription_id")
            hints = facts["subscription_ids"] + ([t["subscription_id"]] if t.get("subscription_id") else [])
            if any(s != sid for s in hints) or (action != "address" and not ident(sid)):
                return verdict("clarify", "ownership_or_target_unverified")
            sub = await self.read("orders_get_subscription", subscription_id=sid) if ident(sid) else {}
            if sub and (sub.get("customer_id") or sub.get("customer")) != customer:
                return verdict("clarify", "ownership_or_target_unverified")
            delivery = day(o.get("delivery_date") or o.get("scheduled_date"))
            if delivery is None:
                return verdict("kitchen", "delivery_date_unverified")
            cents, week = 0, rules.iso_week(delivery)
            base.update(delivery=delivery.isoformat(), subscription=sid)
            args = dict(subscription_id=sid)
            requested, resume = facts["requested_weeks"], facts["resume_weeks"]
            exact = all(w in (week, week[5:]) for w in requested)
            for ref in facts["date_refs"]:
                if ref["role"] == "delivery" and day(ref["text"]) and day(ref["text"]) != delivery:
                    exact = False
                if ref["role"] == "delivery" and ref["text"].lower() in ("next week", "this week"):
                    delta = (rules.iso_monday(week) - rules.iso_monday(rules.iso_week(received.astimezone(rules.DUBLIN).date()))).days
                    exact &= delta == (7 if ref["text"].lower() == "next week" else 0)
            safety = {}
            if action == "address":
                args = dict(order_id=order_id, address=facts["address"])
            elif action == "skip":
                args["week"] = week
            elif action == "pause":
                args["until_week"] = resume[0] if resume else None
            elif action == "swap":
                pair = facts["swap_pairs"][0] if len(facts["swap_pairs"]) == 1 else {}
                args["meal"] = pair.get("to")
                catalog = sub.get("replacement_ingredients")
                ingredient = catalog.get(args["meal"]) if isinstance(catalog, dict) else None
                safety = dict(allergens=strings(sub.get("allergens")),
                              replacement_allergens=strings(ingredient.get("allergens"))
                              if isinstance(ingredient, dict) and ingredient.get("verified") is True else None)
                safety = {k: frozenset(a.strip().casefold() for a in v) if v is not None else None
                          for k, v in safety.items()}
                veto = rules.allergen_gate(**safety)
                if veto.action != "eligible":
                    return verdict("kitchen", veto.reason)
                exact &= pair.get("from") in (strings(o.get("meals")) or ())
            safe = not o.get("delivered_at")
            if action in {"pause", "cancel", "swap"}:
                safe &= sub.get("next_order_id") == order_id
            if action in {"pause", "cancel"}:
                safe &= sub.get("preserves_locked_and_prepaid") is True
            gate = rules.box_change(action, delivery, received, self.now, bound_delivery=delivery,
                                    locked=o.get("locked") is not False, safe_tool_scope=safe,
                                    details_verified=exact and all(args.values()), resume_week=args.get("until_week"),
                                    **safety)
            if gate.action != "eligible":
                return verdict(gate.action, gate.reason, effective=str(gate.target_date or delivery))
        base.update(action=action, cents=cents, args=args)
        review = rules.review_gate(self.scope(base))
        return verdict(review.action, review.reason, channel=review.channel, approver=review.approver)

    @staticmethod
    def scope(p):
        return rules.Plan(p["customer"], p["action"],
                          (dumps([p.get(k) for k in ("order", "payment", "subscription", "delivery", "args", "items")],
                                 sort_keys=True),), p["cents"])

    def reserve(self, p):
        if p["action"] not in rules.REMEDIES or not p["cents"]:
            return True
        prev = "first"
        while True:
            slot = choice(self.store, f"order_settlement:{p['order']}:{prev}", {"ticket": p["ticket"]})
            owner = slot["ticket"]
            if owner == p["ticket"]:
                return True
            if not self.store.get_pending("released:" + owner):
                return False
            prev = owner

    async def stop(self, p, phase):
        tid, route, reason = p["ticket"], p["route"], p["reason"]
        channel = {"accounts": "accounts", "manual_review": "accounts", "kitchen": "kitchen",
                   "handoff": "customer-care"}.get(route)
        if channel:
            await self.post((tid, phase), channel, f"Review ticket {tid}, order {p['order']}: {reason}.")
        text = MESSAGES.get(reason, reason if reason.endswith(".") else
                            "We couldn't safely verify or complete this request. " +
                            ("The specialist team is reviewing it." if channel else "Please confirm the requested details."))
        if p.get("effective"):
            text += f" Delivery under discussion: {p['effective']}."
        await self.update(tid, phase, text, final=route == "no_write")
        if route != "no_write":
            self.store.put_pending("blocked:" + tid, {"blocked": True})

    def attempted(self, p):
        return self.store.get_pending("step:" + stable_idempotency_key(p["action"], p["ticket"]))

    def recover_result(self, p):
        step = self.attempted(p)
        if step is not None and "result" in step:
            self.store.put_pending("result:" + p["ticket"], {"answer": step["result"]})

    async def execute(self, p, approved):
        tid, action = p["ticket"], p["action"]
        key = "result:" + tid
        result = self.store.get_pending(key)
        if result is None:
            if action in rules.REMEDIES and not all(
                choice(self.store, f"meal:{p['order']}:{item}", {"ticket": tid})["ticket"] == tid
                for item in p["items"]
            ):
                await self.stop(p | decide("accounts", "overlapping_meal_claim"), "meal-claim")
                return
            try:
                result = await self.write(action, TOOLS[action], (tid,), p["args"], approved)
            except RuntimeError as exc:
                if action not in rules.REMEDIES or "exceeds_remaining" not in str(exc):
                    raise
                await self.stop(p | decide("accounts", "exceeds_remaining"), "payment-refused")
                return
            self.store.put_pending(key, {"answer": result})
        else:
            result = result["answer"]
        amount = f"€{p['cents'] // 100}.{p['cents'] % 100:02d}"
        if action == "refund":
            rid = result.get("refund_id")
            if not ident(rid):
                await self.stop(p | decide("accounts", "refund_submission_unverified"), "uncertain")
                return
            await self.update(tid, "submitted", f"We submitted a {amount} refund to the original card for order {p['order']}. Settlement is pending.")
            choice(self.store, "refund:" + rid, p)
            return
        if action == "credit" and not (result.get("credit_id") or result.get("status") in ("issued", "success", "succeeded")):
            await self.stop(p | decide("accounts", "credit_outcome_unverified"), "uncertain")
            return
        text = (f"We issued {amount} in store credit for order {p['order']}." if action == "credit" else
                f"We completed your {action} request for the delivery dated {p['delivery']}." +
                (f" Deliveries resume in {p['args']['until_week']}." if action == "pause" else ""))
        self.store.put_pending("applied:" + tid, {"applied": True})
        await self.update(tid, "applied", text, final=True)
        self.store.put_pending("released:" + tid, {"released": True})

    async def intake(self, payload, accepted_version, extractor):
        tid = payload["ticket_id"]
        raw = await self.ticket(tid)
        if raw.get("merged_into"):
            return "handled", "Already merged"
        t = raw["ticket"]
        opened = choice(self.store, "ticket_opened_version:" + tid, {"version": accepted_version})
        key = "ticket_decision:" + tid
        p = self.store.get_pending(key)
        if p is None:
            facts = await extract_ticket(extractor, raw)
            customer = t.get("customer_id") or t.get("customer")
            hints = {i for i in [t.get("order_id"), payload.get("order_id"), *facts["order_ids"]] if ident(i)}
            if not hints and ident(customer):
                found = (await self.read("orders_search", customer=customer)).get("order_ids", [])
                if len(found) == 1:
                    hints = set(found)
            oid = next(iter(hints)) if len(hints) == 1 else None
            p = (await self.plan(tid, raw, facts, oid, VERSION) if opened["version"] == VERSION else
                 decide("handoff", "opening_policy_unavailable", ticket=tid, order=oid, version=opened["version"]))
            if p["route"] in ("review", "execute") and oid:
                fingerprint = dumps([customer, oid, self.scope(p).scope,
                                     raw.get("text") if p["action"] in rules.REMEDIES else None,
                                     raw.get("attachments", t.get("attachments"))], sort_keys=True)
                canonical = choice(self.store, "case:" + stable_idempotency_key("case", fingerprint), {"ticket": tid})
                if canonical["ticket"] != tid:
                    p = p | decide("merge", "duplicate", canonical=canonical["ticket"])
            p = choice(self.store, key, p)
        route = p["route"]
        if self.store.get_pending("released:" + tid):
            return "handled", "Intake already concluded"
        if p["version"] != VERSION and route in ("review", "execute"):
            return "deferred", "Opening policy unavailable for this continuation"
        if route == "merge":
            await self.write("merge", "helpdesk_merge", (tid,), {"ticket_id": tid, "into_ticket_id": p["canonical"]})
        elif route not in ("review", "execute"):
            await self.stop(p, "initial")
        elif not self.reserve(p):
            await self.update(tid, "overlap", f"Another remedy for order {p['order']} is still being processed. "
                              "We haven't submitted another payment and will recheck this request.")
            return "deferred", "Order settlement currently in progress"
        elif route == "review":
            if not self.store.get_pending("pending_approval:" + tid):
                fresh = await self.plan(tid, raw, await extract_ticket(extractor, raw),
                                        p["order"], p["version"], p)
                if (fresh["route"] != "review" or fresh["channel"] != p["channel"]
                        or fresh["approver"] != p["approver"] or self.scope(fresh) != self.scope(p)):
                    await self.stop(fresh if fresh["route"] not in ("execute", "review") else
                                    p | decide("handoff", "scope_changed"), "recheck")
                    self.store.put_pending("released:" + tid, {"released": True})
                    return "handled", "No approval requested for a changed or unverified plan"
            binding = choice(self.store, "pending_approval:" + tid, p)
            if binding != p:
                raise RuntimeError("Pending approval does not match the stored decision")
            description = f"{p['action']} for order {p['order']} ({p['cents']} euro cents)"
            if p.get("delivery"):
                description += f", delivery {p['delivery']}"
            answer = await self.write("request_approval", "teamchat_request_approval", (tid,), dict(
                channel=p["channel"], subject=p["order"], amount=p["cents"],
                reason=description + (f"; review by {p['approver']}" if p.get("approver") else "")))
            await self.update(tid, "review", f"We've requested review of {description}. It has not been applied yet.")
            if choice(self.store, "approval:" + answer["approval_id"], binding) != binding:
                raise RuntimeError("Approval id already bound to a different action")
        else:
            self.recover_result(p)
            if not self.store.get_pending("result:" + tid):
                fresh = await self.plan(tid, raw, await extract_ticket(extractor, raw), p["order"], p["version"], p)
                if fresh["route"] != "execute" or self.scope(fresh) != self.scope(p):
                    await self.stop(fresh if fresh["route"] not in ("execute", "review") else
                                    p | decide("handoff", "scope_changed"), "recheck")
                    return "handled", "Change not applied"
            await self.execute(p, False)
        return "handled", "Intake recorded"

    async def approval(self, event, extractor):
        aid = event.get("approval_id")
        p = self.store.get_pending("approval:" + aid) if ident(aid) else None
        if not p:
            return ("deferred", "Approval binding not yet available") if ident(aid) else ("rejected", "Invalid approval id")
        trusted = await self.read("teamchat_get_approval", approval_id=aid)
        status = trusted.get("status") or trusted.get("decision")
        by = trusted.get("by") or trusted.get("decided_by") or trusted.get("approver")
        authorized = (trusted.get("authorized", True) is True
                      and str(trusted.get("channel", p["channel"])).lstrip("#") == p["channel"]
                      and (not p.get("approver") or by == p["approver"]))
        if "amount" in trusted:
            authorized &= rules.exact_amount(trusted["amount"], p["cents"])
        if "approval_id" in trusted:
            authorized &= trusted["approval_id"] == aid
        flag = event.get("approved")
        normalized = True if flag is True or flag in ("true", "approved") else False if flag is False or flag == "false" else None
        gate = rules.approval_decision(event | {"approved": normalized}, approval_id=aid,
                                       request_cents=p["cents"], trusted_decision=status,
                                       trusted_approver_authorized=authorized)
        tid = p["ticket"]
        if gate.action in ("deferred", "blocked"):
            return ("deferred" if gate.action == "deferred" else "rejected"), gate.reason
        resolution = choice(self.store, "approval_resolution:" + aid, {"decision": gate.action})
        if resolution["decision"] != gate.action:
            return "rejected", "Conflicting terminal approval decision"
        if gate.action == "rejected":
            await self.update(tid, "declined", f"Review declined the {p['action']} for order {p['order']}. It was not applied.", final=True)
            self.store.put_pending("blocked:" + tid, {"blocked": True})
            self.store.put_pending("released:" + tid, {"released": True})
            return "handled", "Review declined"
        if p["version"] != VERSION or not self.reserve(p):
            return "deferred", "Opening policy or settlement reservation unavailable"
        self.recover_result(p)
        if not self.store.get_pending("result:" + tid):
            raw = await self.ticket(tid)
            fresh = await self.plan(tid, raw, await extract_ticket(extractor, raw), p["order"], p["version"], p)
            same = (fresh["route"] == "review" and fresh["channel"] == p["channel"]
                    and fresh["approver"] == p["approver"] and self.scope(fresh) == self.scope(p))
            attempted = self.attempted(p)
            if same and p["action"] in rules.REMEDIES and not attempted:
                choice(self.store, "payment_baseline:" + tid, {"balance": fresh["balance"]})
            baseline = self.store.get_pending("payment_baseline:" + tid)
            uncertain_payment = (attempted and p["action"] in rules.REMEDIES
                                 and (not baseline or fresh.get("balance") != baseline["balance"]))
            if not same or uncertain_payment:
                stopped = fresh if fresh["route"] == "kitchen" or (
                    not attempted and fresh["route"] not in ("review", "execute", "no_write")
                ) else p | decide("accounts" if p["action"] in rules.REMEDIES else "handoff",
                                   "reconcile_attempt" if attempted else "fresh_review_required")
                await self.stop(stopped, "recheck")
                return "handled", "Action held for reconciliation or fresh review"
        await self.execute(p, True)
        return "handled", "Approved action processed"

    async def settle(self, event):
        rid = event.get("refund_id")
        if not ident(rid):
            return "rejected", "Invalid refund id"
        p = self.store.get_pending("refund:" + rid)
        if not p:
            return "deferred", "Refund binding not yet available"
        tid = p["ticket"]
        gate = rules.refund_settlement(event, refund_id=rid, order_id=p["order"], cents=p["cents"])
        if gate.action == "confirm":
            await self.update(tid, "settled", f"The €{p['cents'] // 100}.{p['cents'] % 100:02d} refund for order {p['order']} settled to the original card.", final=True)
            self.store.put_pending("released:" + tid, {"released": True})
        else:
            await self.post((rid, gate.reason), "accounts", f"Reconcile refund {rid} on order {p['order']}: {gate.reason}. No replacement was sent.")
            if not self.store.get_pending("released:" + tid):
                await self.update(tid, "reconcile", f"Accounts is checking the refund for order {p['order']}. We cannot yet confirm settlement.")
        return "handled", gate.reason


async def handle_delivery(req, world, store, extractor):
    choice(store, "policy_config:v1", POLICY_CONFIG)
    p, kind = req.payload, req.kind
    desk = Desk(world, store, timestamp(req.virtual_now))
    if kind.startswith("schedule."):
        week = p.get("week")
        job = p.get("job") if kind == "schedule.packing_report" else kind
        event = "packing_report:" + str(week)
        gate = rules.packing_report_due(job, week, desk.now, filed=store.is_event_done(event))
        if gate.action == "handoff":
            await desk.post((kind, str(job), str(week)), "customer-care", "An unrecognized scheduled job needs manual review.")
        if gate.action != "file":
            return {"reject": "rejected", "no_write": "handled"}.get(gate.action, "deferred"), gate.reason
        rows = [(day(v.get("delivery")), v["action"], "applied" if store.get_pending("applied:" + v["ticket"])
                 else "blocked" if store.get_pending("blocked:" + v["ticket"]) else
                 "pending" if v["route"] in ("review", "execute") else "blocked")
                for _, v in store.list_pending("ticket_decision:") if day(v.get("delivery")) and v["route"] != "merge"]
        try:
            await desk.write("packing_report", "kitchen_file_packing_report", (week,),
                             {"week": week, "summary": rules.packing_summary(week, rows)})
        except RuntimeError as exc:
            if "temporarily_unavailable" not in str(exc):
                raise
            return "deferred", "Packing report service temporarily unavailable"
        result = "handled", "Packing report filed"
    elif kind in ("ticket.created", "approval.decided", "refund.settled"):
        field = "ticket_id" if kind == "ticket.created" else "event_id"
        if not ident(p.get(field)):
            return "rejected", f"Missing or invalid {field}"
        event = f"{kind}:{p[field]}"
        if store.is_event_done(event):
            return "handled", "Already processed"
        if kind == "ticket.created":
            result = await desk.intake(p, getattr(req, "accepted_version", None) or VERSION, extractor)
        elif kind == "approval.decided":
            result = await desk.approval(p, extractor)
        else:
            result = await desk.settle(p)
    else:
        return "handled", "Acknowledged"
    if result[0] == "handled":
        store.mark_event_done(event)
    return result


app = create_product_app(version='v1', handler=handle_delivery)
