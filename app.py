from datetime import date, datetime, timedelta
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


def matches_delivery(text, delivery, received):
    text = text.casefold()
    local = received.astimezone(rules.DUBLIN).date()
    monday = local - timedelta(days=local.weekday())
    if text in ("today", "tomorrow", "yesterday"):
        return delivery == local + timedelta(days={"today": 0, "tomorrow": 1, "yesterday": -1}[text])
    if text in ("this week", "next week", "following week", "last week"):
        offset = {"this week": 0, "next week": 7, "following week": 7, "last week": -7}[text]
        return 0 <= (delivery - monday).days - offset < 7
    parts = text.split()
    if parts and parts[-1] in (delivery.strftime("%a").lower(), delivery.strftime("%A").lower()):
        offset = {"this": 0, "next": 7, "last": -7}.get(parts[0])
        return len(parts) == 1 or (offset is not None and 0 <= (delivery - monday).days - offset < 7)
    return day(text) == delivery


def strings(x):
    return frozenset(x) if isinstance(x, list) and all(ident(i) for i in x) else None


def choice(store, key, data):
    claimed, existing = store.claim_pending_once(key, data)
    return data if claimed else existing

def decide(route, reason, /, **data):
    return dict(route=route, reason=reason, **data)

def record(answer, name):
    nested = answer.get(name)
    return answer | nested if isinstance(nested, dict) else answer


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

    async def update(self, tid, phase, text, final=False, set_status=True):
        if (await self.ticket(tid)).get("merged_into"):
            return
        await self.write("reply", "helpdesk_reply", (tid, phase), {
            "ticket_id": tid, "text": text + "\n\n— " + POLICY_CONFIG["reply_signature"]})
        if set_status:
            await self.write("status", "helpdesk_set_status", (tid, phase), {
                "ticket_id": tid, "status": "solved" if final else "pending"})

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
        if signals["allergen_waiver_requested"] or signals["ingredient_uncertainty"]:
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
            o = record(await self.read("orders_get", order_id=order_id), "order")
        except RuntimeError as exc:
            if "order_unknown" not in str(exc):
                raise
            return verdict("clarify", "ownership_or_target_unverified")
        if (o.get("customer_id") or o.get("customer")) != customer or o.get("order_id", order_id) != order_id:
            return verdict("clarify", "ownership_or_target_unverified")
        received = timestamp((prior or {}).get("received") or t.get("received_at") or t.get("created_at")
                             or raw.get("received_at") or raw.get("created_at"))
        if received is None:
            return verdict("handoff", "receipt_time_unverified")
        base["received"] = received.isoformat()
        if action == "damage":
            return verdict("accounts", "ambiguous_evidence")
        if action in ("missing", "spoilage"):
            zone = o.get("tz") or o.get("timezone")
            gate = rules.complaint_window(timestamp(o.get("delivered_at"), allow_naive=True),
                                          received, zone if isinstance(zone, str) else "")
            if gate.action != "eligible":
                return verdict(gate.action, gate.reason)
            attachments = raw.get("attachments", t.get("attachments", []))
            if action == "spoilage" and not (attachments or facts["evidence_refs"]):
                return verdict("clarify", "photo_required")
            items = o.get("items", o.get("line_items"))
            if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
                return verdict("accounts", "authoritative_item_price_missing")
            meals = [i for i in items if i.get("type", "meal") == "meal"]
            matched = deterministic_extract(raw.get("text"), meal_names=[i.get("name") for i in meals])
            issues = [i for i in matched["issues"] if i["intent"] == action]
            refs = {n for issue in issues for n in issue["meal_refs"]}
            whole = action == "spoilage" and signals["whole_box_mentioned"] and not refs
            selected = meals if whole else [i for i in meals if i.get("name") in refs]
            ids = [i.get("item_id") or i.get("id") for i in selected]
            if (not ids or not all(ident(i) for i in ids) or len(set(ids)) != len(ids)
                    or (not whole and (len(ids) != len(refs) or any(not i["meal_refs"] for i in issues)))):
                return verdict("accounts", "affected_meals_unverified")
            base.update(issue=action, affected_items=sorted(ids))
            pay = record(await self.read("payments_get", order_id=order_id), "payment")
            balance = {k: pay.get(k, pay.get(k + "_cents")) for k in ("paid", "refunded", "credited", "remaining")}
            history = strings(pay.get("resolved_item_ids"))
            known = [r for _, r in self.store.list_pending("remedy_applied:") if r["order"] == order_id]
            totals = [balance["refunded"], balance["credited"]]
            if (pay.get("order_id", order_id) != order_id or
                    (history is None and ("resolved_item_ids" in pay or
                     not all(rules.valid_cents(n) for n in totals) or totals != [
                         sum(r["cents"] for r in known if r["action"] == a) for a in ("refund", "credit")]))):
                return verdict("accounts", "item_history_unverified")
            resolved = set(history or ()) | {item for r in known for item in r["items"]}
            verified = set()
            for a in attachments if isinstance(attachments, list) else ():
                if (isinstance(a, dict) and a.get("verified") is True and a.get("order_id") == order_id
                        and str(a.get("content_type", "")).startswith("image/")):
                    covered = strings(a.get("item_ids"))
                    if covered is not None:
                        verified.update(covered)
            evidence = "verified" if verified else "ambiguous" if attachments or facts["evidence_refs"] else "absent"
            prices = {i: row.get("paid_cents", row.get("price_paid_cents", row.get("price_paid")))
                      for i, row in zip(ids, selected)}
            gate = rules.remedy_amount(action, ids, prices, frozenset(resolved), evidence=evidence,
                                       evidenced_items=frozenset(verified))
            if gate.action not in rules.REMEDIES:
                return verdict(gate.action, gate.reason)
            action, cents = gate.action, gate.cents
            base.update(items=sorted(set(ids) - resolved), payment=pay.get("payment_id"), balance=balance)
            gate = rules.payment_gate(
                rules.Plan(customer, action, (order_id,), cents), balance["remaining"],
                final_sale=o.get("final_sale"), gift_card=o.get("gift_card"),
                original_card_verified=pay.get("original_card_verified", pay.get("original_card")) is True,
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
            sub = record(await self.read("orders_get_subscription", subscription_id=sid), "subscription") if ident(sid) else {}
            if ident(sid) and ((sub.get("customer_id") or sub.get("customer")) != customer
                               or sub.get("subscription_id", sid) != sid):
                return verdict("clarify", "ownership_or_target_unverified")
            delivery = day(o.get("delivery_date") or o.get("scheduled_date"))
            if delivery is None:
                return verdict("kitchen", "delivery_date_unverified")
            cents, week = 0, rules.iso_week(delivery)
            base.update(delivery=delivery.isoformat(), subscription=sid)
            args = dict(subscription_id=sid)
            requested, resume = facts["requested_weeks"], facts["resume_weeks"]
            exact = all(w in (week, week[5:]) for w in requested) and all(
                matches_delivery(ref["text"], delivery, received)
                for ref in facts["date_refs"] if ref["role"] == "delivery")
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
                veto = rules.allergen_gate(**safety)
                if veto.action != "eligible":
                    return verdict("kitchen", veto.reason)
                meals = strings(o.get("meals")) or strings(sub.get("meals")) or ()
                exact &= pair.get("from", "").casefold() in {meal.casefold() for meal in meals}
            safe = not o.get("delivered_at") and (action == "address" or o.get("subscription_id") == sid)
            if action in {"pause", "cancel", "swap"}:
                safe &= sub.get("next_order_id") == order_id
            if action in {"pause", "cancel"}:
                safe &= sub.get("preserves_locked_and_prepaid") is True
            gate = rules.box_change(action, delivery, received, self.now, bound_delivery=delivery,
                                    locked=o.get("locked") is not False, safe_tool_scope=safe,
                                    details_verified=all(args.values()), resume_week=args.get("until_week"), **safety)
            if gate.action != "eligible" or not exact:
                return verdict(gate.action if gate.action != "eligible" else "clarify",
                               gate.reason if gate.action != "eligible" else "agree_exact_effective_target",
                               effective=str(gate.target_date or delivery))
        base.update(action=action, cents=cents, args=args)
        review = rules.review_gate(self.scope(base))
        return verdict(review.action, review.reason, channel=review.channel, approver=review.approver)

    @staticmethod
    def scope(p):
        return rules.Plan(p["customer"], p["action"],
                          (dumps([p.get(k) for k in ("order", "payment", "subscription", "delivery", "args", "items")],
                                 sort_keys=True),), p["cents"])

    def reserve(self, p):
        prev = "first"
        while True:
            owner = choice(self.store, f"order_settlement:{p['order']}:{prev}", {"ticket": p["ticket"]})["ticket"]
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

    def release(self, p, *, applied=False):
        tid = p["ticket"]
        if applied and p["action"] in rules.REMEDIES:
            choice(self.store, "remedy_applied:" + tid, {
                k: p[k] for k in ("order", "action", "cents", "items")})
        self.store.put_pending("released:" + tid, {"released": True})

    async def hold(self, p, stopped, *, release):
        fixed = choice(self.store, "execution_hold:" + p["ticket"], {"plan": stopped, "release": release})
        await self.stop(fixed["plan"], "recheck")
        if fixed["release"]:
            self.release(p)
        return "handled", "Action held for reconciliation or fresh review"

    def attempted(self, p):
        return self.store.get_pending("step:" + stable_idempotency_key(p["action"], p["ticket"]))

    async def refund_pending(self, p):
        amount = f"€{p['cents'] // 100}.{p['cents'] % 100:02d}"
        await self.update(p["ticket"], "submitted",
                          f"We submitted a {amount} refund to the original card for order {p['order']}. Settlement is pending.")

    async def execute(self, p, approved):
        tid, action = p["ticket"], p["action"]
        try:
            result = await self.write(action, TOOLS[action], (tid,), p["args"], approved)
        except RuntimeError as exc:
            if action not in rules.REMEDIES or "exceeds_remaining" not in str(exc):
                raise
            return await self.hold(p, p | decide("accounts", "exceeds_remaining"), release=True)
        amount = f"€{p['cents'] // 100}.{p['cents'] % 100:02d}"
        if action == "refund":
            rid = result.get("refund_id")
            if not ident(rid):
                await self.stop(p | decide("accounts", "refund_submission_unverified"), "uncertain")
                return
            if choice(self.store, "refund:" + rid, p) != p:
                raise RuntimeError("Refund id already bound to a different submission")
            await self.refund_pending(p)
            return
        if action == "credit" and not (
            result.get("status") in ("issued", "success", "succeeded")
            or (result.get("status") is None and ident(result.get("credit_id")))
        ):
            await self.stop(p | decide("accounts", "credit_outcome_unverified"), "uncertain")
            return
        text = (f"We issued {amount} in store credit for order {p['order']}." if action == "credit" else
                f"We completed your {action} request for the delivery dated {p['delivery']}." +
                (f" Deliveries resume in {p['args']['until_week']}." if action == "pause" else ""))
        self.store.put_pending("applied:" + tid, {"applied": True})
        await self.update(tid, "applied", text, final=True)
        self.release(p, applied=True)

    async def intake(self, payload, accepted_version, extractor):
        tid = payload["ticket_id"]
        opened = choice(self.store, "ticket_opened_version:" + tid,
                        {"version": accepted_version, "receipt_fallback": self.now.isoformat()})
        raw = await self.ticket(tid)
        if raw.get("merged_into"):
            return "handled", "Already merged"
        t, key = raw["ticket"], "ticket_decision:" + tid
        p = self.store.get_pending(key)
        if p is None:
            if opened["version"] != VERSION:
                return "deferred", "Opening policy unavailable for intake"
            facts = await extract_ticket(extractor, raw)
            customer = t.get("customer_id") or t.get("customer")
            references = [t.get("order_id"), payload.get("order_id"), *facts["order_ids"]]
            hints = {i for i in references if ident(i)}
            if any(i is not None and not ident(i) for i in references):
                hints = set()
            elif not hints and ident(customer):
                found = (await self.read("orders_search", customer=customer))["order_ids"]
                if len(found) == 1 and ident(found[0]):
                    hints = {found[0]}
            oid = next(iter(hints)) if len(hints) == 1 else None
            receipt = (t.get("received_at") or t.get("created_at") or raw.get("received_at") or raw.get("created_at")
                       or opened.get("receipt_fallback"))
            p = choice(self.store, key, await self.plan(tid, raw, facts, oid, opened["version"],
                                                       {"received": receipt}))
        route = p["route"]
        if self.store.get_pending("released:" + tid):
            return "handled", "Intake already concluded"
        if p["version"] != VERSION and route in ("review", "execute"):
            return "deferred", "Opening policy unavailable for this continuation"
        if route in ("review", "execute") or (p.get("issue") and route == "no_write"):
            case = self.store.get_pending("ticket_case:" + tid)
            if case is None:
                issue = ([p["issue"], p["affected_items"]] if p.get("issue")
                         else [p["action"], self.scope(p).scope])
                fingerprint = dumps([p["customer"], p["order"], issue,
                                     raw.get("attachments", t.get("attachments")),
                                     deterministic_extract(raw.get("text"))["evidence_refs"]], sort_keys=True)
                canonical = choice(self.store, "case:" + stable_idempotency_key("case", fingerprint), {"ticket": tid})
                case = choice(self.store, "ticket_case:" + tid, canonical)
            if case["ticket"] != tid:
                p, route = p | {"canonical": case["ticket"]}, "merge"
        held = self.store.get_pending("execution_hold:" + tid)
        if held:
            return await self.hold(p, held["plan"], release=held["release"])
        if route == "merge":
            await self.write("merge", "helpdesk_merge", (tid,), {"ticket_id": tid, "into_ticket_id": p["canonical"]})
        elif route not in ("review", "execute"):
            await self.stop(p, "initial")
        elif not self.reserve(p):
            await self.update(tid, "overlap", f"Work on order {p['order']} is already in progress. "
                              "We haven't applied this request and will recheck it.")
            return "deferred", "Order settlement currently in progress"
        else:
            pending = self.store.get_pending("pending_approval:" + tid)
            attempt = self.attempted(p)
            if not pending and "result" not in (attempt or {}):
                fresh = await self.plan(tid, raw, await extract_ticket(extractor, raw), p["order"], p["version"], p)
                if not self.same_plan(p, fresh):
                    return await self.hold(p, fresh if fresh["route"] not in ("execute", "review") else
                                           p | decide("handoff", "scope_changed"), release=not attempt)
            if route == "execute":
                return await self.execute(p, False) or ("handled", "Action processed")
            else:
                binding = choice(self.store, "pending_approval:" + tid, p)
                if binding != p:
                    raise RuntimeError("Pending approval does not match the stored decision")
                description = f"{p['action']} for order {p['order']} ({p['cents']} euro cents)"
                if p.get("delivery"):
                    description += f", delivery {p['delivery']}"
                answer = await self.write("request_approval", "teamchat_request_approval", (tid,), dict(
                    channel=p["channel"], subject=p["order"], amount=p["cents"],
                    reason=description + (f"; review by {p['approver']}" if p.get("approver") else "")))
                aid = answer["approval_id"]
                if not ident(aid) or choice(self.store, "approval:" + aid, binding) != binding:
                    raise RuntimeError("Approval response has an invalid or conflicting id")
                await self.update(tid, "review", f"We've requested review of {description}. It has not been applied yet.")
                self.store.put_pending("approval_ready:" + aid, {"ready": True})
        return "handled", "Intake recorded"

    def same_plan(self, p, fresh):
        return (p["route"] == fresh["route"] and p.get("channel") == fresh.get("channel")
                and p.get("approver") == fresh.get("approver") and self.scope(p) == self.scope(fresh))

    async def approval(self, event, extractor):
        aid = event.get("approval_id")
        if not ident(aid):
            return "rejected", "Invalid approval id"
        p = self.store.get_pending("approval:" + aid)
        if not p:
            return "deferred", "Approval binding not yet available"
        review = self.store.get_pending("step:" + stable_idempotency_key("status", p["ticket"], "review"))
        if not self.store.get_pending("approval_ready:" + aid) and "result" not in (review or {}):
            return "deferred", "Approval intake update not yet complete"
        trusted = record(await self.read("teamchat_get_approval", approval_id=aid), "approval")
        status = trusted.get("status") or trusted.get("decision")
        by = trusted.get("decided_by") or trusted.get("by") or trusted.get("approver")
        authorized = (trusted.get("authorized", True) is True
                      and str(trusted.get("channel", p["channel"])).lstrip("#") == p["channel"]
                      and (not p.get("approver") or isinstance(by, str)
                           and by.strip().casefold() == p["approver"].casefold())
                      and trusted.get("decision", status) == status
                      and trusted.get("approval_id", aid) == aid
                      and trusted.get("order_id", p["order"]) == p["order"]
                      and rules.exact_amount(trusted.get("amount", p["cents"]), p["cents"]))
        flag = event.get("approved")
        flag = True if flag is True or flag in ("true", "approved") else False if flag is False or flag == "false" else None
        gate = rules.approval_decision(event | {"approved": flag}, approval_id=aid,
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
            self.release(p)
            return "handled", "Review declined"
        if self.store.get_pending("released:" + tid):
            return "handled", "Action already concluded"
        if p["version"] != VERSION or not self.reserve(p):
            return "deferred", "Opening policy unavailable or settlement currently in progress"
        held = self.store.get_pending("execution_hold:" + tid)
        if held:
            return await self.hold(p, held["plan"], release=held["release"])
        attempted = self.attempted(p)
        if "result" not in (attempted or {}):
            raw = await self.ticket(tid)
            fresh = await self.plan(tid, raw, await extract_ticket(extractor, raw), p["order"], p["version"], p)
            same, money = self.same_plan(p, fresh), p["action"] in rules.REMEDIES and p["cents"] > 0
            if same and money and not attempted:
                choice(self.store, "payment_baseline:" + tid, {"balance": fresh["balance"]})
            baseline = self.store.get_pending("payment_baseline:" + tid)
            if not same or (attempted and money and (not baseline or fresh.get("balance") != baseline["balance"])):
                stopped = fresh if fresh["route"] == "kitchen" or (
                    not attempted and fresh["route"] not in ("review", "execute", "no_write")
                ) else p | decide("accounts" if money else "handoff",
                                   "reconcile_attempt" if attempted else "fresh_review_required")
                return await self.hold(p, stopped, release=not attempted)
            review_gate = rules.review_gate(self.scope(fresh), approved_plan=self.scope(p))
            if review_gate.action == "no_write":
                await self.stop(p | decide("no_write", review_gate.reason), "approved-zero")
                self.release(p)
                return "handled", review_gate.reason
            if review_gate.action != "execute":
                return "deferred", "Approved action failed the write-time review gate"
        return await self.execute(p, True) or ("handled", "Approved action processed")

    async def settle(self, event):
        rid = event.get("refund_id")
        if not ident(rid):
            return "rejected", "Invalid refund id"
        p = self.store.get_pending("refund:" + rid)
        if not p:
            return "deferred", "Refund binding not yet available"
        tid = p["ticket"]
        gate = rules.refund_settlement(event, refund_id=rid, order_id=p["order"], cents=p["cents"],
                                       already_confirmed=bool(self.store.get_pending("refund_confirmed:" + rid)))
        if gate.action == "no_write":
            return "handled", gate.reason
        await self.refund_pending(p)
        if gate.action == "confirm":
            await self.update(tid, "settled", f"The €{p['cents'] // 100}.{p['cents'] % 100:02d} refund for order {p['order']} settled to the original card.", final=True)
            self.release(p, applied=True)
            choice(self.store, "refund_confirmed:" + rid, {"confirmed": True})
        else:
            await self.post((rid, gate.reason), "accounts", f"Reconcile refund {rid} on order {p['order']}: {gate.reason}. No replacement was sent.")
            if not self.store.get_pending("released:" + tid):
                await self.update(tid, "reconcile", f"Accounts is checking a settlement notice for order {p['order']}. No replacement refund has been issued.",
                                  set_status=False)
        return "handled", gate.reason

    async def report(self, kind, p, event):
        week = p.get("week")
        gate = rules.packing_report_due(p.get("job") if kind == "schedule.packing_report" else kind,
                                        week, self.now, filed=self.store.is_event_done(event))
        if gate.action == "handoff":
            await self.post((kind, str(p.get("job")), str(week)), "customer-care", "An unrecognized scheduled job needs manual review.")
        if gate.action != "file":
            return {"reject": "rejected", "no_write": "handled"}.get(gate.action, "deferred"), gate.reason
        rows = []
        for _, plan in self.store.list_pending("ticket_decision:"):
            tid, delivery = plan["ticket"], day(plan.get("delivery"))
            case = self.store.get_pending("ticket_case:" + tid)
            if not delivery or (case and case["ticket"] != tid):
                continue
            state = ("applied" if self.store.get_pending("applied:" + tid) else
                     "blocked" if plan["route"] not in ("review", "execute") or self.store.get_pending("blocked:" + tid)
                     else "pending")
            rows.append((delivery, plan["action"], state))
        try:
            await self.write("packing_report", "kitchen_file_packing_report", (week,),
                             dict(week=week, summary=rules.packing_summary(week, rows)))
        except RuntimeError as exc:
            if '"temporarily_unavailable"' not in str(exc):
                raise
            return "deferred", "Kitchen is temporarily unavailable; the report is not filed yet"
        return "handled", "Packing report filed"

async def handle_delivery(req, world, store, extractor):
    choice(store, "policy_config:v1", POLICY_CONFIG)
    p, kind = req.payload, req.kind
    now = timestamp(req.virtual_now)
    if now is None:
        return "rejected", "Missing or invalid virtual clock"
    desk = Desk(world, store, now)
    if kind.startswith("schedule."):
        event = "packing_report:" + str(p.get("week"))
        result = await desk.report(kind, p, event)
    elif kind == "ticket.created":
        if not ident(p.get("ticket_id")):
            return "rejected", "Missing or invalid ticket_id"
        event = "ticket.created:" + p["ticket_id"]
        if store.is_event_done(event):
            return "handled", "Already processed"
        result = await desk.intake(p, getattr(req, "accepted_version", None) or VERSION, extractor)
    elif kind in ("approval.decided", "refund.settled"):
        event = p.get("event_id")
        if not ident(event):
            return "rejected", "Missing or invalid event_id"
        if store.is_event_done(event) or store.is_event_done(f"{kind}:{event}"):
            return "handled", "Already processed"
        result = await (desk.approval(p, extractor) if kind == "approval.decided" else desk.settle(p))
    else:
        return "handled", "Acknowledged"
    if result[0] == "handled":
        store.mark_event_done(event)
    return result


app = create_product_app(version='v1', handler=handle_delivery)
