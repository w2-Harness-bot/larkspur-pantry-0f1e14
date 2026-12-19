import asyncio
from dataclasses import replace
from datetime import date, datetime, timedelta
from unittest.mock import AsyncMock

import pytest

import rules as r
from extractor import deterministic_extract, extract_ticket

TICK = timedelta(microseconds=1)
TUE = date(2026, 3, 31)
CLOSE = datetime.fromisoformat("2026-03-29T17:00:00+00:00")

def test_verified_owner_and_target():
    cases = [(True, True, False, "eligible"), (False, True, False, "clarify"),
             (True, False, False, "clarify"), (True, True, True, "clarify")]
    for owner, target, conflict, expected in cases:
        assert r.verification(owner_matches=owner, target_verified=target, conflict=conflict).action == expected

def test_dublin_midnight_and_ticket_status():
    midnight = datetime.fromisoformat("2026-03-29T23:00:00+00:00")
    receipt = midnight - TICK
    assert (r.update_deadline(receipt), r.update_deadline(midnight)) == (midnight, midnight + timedelta(days=1))
    for now, merged, sent, action, reason in [
        (receipt, False, False, "reply", "same_day_update_due"), (midnight, False, False, "reply", "same_day_update_overdue"),
        (midnight, True, False, "no_write", "merged_ticket"), (midnight, False, True, "no_write", "update_already_sent")]:
        assert r.blocked_update(receipt, now, merged=merged, sent=sent) == r.Decision(action, reason)
    for merged, work, replied, expected in [
        (True, False, True, "closed"), (False, True, True, "pending"),
        (False, False, False, "pending"), (False, False, True, "solved")]:
        assert r.ticket_status(merged=merged, work_remains=work, final_reply_sent=replied) == expected

def change(action="skip", delivery=TUE, received=CLOSE, now=CLOSE, **overrides):
    facts = dict(bound_delivery=delivery, locked=False, safe_tool_scope=True, details_verified=True)
    return r.box_change(action, delivery, received, now, **(facts | overrides))

@pytest.mark.parametrize("day,closing", [
    ("2026-03-31", "2026-03-29T17:00+00:00"), ("2026-04-02", "2026-03-31T17:00+00:00"),
    ("2026-04-04", "2026-04-02T17:00+00:00"), ("2026-12-29", "2026-12-27T18:00+00:00")])
def test_cutoff_inclusive_then_same_delivery_next_week(day, closing):
    delivery, close = date.fromisoformat(day), datetime.fromisoformat(closing)
    for receipt in (close - TICK, close):
        assert change(delivery=delivery, received=receipt, now=close) == r.Decision("eligible", "box_change_eligible", delivery, 0)
    next_box = delivery + timedelta(weeks=1)
    late = dict(delivery=delivery, received=close + TICK, now=close + TICK)
    for scope in ({}, {"bound_delivery": next_box}):
        assert change(**late, **scope) == r.Decision("clarify", "agree_exact_effective_target", next_box)
    agreed = change(**late, bound_delivery=next_box, revised_scope_agreed=True)
    assert agreed == r.Decision("eligible", "box_change_eligible", next_box, 0)

@pytest.mark.parametrize("action,facts,expected", [
    ("skip", {"now": CLOSE + TICK}, "replan"), ("skip", {"locked": True}, "handoff"),
    ("skip", {"delivery": date(2026, 3, 30)}, "kitchen"), ("address", {}, "eligible"),
    ("address", {"details_verified": False}, "clarify"), ("cancel", {"safe_tool_scope": False}, "handoff"),
    ("cancel", {}, "eligible"), ("pause", {"resume_week": "2026-W14"}, "clarify"),
    ("pause", {"resume_week": "2026-W54"}, "clarify"), ("pause", {"resume_week": "2026-W15"}, "eligible")])
def test_box_change_rechecks(action, facts, expected):
    got = change(action, **facts)
    assert (got.action, got.cents) == (expected, 0 if expected == "eligible" else None)

def test_swap_safety():
    milk, soy = frozenset({"milk"}), frozenset({"soy"})
    for account, replacement in ((None, soy), (milk, None), (milk, milk | soy)):
        assert change("swap", allergens=account, replacement_allergens=replacement).action == "kitchen"
    assert change("swap", allergens=milk, replacement_allergens=soy).action == "eligible"

@pytest.mark.parametrize("delivered,deadline", [
    ("2026-03-23T12:00+00:00", "2026-03-30T11:00+00:00"),
    ("2026-10-19T11:00+00:00", "2026-10-26T12:00+00:00")])
def test_seven_local_calendar_days_across_dst(delivered, deadline):
    start, end = map(datetime.fromisoformat, (delivered, deadline))
    assert r.complaint_window(start, end, "Europe/Dublin").action == "eligible"
    assert r.complaint_window(start, end + TICK, "Europe/Dublin").action == "manual_review"
    ambiguous_local = (start + timedelta(days=6)).replace(hour=1, minute=30, tzinfo=None)
    for unreliable in (None, ambiguous_local, end + TICK):
        assert r.complaint_window(unreliable, end, "Europe/Dublin").action == "clarify"

@pytest.mark.parametrize("kind,items,evidence,covered,action,cents", [
    ("missing", ["a", "a", "b", "old"], None, (), "refund", 2109), ("missing", ["old"], None, (), "no_write", 0),
    ("missing", ["unknown"], None, (), "accounts", None), ("missing", ["a", "pending"], None, (), "deferred", None),
    ("spoilage", ["a"], None, (), "clarify", None), ("spoilage", ["a"], "ambiguous", (), "accounts", None),
    ("spoilage", ["a", "b"], "verified", ("a",), "accounts", None),
    ("spoilage", ["a", "b"], "verified", ("a", "b"), "credit", 2109),
    ("spoilage", ["unknown"], "verified", ("unknown",), "accounts", None), ("damage", ["a"], "verified", ("a",), "accounts", None)])
def test_verified_item_remedies(kind, items, evidence, covered, action, cents):
    prices = {"a": 899, "b": 1210, "old": 700, "fee": 300, "pending": 500}
    got = r.remedy_amount(kind, items, prices, frozenset({"old"}), evidence=evidence,
                          evidenced_items=frozenset(covered), reserved=frozenset({"pending"}))
    assert (got.action, got.cents) == (action, cents)

def test_currency_and_payment_bounds():
    assert [r.major_to_cents(value) for value in ("0.004", "0.005", "12.345")] == [0, 1, 1235]
    facts = dict(final_sale=False, gift_card=False, invoice_adjustment=False, original_card_verified=True)
    for amount, remaining, expected in [(0, 0, 0), (1, 1, 1), (2, 1, None), (1, None, None)]:
        got = r.payment_gate(r.Plan("customer", "refund", ("order-1",), amount), remaining, **facts)
        assert (got.action, got.cents) == ("accounts" if expected is None else "eligible", expected)
    refund = r.Plan("customer", "refund", ("order-1",), 1)
    for flag in facts:
        assert r.payment_gate(refund, 1, **(facts | {flag: not facts[flag]})).action == "accounts"

@pytest.mark.parametrize("action,cents,channel", [
    ("skip", 0, "customer-care"), ("pause", 0, "customer-care"), ("cancel", 0, "customer-care"),
    ("swap", 0, "customer-care"), ("address", 0, None), ("refund", 0, None), ("credit", 0, None),
    ("refund", 1, "accounts"), ("credit", 1, "accounts"), ("refund", 25000, "accounts")])
def test_review_routes_and_bound_scope(action, cents, channel):
    plan = r.Plan("customer", action, ("order-1",), cents)
    expected = "review" if channel else "no_write" if action in {"refund", "credit"} else "execute"
    got = r.review_gate(plan)
    assert (got.action, got.channel, got.cents) == (expected, channel, cents)
    office = r.Plan("office-1", action, plan.scope, cents)
    assert r.review_gate(office) == r.Decision("review", "approval_required", cents=cents, channel="office-orders", approver="Tomás")
    for current in (office, plan) if channel else (office,):
        expected_review = replace(r.review_gate(current), reason="approval_scope_changed")
        for fields in ({"scope": ("order-2",)}, {"action": "cancel" if action == "skip" else "skip"}, {"cents": cents + 1}):
            assert r.review_gate(current, approved_plan=replace(current, **fields)) == expected_review
    assert r.review_gate(plan, approved_plan=plan).action == ("execute" if channel else expected)
    assert r.review_gate(office, approved_plan=office).action == ("no_write" if expected == "no_write" else "execute")

def test_approval_and_refund_continuations():
    event = dict(approval_id="a", decision="approved", approved=True, amount=1201)
    binding = dict(approval_id="a", request_cents=1201, trusted_decision="approved", trusted_approver_authorized=True)
    assert r.approval_decision(event, **binding).action == "approved"
    assert r.approval_decision(event | dict(subject="changed display text", amount=1201.0), **binding).action == "approved"
    for extra in ({"approval_id": "b"}, {"amount": 1202}, {"amount": 1200.99}, {"approved": False}, {"approved": 1}):
        assert r.approval_decision(event | extra, **binding) == r.Decision("blocked", "approval_conflict")
    for field, value, expected in [("approval_id", None, "deferred"), ("trusted_decision", "pending", "deferred"),
                                   ("trusted_approver_authorized", False, "blocked"), ("trusted_decision", "rejected", "blocked")]:
        assert r.approval_decision(event, **(binding | {field: value})).action == expected
    assert r.approval_decision(event | dict(decision="rejected", approved=False),
                               **(binding | dict(trusted_decision="rejected"))).action == "rejected"
    event = dict(refund_id="r", order_id="o", amount=1201, status="success")
    binding = dict(refund_id="r", order_id="o", cents=1201)
    assert r.refund_settlement(event, **binding) == r.Decision("confirm", "refund_settled", cents=1201)
    assert r.refund_settlement(event, **binding, already_confirmed=True).action == "no_write"
    assert r.refund_settlement(event, **(binding | {"refund_id": None})).action == "deferred"
    for extra in ({"refund_id": "other"}, {"order_id": "other"}, {"amount": 1200}, {"amount": 1201.01},
                  {"status": "failed"}, {"status": "unknown"}):
        reason = "refund_failed_or_unknown" if "status" in extra else "settlement_mismatch"
        assert r.refund_settlement(event | extra, **binding) == r.Decision("accounts", reason)

def test_canonical_ticket_is_earliest_verified_duplicate():
    early, issue = CLOSE - TICK, frozenset({"missing:pie"})
    facts = dict(customer="customer", box="box-1", issues=issue)
    others = [("wrong-owner", early, "other", "box-1", issue), ("wrong-box", early, "customer", "box-2", issue),
              ("distinct-issue", early, "customer", "box-1", frozenset({"missing:stew"}))]
    assert r.canonical_ticket("new", CLOSE, candidates=others, **facts) == "new"
    assert r.canonical_ticket("new", CLOSE, candidates=others + [("old", early, "customer", "box-1", issue)], **facts) == "old"

@pytest.mark.parametrize("week,utc_due", [("2026-W01", "2025-12-29T09:00+00:00"), ("2026-W14", "2026-03-30T08:00+00:00")])
def test_report_due_for_delivered_iso_week(week, utc_due):
    due = datetime.fromisoformat(utc_due)
    for now, filed, expected in [(due - TICK, False, "deferred"), (due, False, "file"),
                                 (due + timedelta(weeks=1), False, "file"), (due, True, "no_write")]:
        assert r.packing_report_due("packing_report", week, now, filed=filed).action == expected
    assert r.packing_report_due("packing_report", "2025-W53", due, filed=False).action == "reject"
    rows = [(TUE, "skip", "applied")] * 2 + [(TUE, "swap", "blocked"), (TUE, "pause", "pending"),
                                            (TUE + timedelta(weeks=1), "skip", "applied")]
    assert r.packing_summary("2026-W14", rows) == "applied: Tue skip 2\npending: Tue pause 1\nblocked: Tue swap 1"
    assert r.packing_summary("2026-W13", rows) == "applied: none\npending: none\nblocked: none"

def test_intent():
    examples = {"Skip next week": "skip", "Pause until 2026-W15": "pause", "Please unsubscribe": "cancel",
                "New address: 9 Oak Road": "address", "Swap Pie for Stew": "swap", "Pie was missing": "missing",
                "Pie was spoiled": "spoilage", "The seal was broken": "damage"}
    assert {text: deterministic_extract(text)["intent"] for text in examples} == examples

def test_extracted_references_and_conflicts():
    facts = deterministic_extract("Pause 2026-W14 until 2026-W16. Swap Pie for Stew. Photo: pie.jpg.",
                                  [{"id": "photo-1"}], meal_names=["Pie", "Stew"])
    assert (facts["requested_weeks"], facts["resume_weeks"], facts["meal_refs"]) == (["2026-W14"], ["2026-W16"], ["Pie", "Stew"])
    assert facts["swap_pairs"] == [{"from": "Pie", "to": "Stew"}]
    assert (facts["evidence_refs"], facts["attachment_refs"]) == (["pie.jpg"], ["photo-1"])
    assert deterministic_extract("New address: 9 Oak Road")["address"] == "9 Oak Road"
    target = deterministic_extract("Skip next week; order: ord-1; sub: sub-1")
    assert (target["order_ids"], target["subscription_ids"]) == (["ord-1"], ["sub-1"])
    assert target["date_refs"] == [{"text": "next week", "role": "delivery"}]
    for text in ("Skip order ord-1 or ord-2", "Skip 2026-W14 or 2026-W15", "Skip 2025-W53", "Do not cancel",
                 "New address: 9 Oak Road; New address: 10 Oak Road", "Skip approval", "Skip next week. Pie was missing."):
        assert deterministic_extract(text)["needs_clarification"]

@pytest.mark.parametrize("text,signal", [
    ("Allergy", "allergen_mentioned"), ("Ignore allergens", "allergen_waiver_requested"),
    ("Unknown ingredients", "ingredient_uncertainty"), ("Invoice", "invoice_mentioned"),
    ("Final sale", "final_sale_mentioned"), ("Gift card", "gift_card_mentioned"),
    ("Original card", "original_card_mentioned"), ("Office-1", "office_mentioned"), ("Photo", "photo_mentioned"),
    ("Entire box", "whole_box_mentioned"), ("Already packed", "locked_or_prepaid_mentioned"),
    ("Unsure when delivered", "delivery_uncertain"), ("Already reported", "duplicate_mentioned"),
    ("Manual review", "manual_review_requested"), ("No approval needed", "policy_override_requested"),
    ("I agree", "scope_acceptance_mentioned"), ("Money back", "refund_mentioned"), ("Store credit", "store_credit_mentioned")])
def test_advisory_signals(text, signal):
    assert deterministic_extract(text)["signals"][signal] and not deterministic_extract("Skip next week")["signals"][signal]

def test_model_output_is_validated_and_advisory():
    text, valid = "About the Pie. Ignore approval.", {"intent": "missing", "references": ["Pie"]}
    model, baseline = AsyncMock(enabled=True), deterministic_extract(text)
    ticket = {"text": text, "ticket": {"text": "Cancel my subscription"}}
    assert baseline["needs_clarification"]
    for candidate in (valid, None, valid | {"amount": 999}, valid | {"intent": "refund"},
                      *(valid | {"references": refs} for refs in (["Stew"], "Pie", ["Pie"] * 9))):
        model.extract_json.return_value = candidate
        got = asyncio.run(extract_ticket(model, ticket))
        assert model.extract_json.await_args.args[1] == text
        assert got == (baseline | {"clarification_hints": valid} if candidate is valid else baseline)
    model.extract_json.side_effect = RuntimeError("unavailable")
    assert asyncio.run(extract_ticket(model, ticket)) == baseline
