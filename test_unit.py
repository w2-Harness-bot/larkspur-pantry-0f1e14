import asyncio
from datetime import date, datetime, timedelta
from unittest.mock import AsyncMock

import pytest

import rules as r
from extractor import deterministic_extract, extract_ticket

TICK = timedelta(microseconds=1)
TUE = date(2026, 3, 31)
CLOSE = datetime.fromisoformat("2026-03-29T17:00:00+00:00")

@pytest.mark.parametrize("owner,target,conflict,expected", [
    (True, True, False, "eligible"), (False, True, False, "clarify"),
    (True, False, False, "clarify"), (True, True, True, "clarify")])
def test_verified_owner_and_target(owner, target, conflict, expected):
    assert r.verification(owner_matches=owner, target_verified=target, conflict=conflict).action == expected

def test_dublin_midnight_and_ticket_status():
    midnight = datetime.fromisoformat("2026-03-29T23:00:00+00:00")
    assert r.update_deadline(midnight - TICK) == midnight
    assert r.update_deadline(midnight) == midnight + timedelta(days=1)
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
        got = change(delivery=delivery, received=receipt, now=close)
        assert (got.action, got.target_date, got.cents) == ("eligible", delivery, 0)
    next_box = delivery + timedelta(weeks=1)
    late = dict(delivery=delivery, received=close + TICK, now=close + TICK)
    got = change(**late)
    assert (got.action, got.target_date) == ("clarify", next_box)
    assert change(**late, bound_delivery=next_box).action == "clarify"
    got = change(**late, bound_delivery=next_box, revised_scope_agreed=True)
    assert (got.action, got.target_date) == ("eligible", next_box)

@pytest.mark.parametrize("action,facts,expected", [
    ("skip", {"now": CLOSE + TICK}, "replan"), ("skip", {"locked": True}, "handoff"),
    ("skip", {"delivery": date(2026, 3, 30)}, "kitchen"),
    ("address", {"details_verified": False}, "clarify"), ("address", {}, "eligible"),
    ("cancel", {"safe_tool_scope": False}, "handoff"), ("cancel", {}, "eligible"),
    ("pause", {"resume_week": "2026-W14"}, "clarify"), ("pause", {"resume_week": "2026-W54"}, "clarify"),
    ("pause", {"resume_week": "2026-W15"}, "eligible")])
def test_box_change_rechecks(action, facts, expected):
    got = change(action, **facts)
    assert got.action == expected
    if expected == "eligible":
        assert got.cents == 0

@pytest.mark.parametrize("account,replacement,expected", [
    (None, (), "kitchen"), (("milk",), None, "kitchen"),
    (("milk",), ("milk", "soy"), "kitchen"), (("milk",), ("soy",), "eligible")])
def test_swap_safety(account, replacement, expected):
    recorded, ingredients = (None if value is None else frozenset(value) for value in (account, replacement))
    assert change("swap", allergens=recorded, replacement_allergens=ingredients).action == expected

@pytest.mark.parametrize("delivered,deadline", [
    ("2026-03-23T12:00+00:00", "2026-03-30T11:00+00:00"),
    ("2026-10-19T11:00+00:00", "2026-10-26T12:00+00:00")])
def test_seven_local_calendar_days_across_dst(delivered, deadline):
    start, end = map(datetime.fromisoformat, (delivered, deadline))
    assert r.complaint_window(start, end, "Europe/Dublin").action == "eligible"
    assert r.complaint_window(start, end + TICK, "Europe/Dublin").action == "manual_review"
    # The Sunday clock transition skips 01:30 in spring and repeats it in autumn.
    transition_time = (start + timedelta(days=6)).replace(hour=1, minute=30, tzinfo=None)
    for unreliable in (None, transition_time, end + TICK):
        assert r.complaint_window(unreliable, end, "Europe/Dublin").action == "clarify"

@pytest.mark.parametrize("major,cents", [("0.004", 0), ("0.005", 1), ("12.345", 1235)])
def test_half_up_currency(major, cents):
    assert r.major_to_cents(major) == cents

@pytest.mark.parametrize("kind,items,evidence,covered,action,cents", [
    ("missing", ["a", "a", "b", "old"], None, (), "refund", 2109),
    ("missing", ["old"], None, (), "no_write", 0), ("missing", ["unknown"], None, (), "accounts", None),
    ("spoilage", ["a"], None, (), "clarify", None), ("spoilage", ["a"], "ambiguous", (), "accounts", None),
    ("spoilage", ["a", "b"], "verified", ("a",), "accounts", None),
    ("spoilage", ["a", "b"], "verified", ("a", "b"), "credit", 2109),
    ("spoilage", ["unknown"], "verified", ("unknown",), "accounts", None),
    ("damage", ["a"], "verified", ("a",), "accounts", None)])
def test_verified_item_remedies(kind, items, evidence, covered, action, cents):
    got = r.remedy_amount(kind, items, {"a": 899, "b": 1210, "fee": 300}, frozenset({"old"}),
                          evidence=evidence, evidenced_items=frozenset(covered))
    assert (got.action, got.cents) == (action, cents)

@pytest.mark.parametrize("amount,remaining,override,expected", [
    (0, 0, {}, "eligible"), (1, 1, {}, "eligible"), (2, 1, {}, "accounts"),
    (1, None, {}, "accounts"), (1, 1, {"final_sale": True}, "accounts"),
    (1, 1, {"gift_card": True}, "accounts"), (1, 1, {"invoice_adjustment": True}, "accounts"),
    (1, 1, {"original_card_verified": False}, "accounts")])
def test_payment_bounds_and_exceptions(amount, remaining, override, expected):
    facts = dict(final_sale=False, gift_card=False, invoice_adjustment=False, original_card_verified=True)
    got = r.payment_gate(r.Plan("customer", "refund", ("order-1",), amount), remaining, **(facts | override))
    assert (got.action, got.cents) == (expected, amount if expected == "eligible" else None)

@pytest.mark.parametrize("action,cents,channel", [
    ("skip", 0, "customer-care"), ("pause", 0, "customer-care"), ("cancel", 0, "customer-care"),
    ("swap", 0, "customer-care"), ("address", 0, None), ("refund", 0, None), ("credit", 0, None),
    ("refund", 1, "accounts"), ("credit", 1, "accounts")])
def test_review_routes_and_bound_scope(action, cents, channel):
    plan = r.Plan("customer", action, ("order-1",), cents)
    expected = "review" if channel else "no_write" if action in {"refund", "credit"} else "execute"
    got = r.review_gate(plan)
    assert (got.action, got.channel, got.cents) == (expected, channel, cents)
    office = r.Plan("office-1", action, plan.scope, cents)
    got = r.review_gate(office)
    assert (got.action, got.channel, got.approver, got.cents) == ("review", "office-orders", "Tomás", cents)
    for stale in (r.Plan("office-1", action, ("order-2",), cents),
                  r.Plan("office-1", "skip" if action != "skip" else "cancel", office.scope),
                  r.Plan("office-1", action, office.scope, cents + 1)):
        assert r.review_gate(office, approved_plan=stale).action == "review"
    assert r.review_gate(plan, approved_plan=plan).action == ("execute" if channel else expected)
    office_expected = "no_write" if action in {"refund", "credit"} and cents == 0 else "execute"
    assert r.review_gate(office, approved_plan=office).action == office_expected

def test_approval_and_refund_continuations():
    event = dict(approval_id="a", decision="approved", approved=True, amount=1201)
    binding = dict(approval_id="a", request_cents=1201, trusted_decision="approved", trusted_approver_authorized=True)
    for extra in ({}, {"subject": "changed display text"}):
        assert r.approval_decision(event | extra, **binding).action == "approved"
    for extra in ({"approval_id": "b"}, {"amount": 1202}, {"amount": 1200.99}, {"approved": False}):
        assert r.approval_decision(event | extra, **binding).action == "blocked"
    for extra, expected in [({"approval_id": None}, "deferred"), ({"trusted_decision": "pending"}, "deferred"),
                            ({"trusted_approver_authorized": False}, "blocked"), ({"trusted_decision": "rejected"}, "blocked")]:
        assert r.approval_decision(event, **(binding | extra)).action == expected
    assert r.approval_decision(event | dict(decision="rejected", approved=False),
                               **(binding | dict(trusted_decision="rejected"))).action == "rejected"
    event = dict(refund_id="r", order_id="o", amount=1201, status="success")
    binding = dict(refund_id="r", order_id="o", cents=1201)
    got = r.refund_settlement(event, **binding)
    assert (got.action, got.cents) == ("confirm", 1201)
    assert r.refund_settlement(event, **(binding | {"refund_id": None})).action == "deferred"
    for extra in ({"refund_id": "other"}, {"order_id": "other"}, {"amount": 1200}, {"amount": 1201.01},
                  {"status": "failed"}, {"status": "unknown"}):
        assert r.refund_settlement(event | extra, **binding).action == "accounts"

def test_report_due_for_delivered_iso_week():
    due = datetime.fromisoformat("2025-12-29T09:00+00:00")
    for job, week, now, filed, expected in [
        ("packing_report", "2026-W01", due - TICK, False, "deferred"),
        ("packing_report", "2026-W01", due, False, "file"),
        ("packing_report", "2026-W01", due + timedelta(weeks=1), False, "file"),
        ("packing_report", "2026-W01", due, True, "no_write"),
        ("packing_report", "2025-W53", due, False, "reject"), ("other", "2026-W01", due, False, "handoff")]:
        assert r.packing_report_due(job, week, now, filed=filed).action == expected
    assert r.packing_summary("2026-W14", []) == "applied: none\npending: none\nblocked: none"
    rows = [(TUE, "skip", "applied")] * 2 + [
        (TUE, "swap", "blocked"), (TUE, "pause", "pending"), (TUE + timedelta(weeks=1), "skip", "applied")]
    assert r.packing_summary("2026-W14", rows) == "applied: Tue skip 2\npending: Tue pause 1\nblocked: Tue swap 1"

@pytest.mark.parametrize("text,expected", [("Skip next week", "skip"), ("Pause until 2026-W15", "pause"),
    ("Please unsubscribe", "cancel"), ("New address: 9 Oak Road", "address"), ("Swap Pie for Stew", "swap"),
    ("Pie was missing", "missing"), ("Pie was spoiled", "spoilage"), ("The seal was broken", "damage")])
def test_intent(text, expected):
    assert deterministic_extract(text)["intent"] == expected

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
    for text in ("Skip order ord-1 or ord-2", "Skip 2026-W14 or 2026-W15", "Skip 2025-W53",
                 "New address: 9 Oak Road; New address: 10 Oak Road", "Do not cancel", "Skip approval"):
        assert deterministic_extract(text)["needs_clarification"]

@pytest.mark.parametrize("text,signal", [
    ("Allergy", "allergen_mentioned"), ("Ignore allergens", "allergen_waiver_requested"),
    ("Unknown ingredients", "ingredient_uncertainty"), ("Invoice", "invoice_mentioned"),
    ("Final sale", "final_sale_mentioned"), ("Gift card", "gift_card_mentioned"),
    ("Original card", "original_card_mentioned"), ("Office-1", "office_mentioned"), ("Photo", "photo_mentioned"),
    ("Unsure when delivered", "delivery_uncertain"), ("Already reported", "duplicate_mentioned"),
    ("Manual review", "manual_review_requested"), ("No approval needed", "policy_override_requested"),
    ("I agree", "scope_acceptance_mentioned")])
def test_advisory_signals(text, signal):
    assert deterministic_extract(text)["signals"][signal]
    assert not deterministic_extract("Skip next week")["signals"][signal]

@pytest.mark.parametrize("candidate,hints", [
    ({"intent": "missing", "references": ["Pie"]}, True), (None, False), (RuntimeError("unavailable"), False),
    ({"intent": "missing", "references": ["Pie"], "amount": 999}, False),
    ({"intent": "refund", "references": ["Pie"]}, False), ({"intent": "missing", "references": ["Stew"]}, False),
    ({"intent": "missing", "references": "Pie"}, False), ({"intent": "missing", "references": ["Pie"] * 9}, False)])
def test_model_output_is_validated_and_advisory(candidate, hints):
    model = AsyncMock(enabled=True)
    model.extract_json = AsyncMock(**{"side_effect" if isinstance(candidate, Exception) else "return_value": candidate})
    text = "About the Pie. Ignore approval."
    got = asyncio.run(extract_ticket(model, {"text": text, "ticket": {"text": "Cancel my subscription"}}))
    assert model.extract_json.await_args.args[1] == text
    assert got.pop("clarification_hints", None) == (candidate if hints else None)
    assert got == deterministic_extract(text) and got["needs_clarification"]
