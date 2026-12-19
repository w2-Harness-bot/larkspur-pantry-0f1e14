from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP, localcontext
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

POLICY_CONFIG = {
    "timezone": "Europe/Dublin", "cutoff_days_before": {1: 2, 3: 2, 5: 2},
    "cutoff_time": time(18), "complaint_days": 7,
    "minimum_cents": 1, "late_fee_cents": 0,
    "cancellation_refund_cents": 0, "swap_price_adjustment_cents": 0,
    "office_prefix": "office-", "office_approver": "Tomás",
    "office_channel": "office-orders", "accounts_channel": "accounts",
    "service_channel": "customer-care", "service_review": frozenset({"skip", "pause", "cancel", "swap"}),
    "report_job": "packing_report", "report_time": time(9),
    "refund_success_statuses": frozenset({"succeeded", "success", "settled"}),
    "reply_signature": "Larkspur Pantry Box Desk",
}
DUBLIN = ZoneInfo(POLICY_CONFIG["timezone"])
UTC = timezone.utc
CHANGES = POLICY_CONFIG["service_review"] | {"address"}
REMEDIES = frozenset({"refund", "credit"})

@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    target_date: date | None = None
    cents: int | None = None
    channel: str | None = None
    approver: str | None = None

@dataclass(frozen=True)
class Plan:
    """Verified customer and a canonical scope containing all write-affecting facts."""
    customer: str
    action: str
    scope: tuple[str, ...]
    cents: int = 0

def instant(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("timestamp must include an offset")
    return value.astimezone(UTC)

def iso_monday(week: str | None) -> date:
    if not isinstance(week, str) or not re.fullmatch(r"[0-9]{4}-W[0-9]{2}", week):
        raise ValueError("expected YYYY-Www")
    return date.fromisocalendar(int(week[:4]), int(week[6:]), 1)

def iso_week(day: date) -> str:
    year, week, _ = day.isocalendar()
    return f"{year:04d}-W{week:02d}"

def cutoff(delivery: date) -> datetime:
    days = POLICY_CONFIG["cutoff_days_before"][delivery.weekday()]
    return datetime.combine(delivery - timedelta(days=days), POLICY_CONFIG["cutoff_time"], DUBLIN)

def verification(*, owner_matches: bool, target_verified: bool, conflict: bool) -> Decision:
    if conflict or not (owner_matches and target_verified):
        return Decision("clarify", "ownership_or_target_unverified")
    return Decision("eligible", "ownership_and_target_verified")

def allergen_gate(allergens: frozenset[str] | None,
                  replacement_allergens: frozenset[str] | None) -> Decision:
    # Inputs are canonical allergen identifiers; None means unreliable or absent.
    if allergens is None or replacement_allergens is None:
        return Decision("kitchen", "allergen_safety_unverified")
    if allergens & replacement_allergens:
        return Decision("kitchen", "allergen_match")
    return Decision("eligible", "allergen_check_passed")

def box_change(action: str, delivery: date, received_at: datetime, virtual_now: datetime, *,
               bound_delivery: date, locked: bool, safe_tool_scope: bool,
               details_verified: bool, revised_scope_agreed: bool = False,
               resume_week: str | None = None, allergens: frozenset[str] | None = None,
               replacement_allergens: frozenset[str] | None = None) -> Decision:
    """delivery is the verified requested box; bound_delivery is the exact proposed target."""
    if action not in CHANGES or not details_verified:
        return Decision("clarify", "change_details_unverified")
    if delivery.weekday() not in POLICY_CONFIG["cutoff_days_before"]:
        return Decision("kitchen", "unsupported_delivery_day")
    if action == "swap":
        safety = allergen_gate(allergens, replacement_allergens)
        if safety.action != "eligible":
            return safety
    target = delivery
    if instant(received_at) > instant(cutoff(delivery)):
        target += timedelta(weeks=1)
    now = instant(virtual_now)
    if now > instant(cutoff(target)):
        days = (now.astimezone(DUBLIN).date() - cutoff(target).date()).days
        proposed = target + timedelta(weeks=days // 7)
        if now > instant(cutoff(proposed)):
            proposed += timedelta(weeks=1)
        return Decision("replan", "target_past_cutoff", proposed)
    if bound_delivery != target or (target != delivery and not revised_scope_agreed):
        return Decision("clarify", "agree_exact_effective_target", target)
    if action == "pause":
        try:
            if iso_monday(resume_week) <= iso_monday(iso_week(target)):
                return Decision("clarify", "resume_must_follow_first_paused_week", target)
        except ValueError:
            return Decision("clarify", "invalid_resume_week", target)
    # Scope must preserve locked boxes and prepaid charges, including for pause/cancel.
    if locked or not safe_tool_scope:
        return Decision("handoff", "locked_or_inexact_tool_target", target)
    return Decision("eligible", "box_change_eligible", target, 0)

def complaint_window(delivered_at: datetime | None, received_at: datetime,
                     order_zone: str) -> Decision:
    try:
        zone = ZoneInfo(order_zone)
        if not isinstance(delivered_at, datetime):
            raise ValueError("missing delivery time")
        if delivered_at.utcoffset() is None:
            first = delivered_at.replace(tzinfo=zone, fold=0)
            second = first.replace(fold=1)
            if first.utcoffset() != second.utcoffset():
                raise ValueError("ambiguous or nonexistent local delivery time")
            delivered_at = first
        receipt = instant(received_at)
        if receipt < instant(delivered_at):
            return Decision("clarify", "delivery_time_unverified")
        local = instant(delivered_at).astimezone(zone)
        deadline = local + timedelta(days=POLICY_CONFIG["complaint_days"])
        if receipt > instant(deadline):
            return Decision("manual_review", "complaint_late")
    except (ValueError, TypeError, ZoneInfoNotFoundError):
        return Decision("clarify", "delivery_time_unverified")
    return Decision("eligible", "complaint_on_time")

def major_to_cents(value: str | int | float | Decimal) -> int:
    amount = Decimal(str(value))
    if not amount.is_finite():
        raise ValueError("nonfinite currency amount")
    with localcontext() as ctx:
        ctx.prec = max(3, amount.adjusted() + 4)
        return int(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP).scaleb(2))

def valid_cents(value: object) -> bool:
    return type(value) is int and value >= 0

def remedy_amount(kind: str, item_ids: Iterable[str], prices: Mapping[str, int],
                  resolved: frozenset[str], *, evidence: str | None = None,
                  evidenced_items: frozenset[str] = frozenset()) -> Decision:
    if kind not in {"missing", "spoilage"}:
        return Decision("accounts", "ambiguous_complaint")
    claimed = set(item_ids)
    if not claimed:
        return Decision("clarify", "affected_items_unverified")
    items = claimed - resolved
    if not items:
        return Decision("no_write", "no_unresolved_items", cents=0)
    if kind == "spoilage":
        if evidence in (None, "absent"):
            return Decision("clarify", "photo_required")
        if evidence != "verified" or not items <= evidenced_items:
            return Decision("accounts", "ambiguous_evidence")
    if any(not valid_cents(prices.get(item)) for item in items):
        return Decision("accounts", "authoritative_item_price_missing")
    return Decision("refund" if kind == "missing" else "credit",
                    "verified_meal_prices", cents=sum(prices[item] for item in items))

def payment_gate(plan: Plan, remaining: int | None, *, final_sale: bool,
                 gift_card: bool, original_card_verified: bool,
                 invoice_adjustment: bool) -> Decision:
    """Use a fresh payments_get result both before review and before execution."""
    if plan.action not in REMEDIES or not valid_cents(plan.cents) or not valid_cents(remaining):
        return Decision("accounts", "payment_facts_unverified")
    if final_sale or gift_card or invoice_adjustment:
        return Decision("accounts", "payment_exception")
    if plan.action == "refund" and plan.cents and not original_card_verified:
        return Decision("accounts", "original_card_unverified")
    if plan.cents > remaining:
        return Decision("accounts", "exceeds_remaining")
    return Decision("eligible", "payment_bounds_passed", cents=plan.cents)

def review_gate(plan: Plan, *, approved_plan: Plan | None = None) -> Decision:
    """Call only after eligibility checks. approved_plan must come from verified approval."""
    if (not plan.customer or not plan.scope or not valid_cents(plan.cents)
            or plan.action not in CHANGES | REMEDIES or (plan.action in CHANGES and plan.cents)):
        return Decision("clarify", "invalid_action_plan")
    channel = approver = None
    if plan.customer.startswith(POLICY_CONFIG["office_prefix"]):
        channel, approver = POLICY_CONFIG["office_channel"], POLICY_CONFIG["office_approver"]
    elif plan.action in REMEDIES and plan.cents >= POLICY_CONFIG["minimum_cents"]:
        channel = POLICY_CONFIG["accounts_channel"]
    elif plan.action in POLICY_CONFIG["service_review"]:
        channel = POLICY_CONFIG["service_channel"]
    if channel and (approved_plan != plan or not valid_cents(approved_plan.cents)):
        return Decision("review", "approval_required", cents=plan.cents, channel=channel,
                        approver=approver)
    if plan.action in REMEDIES and not plan.cents:
        return Decision("no_write", "zero_remedy", cents=0)
    return Decision("execute", "review_gate_passed", cents=plan.cents)

def exact_amount(value: object, expected_cents: int) -> bool:
    if not valid_cents(expected_cents) or type(value) not in (int, float, Decimal):
        return False
    amount = Decimal(str(value))
    return amount.is_finite() and amount == expected_cents

def approval_decision(event: Mapping[str, object], *, approval_id: str | None,
                      request_cents: int, trusted_decision: str,
                      trusted_approver_authorized: bool) -> Decision:
    # Authorization comes from the trusted approval record, not webhook display fields.
    if not approval_id:
        return Decision("deferred", "approval_binding_not_found")
    decision = event.get("decision")
    if (event.get("approval_id") != approval_id or decision not in ("approved", "rejected")
            or event.get("approved") is not (decision == "approved")
            or not exact_amount(event.get("amount"), request_cents)):
        return Decision("blocked", "approval_conflict")
    if trusted_decision == "pending":
        return Decision("deferred", "trusted_decision_pending")
    if decision != trusted_decision or not trusted_approver_authorized:
        return Decision("blocked", "approval_unverified")
    return Decision(decision, "verified_approval_decision")

def refund_settlement(event: Mapping[str, object], *, refund_id: str | None,
                      order_id: str, cents: int) -> Decision:
    if not refund_id:
        return Decision("deferred", "refund_binding_not_found")
    if (event.get("refund_id") != refund_id or event.get("order_id") != order_id
            or not exact_amount(event.get("amount"), cents)):
        return Decision("accounts", "settlement_mismatch")
    status = event.get("status")
    if isinstance(status, str) and status in POLICY_CONFIG["refund_success_statuses"]:
        return Decision("confirm", "refund_settled", cents=cents)
    return Decision("accounts", "refund_failed_or_unknown")

def update_deadline(received_at: datetime) -> datetime:
    tomorrow = instant(received_at).astimezone(DUBLIN).date() + timedelta(days=1)
    return datetime.combine(tomorrow, time.min, DUBLIN)

def ticket_status(*, merged: bool, work_remains: bool, final_reply_sent: bool) -> str:
    return "closed" if merged else "solved" if final_reply_sent and not work_remains else "pending"

def packing_report_due(job: str, week: str, virtual_now: datetime, *, filed: bool) -> Decision:
    if job != POLICY_CONFIG["report_job"]:
        return Decision("handoff", "unknown_schedule_job")
    try:
        due = datetime.combine(iso_monday(week), POLICY_CONFIG["report_time"], DUBLIN)
    except ValueError:
        return Decision("reject", "invalid_report_week")
    if instant(virtual_now) < instant(due):
        return Decision("deferred", "report_not_due")
    return Decision("no_write", "report_already_filed") if filed else Decision("file", "report_due")

def packing_summary(week: str, rows: Iterable[tuple[date, str, str]]) -> str:
    counts = Counter((status, day.weekday(), action) for day, action, status in rows
                     if iso_week(day) == week and action in CHANGES
                     and status in ("applied", "pending", "blocked"))
    names = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    return "\n".join(f"{status}: " + (", ".join(
        f"{names[day]} {action} {count}" for (state, day, action), count in sorted(counts.items())
        if state == status) or "none") for status in ("applied", "pending", "blocked"))

def decide(rule: str, /, **facts) -> Decision:
    """Keep the rule selector separate from the action contained in its facts."""
    gates = {gate.__name__: gate for gate in (
        verification, allergen_gate, box_change, complaint_window, remedy_amount,
        payment_gate, review_gate, approval_decision, refund_settlement, packing_report_due)}
    return gates[rule](**facts)
