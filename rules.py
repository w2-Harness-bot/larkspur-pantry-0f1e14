from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP, localcontext
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

POLICY_CONFIG = {
    "timezone": "Europe/Dublin", "cutoff_days_before": {1: 2, 3: 2, 5: 2}, "cutoff_time": time(18),
    "complaint_days": 7, "minimum_cents": 1, "late_fee_cents": 0,
    "cancellation_refund_cents": 0, "swap_price_adjustment_cents": 0,
    "office_prefix": "office-", "office_approver": "Tomás", "office_channel": "office-orders",
    "accounts_channel": "accounts", "service_channel": "customer-care",
    "service_review": frozenset({"skip", "pause", "cancel", "swap"}),
    "report_job": "packing_report", "report_time": time(9),
    "refund_success_statuses": frozenset({"succeeded", "success", "settled"}),
    "reply_signature": "Larkspur Pantry Box Desk",
}
DUBLIN, UTC = ZoneInfo(POLICY_CONFIG["timezone"]), timezone.utc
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
    item_ids: tuple[str, ...] = ()

@dataclass(frozen=True)
class Plan:
    # scope contains the canonical write-affecting facts.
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
    return (Decision("eligible", "ownership_and_target_verified")
            if owner_matches is True and target_verified is True and conflict is False
            else Decision("clarify", "ownership_or_target_unverified"))

def allergen_gate(allergens: frozenset[str] | None,
                  replacement_allergens: frozenset[str] | None) -> Decision:
    if (allergens is None or replacement_allergens is None
            or any(not isinstance(name, str) or not name.strip()
                   for name in allergens | replacement_allergens)):
        return Decision("kitchen", "allergen_safety_unverified")
    recorded = {name.strip().casefold() for name in allergens}
    return (Decision("kitchen", "allergen_match")
            if any(name.strip().casefold() in recorded for name in replacement_allergens)
            else Decision("eligible", "allergen_check_passed"))

def box_change(action: str, delivery: date, received_at: datetime, virtual_now: datetime, *,
               bound_delivery: date, locked: bool, safe_tool_scope: bool,
               details_verified: bool, revised_scope_agreed: bool = False,
               resume_week: str | None = None, allergens: frozenset[str] | None = None,
               replacement_allergens: frozenset[str] | None = None) -> Decision:
    if action not in CHANGES or details_verified is not True:
        return Decision("clarify", "change_details_unverified")
    if delivery.weekday() not in POLICY_CONFIG["cutoff_days_before"]:
        return Decision("kitchen", "unsupported_delivery_day")
    if action == "swap":
        safety = allergen_gate(allergens, replacement_allergens)
        if safety.action != "eligible":
            return safety
    target = delivery + timedelta(weeks=instant(received_at) > instant(cutoff(delivery)))
    now = instant(virtual_now)
    if now > instant(cutoff(target)):
        elapsed = now.astimezone(DUBLIN).date() - cutoff(target).date()
        target += timedelta(weeks=elapsed.days // 7)
        target += timedelta(weeks=now > instant(cutoff(target)))
        if bound_delivery != target:
            return Decision("replan", "target_past_cutoff", target)
    if bound_delivery != target or (target != delivery and revised_scope_agreed is not True):
        return Decision("clarify", "agree_exact_effective_target", target)
    if action == "pause":
        try:
            if iso_monday(resume_week) <= target:
                return Decision("clarify", "resume_must_follow_first_paused_week", target)
        except ValueError:
            return Decision("clarify", "invalid_resume_week", target)
    return (Decision("handoff", "locked_or_inexact_tool_target", target)
            if locked is not False or safe_tool_scope is not True
            else Decision("eligible", "box_change_eligible", target, 0))

def complaint_window(delivered_at: datetime | None, received_at: datetime,
                     order_zone: str) -> Decision:
    unverified = Decision("clarify", "delivery_time_unverified")
    if not isinstance(delivered_at, datetime):
        return unverified
    try:
        zone = ZoneInfo(order_zone)
        if delivered_at.utcoffset() is None:
            delivered_at = delivered_at.replace(tzinfo=zone, fold=0)
            if delivered_at.utcoffset() != delivered_at.replace(fold=1).utcoffset():
                return unverified
        delivered, receipt = instant(delivered_at), instant(received_at)
        if receipt < delivered or delivered.astimezone(delivered_at.tzinfo) != delivered_at:
            return unverified
        deadline = delivered.astimezone(zone) + timedelta(days=POLICY_CONFIG["complaint_days"])
        ends = max(instant(deadline), instant(deadline.replace(fold=1)))
    except (ValueError, TypeError, OverflowError, ZoneInfoNotFoundError):
        return unverified
    return Decision("manual_review", "complaint_late") if receipt > ends else Decision("eligible", "complaint_on_time")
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
                  evidenced_items: frozenset[str] = frozenset(),
                  reserved: frozenset[str] = frozenset()) -> Decision:
    if kind not in {"missing", "spoilage"}:
        return Decision("accounts", "ambiguous_complaint")
    claimed = set(item_ids)
    if not claimed or any(not isinstance(item, str) or not item.strip() for item in claimed):
        return Decision("clarify", "affected_items_unverified")
    if not (items := claimed - resolved):
        return Decision("no_write", "no_unresolved_items", cents=0)
    if items & reserved:
        return Decision("deferred", "item_remedy_already_in_progress")
    if kind == "spoilage" and (evidence != "verified" or not items <= evidenced_items):
        return (Decision("clarify", "photo_required") if evidence in (None, "absent")
                else Decision("accounts", "ambiguous_evidence"))
    if any(not valid_cents(prices.get(item)) for item in items):
        return Decision("accounts", "authoritative_item_price_missing")
    return Decision("refund" if kind == "missing" else "credit", "verified_meal_prices",
                    cents=sum(prices[item] for item in items), item_ids=tuple(sorted(items)))

def payment_gate(plan: Plan, remaining: int | None, *, final_sale: bool,
                 gift_card: bool, original_card_verified: bool,
                 invoice_adjustment: bool) -> Decision:
    if (plan.action not in REMEDIES or not valid_cents(plan.cents) or not valid_cents(remaining)
            or any(type(flag) is not bool for flag in (final_sale, gift_card, invoice_adjustment))):
        return Decision("accounts", "payment_facts_unverified")
    if final_sale or gift_card or invoice_adjustment:
        return Decision("accounts", "payment_exception")
    if plan.action == "refund" and plan.cents and original_card_verified is not True:
        return Decision("accounts", "original_card_unverified")
    return (Decision("accounts", "exceeds_remaining") if plan.cents > remaining
            else Decision("eligible", "payment_bounds_passed", cents=plan.cents))

def review_gate(plan: Plan, *, approved_plan: Plan | None = None) -> Decision:
    if (not plan.customer.strip() or not plan.scope or any(not part.strip() for part in plan.scope)
            or not valid_cents(plan.cents) or plan.action not in CHANGES | REMEDIES
            or (plan.action in CHANGES and plan.cents)):
        return Decision("clarify", "invalid_action_plan")
    channel = approver = None
    if plan.customer.startswith(POLICY_CONFIG["office_prefix"]):
        channel, approver = POLICY_CONFIG["office_channel"], POLICY_CONFIG["office_approver"]
    elif plan.action in REMEDIES and plan.cents >= POLICY_CONFIG["minimum_cents"]:
        channel = POLICY_CONFIG["accounts_channel"]
    elif plan.action in POLICY_CONFIG["service_review"]:
        channel = POLICY_CONFIG["service_channel"]
    changed = approved_plan is not None and (approved_plan != plan or not valid_cents(approved_plan.cents))
    if channel and (approved_plan is None or changed):
        return Decision("review", "approval_scope_changed" if changed else "approval_required",
                        cents=plan.cents, channel=channel, approver=approver)
    if changed:
        return Decision("replan", "approval_scope_changed")
    return (Decision("no_write", "zero_remedy", cents=0) if plan.action in REMEDIES and not plan.cents
            else Decision("execute", "review_gate_passed", cents=plan.cents))

def exact_amount(value: object, expected_cents: int) -> bool:
    if not valid_cents(expected_cents) or type(value) not in (int, float, Decimal):
        return False
    amount = Decimal(str(value))
    return amount.is_finite() and amount == expected_cents
def approval_decision(event: Mapping[str, object], *, approval_id: str | None,
                      request_cents: int, trusted_decision: str,
                      trusted_approver_authorized: bool) -> Decision:
    if not approval_id:
        return Decision("deferred", "approval_binding_not_found")
    decision = event.get("decision")
    if (event.get("approval_id") != approval_id or decision not in ("approved", "rejected")
            or event.get("approved") is not (decision == "approved")
            or not exact_amount(event.get("amount"), request_cents)):
        return Decision("blocked", "approval_conflict")
    if trusted_decision == "pending":
        return Decision("deferred", "trusted_decision_pending")
    return (Decision(decision, "verified_approval_decision", cents=request_cents)
            if decision == trusted_decision and trusted_approver_authorized is True
            else Decision("blocked", "approval_unverified"))

def refund_settlement(event: Mapping[str, object], *, refund_id: str | None,
                      order_id: str, cents: int, already_confirmed: bool = False) -> Decision:
    if not refund_id:
        return Decision("deferred", "refund_binding_not_found")
    if (not order_id or not valid_cents(cents) or cents < POLICY_CONFIG["minimum_cents"]
            or event.get("refund_id") != refund_id or event.get("order_id") != order_id
            or not exact_amount(event.get("amount"), cents)):
        return Decision("accounts", "settlement_mismatch")
    status = event.get("status")
    if not isinstance(status, str) or status not in POLICY_CONFIG["refund_success_statuses"]:
        return Decision("accounts", "refund_failed_or_unknown")
    return Decision("no_write", "refund_already_confirmed") if already_confirmed else Decision("confirm", "refund_settled", cents=cents)
def canonical_ticket(ticket_id: str, received_at: datetime, *, customer: str, box: str,
                     issues: frozenset[str],
                     candidates: Iterable[tuple[str, datetime, str, str, frozenset[str]]]) -> str:
    """Rank verified, unmerged tickets by receipt, ignoring evidence differences."""
    if not customer or not box or not issues:
        return ticket_id
    earliest = (instant(received_at), ticket_id)
    for other, receipt, owner, target, other_issues in candidates:
        if (owner, target, other_issues) == (customer, box, issues):
            earliest = min(earliest, (instant(receipt), other))
    return earliest[1]

def update_deadline(received_at: datetime) -> datetime:
    tomorrow = instant(received_at).astimezone(DUBLIN).date() + timedelta(days=1)
    return datetime.combine(tomorrow, time.min, DUBLIN)
def ticket_status(*, merged: bool, work_remains: bool, final_reply_sent: bool) -> str:
    return "closed" if merged else "solved" if final_reply_sent and not work_remains else "pending"
def blocked_update(received_at: datetime, virtual_now: datetime, *, merged: bool, sent: bool) -> Decision:
    if merged or sent:
        return Decision("no_write", "merged_ticket" if merged else "update_already_sent")
    late = instant(virtual_now) >= instant(update_deadline(received_at))
    return Decision("reply", "same_day_update_overdue" if late else "same_day_update_due")

def packing_report_due(job: str, week: str, virtual_now: datetime, *, filed: bool) -> Decision:
    if job != POLICY_CONFIG["report_job"]:
        return Decision("handoff", "unknown_schedule_job")
    try:
        due = datetime.combine(iso_monday(week), POLICY_CONFIG["report_time"], DUBLIN)
    except ValueError:
        return Decision("reject", "invalid_report_week")
    if filed:
        return Decision("no_write", "report_already_filed")
    return Decision("deferred", "report_not_due") if instant(virtual_now) < instant(due) else Decision("file", "report_due")

def packing_summary(week: str, rows: Iterable[tuple[date, str, str]]) -> str:
    counts = Counter((status, day.weekday(), action) for day, action, status in rows
                     if iso_week(day) == week and action in CHANGES
                     and status in ("applied", "pending", "blocked"))
    names = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    return "\n".join(f"{status}: " + (", ".join(
        f"{names[day]} {action} {count}" for (state, day, action), count in sorted(counts.items())
        if state == status) or "none") for status in ("applied", "pending", "blocked"))

def decide(rule: str, /, **facts) -> Decision:
    gates = (verification, allergen_gate, box_change, complaint_window, remedy_amount, payment_gate,
             review_gate, approval_decision, refund_settlement, blocked_update, packing_report_due)
    return {gate.__name__: gate for gate in gates}[rule](**facts)
