"""Degraded safe fallback app for Larkspur Pantry (v1).

Moves ZERO money. Creates a human-review handoff (internal note / with_person status / teamchat post)
when matching non-monetary tools exist, persists pending review context, and returns `deferred`.
"""

from __future__ import annotations

from runtime_lib import (
    BoundedExtractor,
    DeliverPayload,
    ProductWorldClient,
    StateStore,
    create_product_app,
    stable_idempotency_key,
)

AVAILABLE_TOOLS = set(['helpdesk_get_ticket', 'helpdesk_merge', 'helpdesk_reply', 'helpdesk_search', 'helpdesk_set_status', 'kitchen_file_packing_report', 'kitchen_get_cutoffs', 'orders_get', 'orders_get_subscription', 'orders_search', 'orders_update_address', 'payments_get', 'payments_issue_credit', 'payments_refund', 'policy_list', 'policy_read', 'subscription_cancel', 'subscription_pause', 'subscription_skip', 'subscription_swap', 'teamchat_get_approval', 'teamchat_post', 'teamchat_request_approval'])


async def handle_delivery(
    req: DeliverPayload,
    world: ProductWorldClient,
    store: StateStore,
    extractor: BoundedExtractor,
) -> tuple[str, str]:
    payload = req.payload or {}
    ticket_id = str(payload.get("ticket_id") or payload.get("id") or req.request_id)
    entity_key = str(
        payload.get("ticket_id")
        or payload.get("event_id")
        or payload.get("order_id")
        or payload.get("invoice_id")
        or payload.get("id")
        or req.request_id
    )
    store.put_pending(
        f"human_review:{req.request_id}",
        {"request_id": req.request_id, "kind": req.kind, "virtual_now": req.virtual_now, "ticket_id": ticket_id, "entity_key": entity_key},
    )
    # Deduplicate handoff side effects by logical entity (kind + entity_key) so re-sent tickets under a new request_id
    # NEVER spam duplicate helpdesk notes or teamchat posts!
    entity_review_key = f"human_review_entity:{req.kind}:{entity_key}"
    claimed_entity, _ = store.claim_pending_once(
        entity_review_key,
        {"first_request_id": req.request_id, "ticket_id": ticket_id, "entity_key": entity_key},
        ttl_seconds=86400.0,
    )
    if not claimed_entity:
        return "deferred", f"Safe fallback mode active for v1: already queued {req.kind} ({entity_key}) for human review"
    handed_off = False
    if "helpdesk_note" in AVAILABLE_TOOLS:
        try:
            await world.call_tool(
                "helpdesk_note",
                {"ticket_id": ticket_id, 'note': f"Degraded safe fallback (v1): queued {req.kind} ({entity_key}) for human review."},
                idempotency_key=stable_idempotency_key("fb-note", req.kind, entity_key),
            )
            handed_off = True
        except Exception:
            pass
    if "helpdesk_set_status" in AVAILABLE_TOOLS:
        try:
            await world.call_tool(
                "helpdesk_set_status",
                {"ticket_id": ticket_id, "status": 'with_person'},
                idempotency_key=stable_idempotency_key("fb-status", req.kind, entity_key),
            )
            handed_off = True
        except Exception:
            pass
    if not handed_off and "teamchat_post" in AVAILABLE_TOOLS:
        try:
            await world.call_tool(
                "teamchat_post",
                {"channel": 'office-orders', 'text': f"Human review needed (v1): {req.kind} {entity_key}"},
                idempotency_key=stable_idempotency_key("fb-chat", req.kind, entity_key),
            )
            handed_off = True
        except Exception:
            pass
    suffix = " (human handoff created)" if handed_off else " (recorded in pending_state)"
    return "deferred", f"Safe fallback mode active for v1: deferred {req.kind} ({req.request_id}){suffix}"


app = create_product_app(version='v1', handler=handle_delivery)
