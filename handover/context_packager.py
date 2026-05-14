from handover.protocol import ContextSnapshot
from models.conversation import ConversationState


def build_context_snapshot(state: ConversationState) -> ContextSnapshot:
    """Build a ContextSnapshot from the current conversation state."""
    return ContextSnapshot(
        customer_id=state.customer_id,
        plan_tier=state.plan_tier,
        intent=state.intent or "GENERAL",
        entities=state.entities,
        sentiment=state.sentiment,
        history_summary=state.get_history_summary(),
        resolved_items=list(state.resolved_items),
        open_items=list(state.open_items),
    )


def format_context_for_prompt(snapshot: ContextSnapshot) -> str:
    """Format a context snapshot as a string for injection into LLM prompts."""
    parts = [
        "=== HANDOVER CONTEXT ===",
        f"Customer ID: {snapshot.customer_id or 'Unknown'}",
        f"Plan Tier: {snapshot.plan_tier or 'Unknown'}",
        f"Intent: {snapshot.intent}",
        f"Sentiment: {snapshot.sentiment}",
    ]
    if snapshot.entities:
        parts.append(f"Entities: {snapshot.entities}")
    if snapshot.resolved_items:
        parts.append(f"Resolved: {', '.join(snapshot.resolved_items)}")
    if snapshot.open_items:
        parts.append(f"Open: {', '.join(snapshot.open_items)}")
    parts.append(f"History Summary:\n{snapshot.history_summary}")
    parts.append("=== END HANDOVER CONTEXT ===")
    return "\n".join(parts)
