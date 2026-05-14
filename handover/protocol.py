"""Pydantic models and helpers for agent handover protocol."""

from datetime import datetime
from uuid import uuid4

from pydantic import BaseModel, Field


class ContextSnapshot(BaseModel):
    """Context preserved across agent handovers."""
    customer_id: str | None = None
    plan_tier: str | None = None
    intent: str = "GENERAL"
    entities: dict = Field(default_factory=dict)
    sentiment: str = "NEUTRAL"
    history_summary: str = ""
    resolved_items: list[str] = Field(default_factory=list)
    open_items: list[str] = Field(default_factory=list)


class HandoverPayload(BaseModel):
    """Full handover payload passed between agents."""
    trace_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    source_agent: str
    target_agent: str
    reason: str
    context_snapshot: ContextSnapshot

    def validate_or_raise(self):
        """Validate the payload before routing."""
        if not self.reason:
            raise ValueError("Handover reason must not be empty")
        if self.source_agent == self.target_agent:
            raise ValueError("Cannot hand over to the same agent")


def build_handover(source: str, target: str, reason: str,
                   trace_id: str, conversation_state) -> HandoverPayload:
    """Build a HandoverPayload from the current conversation state."""
    snapshot = ContextSnapshot(
        customer_id=conversation_state.customer_id,
        plan_tier=conversation_state.plan_tier,
        intent=conversation_state.intent or "GENERAL",
        entities=conversation_state.entities,
        sentiment=conversation_state.sentiment,
        history_summary=conversation_state.get_history_summary(),
        resolved_items=list(conversation_state.resolved_items),
        open_items=list(conversation_state.open_items),
    )
    payload = HandoverPayload(
        trace_id=trace_id,
        source_agent=source,
        target_agent=target,
        reason=reason,
        context_snapshot=snapshot,
    )
    payload.validate_or_raise()
    return payload
