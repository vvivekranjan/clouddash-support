from datetime import datetime
from pydantic import BaseModel, Field


class RoutingDecision(BaseModel):
    route_to: str
    reason: str
    intent: str = "GENERAL"
    customer_id: str | None = None
    plan_tier: str | None = None
    entities: dict = Field(default_factory=dict)
    sentiment: str = "NEUTRAL"
    urgency: str = "NORMAL"


class AgentResponse(BaseModel):
    agent_name: str
    content: str
    kb_articles_cited: list[str] = Field(default_factory=list)
    needs_handover: bool = False
    handover_target: str | None = None
    handover_reason: str | None = None
    tokens_used: int = 0


class EscalationPacket(BaseModel):
    priority: str
    issue_summary: str
    resolution_attempts: list[str] = Field(default_factory=list)
    sentiment: str = "NEUTRAL"
    recommended_team: str = "General Support"
    full_context_snapshot: dict = Field(default_factory=dict)
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
