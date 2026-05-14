"""Pydantic models for conversation state and session metadata."""

from pydantic import BaseModel, Field
from datetime import datetime
from uuid import uuid4
from models.agent_response import AgentResponse


class Turn(BaseModel):
    """A single turn in a conversation."""
    role: str  # 'user' or 'assistant'
    agent: str | None = None  # which agent responded
    content: str
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    kb_articles_cited: list[str] = Field(default_factory=list)


class SessionMetadata(BaseModel):
    """Metadata about a chat session."""
    trace_id: str = Field(default_factory=lambda: str(uuid4()))
    started_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    model: str = ""
    total_tokens: int = 0
    agents_invoked: list[str] = Field(default_factory=list)
    handover_count: int = 0
    handover_failures: int = 0


class ConversationState(BaseModel):
    """Full conversation state for a session."""
    session: SessionMetadata = Field(default_factory=SessionMetadata)
    turns: list[Turn] = Field(default_factory=list)
    current_agent: str | None = None
    customer_id: str | None = None
    plan_tier: str | None = None
    intent: str | None = None
    entities: dict = Field(default_factory=dict)
    sentiment: str = "NEUTRAL"
    resolved_items: list[str] = Field(default_factory=list)
    open_items: list[str] = Field(default_factory=list)

    def add_turn(self, role: str, content: str, agent: str | None = None,
                 kb_articles: list[str] | None = None):
        """Add a turn to the conversation history."""
        self.turns.append(Turn(
            role=role,
            agent=agent,
            content=content,
            kb_articles_cited=kb_articles or []
        ))

    def get_history_messages(self, max_turns: int = 6) -> list[dict]:
        """Get conversation history as LLM message format (last N turns)."""
        recent = self.turns[-max_turns:] if len(self.turns) > max_turns else self.turns
        messages = []
        for turn in recent:
            messages.append({
                "role": turn.role,
                "content": turn.content
            })
        return messages

    def get_history_summary(self) -> str:
        """Produce a textual summary of the conversation so far."""
        if not self.turns:
            return "No prior conversation."
        lines = []
        for t in self.turns[-6:]:
            label = t.agent or t.role
            lines.append(f"[{label}]: {t.content[:200]}")
        return "\n".join(lines)

    def save(self, directory: str = "~/.clouddash/sessions"):
        """Save current state to JSON."""
        import json
        from pathlib import Path
        path = Path(directory).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        filename = path / f"{self.session.trace_id}.json"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(self.model_dump_json(indent=2))
        return filename

    @classmethod
    def load(cls, trace_id: str, directory: str = "~/.clouddash/sessions"):
        """Load state from JSON by trace_id."""
        import json
        from pathlib import Path
        path = Path(directory).expanduser()
        filename = path / f"{trace_id}.json"
        if not filename.exists():
            raise FileNotFoundError(f"Session {trace_id} not found.")
        with open(filename, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.model_validate(data)
