"""Append-only JSONL audit trail for handover events."""

import json
import os
from datetime import datetime
from handover.protocol import HandoverPayload


def get_audit_log_path(trace_id: str) -> str:
    """Get the audit log file path for a given trace."""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    return os.path.join(log_dir, f"{trace_id}.jsonl")


def log_handover(payload: HandoverPayload):
    """Append a handover event to the session's JSONL audit log."""
    path = get_audit_log_path(payload.trace_id)
    entry = {
        "event": "handover",
        "timestamp": datetime.utcnow().isoformat(),
        "source_agent": payload.source_agent,
        "target_agent": payload.target_agent,
        "reason": payload.reason,
        "context_snapshot": payload.context_snapshot.model_dump(),
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def log_event(trace_id: str, event_type: str, data: dict):
    """Log a generic event to the session's JSONL audit log."""
    path = get_audit_log_path(trace_id)
    entry = {
        "event": event_type,
        "timestamp": datetime.utcnow().isoformat(),
        **data,
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
