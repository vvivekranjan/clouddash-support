"""Structured JSON logging for CloudDash support system."""

import json
import os
import structlog
from datetime import datetime

def get_logger(name: str = "clouddash"):
    """Get a structlog logger instance."""
    return structlog.get_logger(name)


def log_to_session_file(trace_id: str, event_type: str, data: dict):
    """Write a structured log entry to the session's JSONL log file."""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, f"{trace_id}.jsonl")
    entry = {
        "event": event_type,
        "timestamp": datetime.utcnow().isoformat(),
        "trace_id": trace_id,
        **data,
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def log_agent_call(trace_id: str, agent: str, tokens: int, model: str):
    """Log an LLM agent call."""
    log_to_session_file(trace_id, "agent_call", {
        "agent": agent,
        "tokens": tokens,
        "model": model,
    })


def log_retrieval(trace_id: str, query: str, results: list, latency_ms: float):
    """Log a RAG retrieval event."""
    log_to_session_file(trace_id, "retrieval", {
        "query": query[:200],
        "results": [r.get("article_id", "?") if isinstance(r, dict) else str(r) for r in results],
        "latency_ms": round(latency_ms, 1),
    })


def log_error(trace_id: str, error_type: str, agent: str, message: str):
    """Log an error event."""
    log_to_session_file(trace_id, "error", {
        "error_type": error_type,
        "agent": agent,
        "message": message,
    })


def log_session_summary(trace_id: str, total_tokens: int,
                        agents_invoked: list, handover_count: int,
                        outcome: str = "completed"):
    """Log a session summary at session end."""
    log_to_session_file(trace_id, "session_summary", {
        "total_tokens": total_tokens,
        "agents_invoked": agents_invoked,
        "handover_count": handover_count,
        "outcome": outcome,
    })
