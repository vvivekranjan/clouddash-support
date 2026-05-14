"""Output guardrails: PII redaction and policy enforcement."""

import re
import yaml
import os

class OutputGuardrail:
    """Class-based interface for output guardrails."""
    
    def __init__(self):
        self._config = None
        self._config_path = os.path.join(os.path.dirname(__file__), "..", "config", "guardrails.yaml")

    def _load_config(self):
        if self._config is None:
            with open(self._config_path, "r", encoding="utf-8") as f:
                self._config = yaml.safe_load(f)
        return self._config

    def redact_pii(self, text: str) -> str:
        """Replace PII patterns with [REDACTED]."""
        config = self._load_config()
        result = text
        for pattern_name, pattern in config.get("pii_patterns", {}).items():
            result = re.sub(pattern, "[REDACTED]", result)
        return result

    def check(self, response: str, retrieved_chunks: list[str] | None = None) -> str:
        """Run all output guardrails on a response."""
        result = self.redact_pii(response)
        # Add other filters if needed
        return result
