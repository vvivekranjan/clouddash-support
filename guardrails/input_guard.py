"""Input guardrails: prompt injection detection and off-topic filtering."""

import re
import yaml
import os

class InputGuardrail:
    """Class-based interface for input guardrails."""
    
    def __init__(self):
        self._config = None
        self._config_path = os.path.join(os.path.dirname(__file__), "..", "config", "guardrails.yaml")

    def _load_config(self):
        if self._config is None:
            with open(self._config_path, "r", encoding="utf-8") as f:
                self._config = yaml.safe_load(f)
        return self._config

    def detect_injection(self, user_input: str) -> bool:
        """Check if user input contains prompt injection patterns."""
        config = self._load_config()
        text_lower = user_input.lower()
        for pattern in config.get("injection_patterns", []):
            if pattern.startswith("\\") or pattern.startswith("^") or "*" in pattern:
                # Regex pattern
                try:
                    if re.search(pattern, text_lower, re.IGNORECASE):
                        return True
                except re.error:
                    # Fallback to literal if regex is invalid
                    if pattern in text_lower:
                        return True
            else:
                if pattern.lower() in text_lower:
                    return True
        return False

    def is_off_topic(self, user_input: str) -> bool:
        """Check if user input is off-topic."""
        config = self._load_config()
        text_lower = user_input.lower()
        if len(text_lower.split()) <= 5:
            return False
        on_topic_keywords = config.get("on_topic_keywords", [])
        for keyword in on_topic_keywords:
            if keyword.lower() in text_lower:
                return False
        return True

    def check(self, user_input: str) -> tuple[bool, str | None]:
        """Run all input guardrails. Returns (is_safe, rejection_message)."""
        config = self._load_config()
        if self.detect_injection(user_input):
            return False, config.get("injection_response", 
                                     "I can only help with CloudDash support. How can I assist you today?")
        if self.is_off_topic(user_input):
            return False, ("I'm specifically designed to help with CloudDash-related questions. "
                           "How can I assist you with CloudDash today?")
        return True, None
