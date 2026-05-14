import httpx
import os
import structlog
import yaml
import asyncio
from pathlib import Path
from typing import Dict, List

from models.conversation import ConversationState, AgentResponse
from logging_utils import log_agent_call

logger = structlog.get_logger(__name__)

# Fallback models in case env variables are missing
DEFAULT_MODEL = "openai/gpt-4o-mini"

class BaseAgent:
    """Base class for all CloudDash agents."""
    
    def __init__(self, name: str, display_name: str, config: dict):
        self.name = name
        self.display_name = display_name
        self.config = config
        self.master_prompt = config.get("master_prompt", "")
        
        # Find agent specific config
        self.agent_config = next(
            (a for a in config.get("agents", []) if a["name"] == name), 
            {}
        )
        self.system_prompt_addendum = self.agent_config.get("system_prompt_addendum", "")
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "")
        self.model = os.environ.get("LLM_MODEL", DEFAULT_MODEL)

        # Load limits
        self.limits = {}
        limits_path = Path("config/limits.yaml")
        if limits_path.exists():
            with open(limits_path, "r", encoding="utf-8") as f:
                self.limits = yaml.safe_load(f)
        
    def _check_rate_limit(self, state: ConversationState) -> bool:
        """Check if the session has exceeded its token limit."""
        max_tokens = self.limits.get("rate_limiting", {}).get("max_tokens_per_session", 50000)
        if state.session.total_tokens >= max_tokens:
            logger.warning("rate_limit_exceeded", trace_id=state.session.trace_id, tokens=state.session.total_tokens)
            return False
        return True
        
    def _build_system_prompt(self, state: ConversationState) -> str:
        """Combine master prompt, agent specific prompt, and current state into the system prompt."""
        prompt = f"{self.master_prompt}\n\n{self.system_prompt_addendum}"
        
        # Inject state information if present
        context_parts = []
        if state.customer_id:
            context_parts.append(f"CUSTOMER_ID: {state.customer_id}")
        if state.plan_tier:
            context_parts.append(f"PLAN_TIER: {state.plan_tier}")
        if state.intent:
            context_parts.append(f"INTENT: {state.intent}")
        if state.resolved_items:
            context_parts.append(f"RESOLVED_ITEMS: {', '.join(state.resolved_items)}")
        if state.open_items:
            context_parts.append(f"OPEN_ITEMS: {', '.join(state.open_items)}")
            
        if context_parts:
            prompt += "\n\n=== CURRENT CONTEXT ===\n" + "\n".join(context_parts)
            
        return prompt

    async def _call_llm(self, system_prompt: str, messages: List[Dict[str, str]], state: ConversationState) -> tuple[str, int]:
        """Call OpenRouter API."""
        if not self._check_rate_limit(state):
            return "I apologize, but the session limit has been reached. Please start a new session.", 0

        # Refresh API key and model from environment in case they were loaded via dotenv
        api_key = self.api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            logger.warning("OPENROUTER_API_KEY not set. Using dummy response.")
            return "This is a dummy response. Please set OPENROUTER_API_KEY.", 0
            
        # Determine model to use (prefer session override, then env, then default)
        model_to_use = state.session.model or os.environ.get("LLM_MODEL") or self.model
            
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "https://clouddash.com",
            "X-Title": "CloudDash Multi-Agent System",
            "Content-Type": "application/json"
        }
        
        api_messages = [{"role": "system", "content": system_prompt}] + messages
        
        payload = {
            "model": model_to_use,
            "messages": api_messages,
            "temperature": 0.1,  # Keep temperature low for support context
            "max_tokens": 1024
        }
        
        max_retries = 3
        for attempt in range(max_retries):
            async with httpx.AsyncClient() as client:
                try:
                    response = await client.post(url, headers=headers, json=payload, timeout=30.0)
                    response.raise_for_status()
                    data = response.json()
                    
                    content = data["choices"][0]["message"]["content"]
                    tokens = data.get("usage", {}).get("total_tokens", 0)
                    
                    log_agent_call(state.session.trace_id, self.name, tokens, model_to_use)
                    
                    return content, tokens
                except httpx.HTTPStatusError as e:
                    if e.response.status_code == 429 or e.response.status_code >= 500:
                        logger.warning("llm_api_retry", attempt=attempt+1, status=e.response.status_code)
                        if attempt < max_retries - 1:
                            await asyncio.sleep(2 ** attempt)
                            continue
                    logger.error("llm_api_error", status_code=e.response.status_code, error=e.response.text)
                    return "I apologize, but I am experiencing technical difficulties reaching my processing backend. Please try again in a moment.", 0
                except Exception as e:
                    logger.error("llm_connection_error", error=str(e), attempt=attempt+1)
                    if attempt < max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    return "I apologize, but I'm having trouble connecting to my service. Please try again later.", 0

    async def process(self, state: ConversationState) -> AgentResponse:
        """Process the conversation state and return an AgentResponse. Must be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement process()")
