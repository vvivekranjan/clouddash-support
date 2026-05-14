import structlog
from agents.base import BaseAgent
from models.conversation import ConversationState, AgentResponse

logger = structlog.get_logger(__name__)

class TriageAgent(BaseAgent):
    """Agent responsible for classifying intent and routing."""
    
    def __init__(self, config: dict):
        super().__init__("triage", "Triage Agent", config)
        
    async def process(self, state: ConversationState) -> AgentResponse:
        system_prompt = self._build_system_prompt(state)
        messages = state.get_history_messages(max_turns=3) # We only need recent context for triage
        
        logger.info("triage_agent_processing", trace_id=state.session.trace_id)
        
        # Add explicit instruction to the end of history if needed
        # Or let the LLM just respond to the history
        content, tokens = await self._call_llm(system_prompt, messages, state)
        
        # Parse output
        route_to = "escalation" # fallback
        reason = "Could not parse routing decision"
        
        # Parse fields
        parsed = {}
        for line in content.split("\n"):
            line = line.strip()
            if ":" in line:
                key, val = line.split(":", 1)
                parsed[key.strip().upper()] = val.strip()
                
        VALID_AGENTS = ["technical", "billing", "escalation"]
        
        if "ROUTE_TO" in parsed:
            candidate = parsed["ROUTE_TO"].lower()
            if candidate in VALID_AGENTS:
                route_to = candidate
            else:
                logger.warning("invalid_routing_target", target=candidate)
                route_to = "escalation"
                reason = f"Routing target '{candidate}' is invalid."
        if "REASON" in parsed:
            reason = parsed["REASON"]
            
        # Update state with parsed entities if available
        if "INTENT" in parsed:
            state.intent = parsed["INTENT"]
        if "CUSTOMER_ID" in parsed and parsed["CUSTOMER_ID"] != "UNKNOWN":
            state.customer_id = parsed["CUSTOMER_ID"]
        if "PLAN_TIER" in parsed and parsed["PLAN_TIER"] != "UNKNOWN":
            state.plan_tier = parsed["PLAN_TIER"]
        if "SENTIMENT" in parsed:
            state.sentiment = parsed["SENTIMENT"]
            
        if "ENTITIES" in parsed and parsed["ENTITIES"] != "UNKNOWN":
            state.entities["extracted"] = parsed["ENTITIES"]
            
        logger.info("triage_decision", route_to=route_to, intent=state.intent)
        
        # The Triage Agent technically doesn't respond to the user directly,
        # it just routes. So we'll encode the routing as a handover.
        return AgentResponse(
            agent_name=self.name,
            content=f"Routing to {route_to}...",
            needs_handover=True,
            handover_target=route_to,
            handover_reason=reason,
            tokens_used=tokens
        )
