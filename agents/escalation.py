import structlog
from agents.base import BaseAgent
from models.conversation import ConversationState, AgentResponse

logger = structlog.get_logger(__name__)

class EscalationAgent(BaseAgent):
    """Escalation Support Agent."""
    
    def __init__(self, config: dict):
        super().__init__("escalation", "Escalation Agent", config)

    async def process(self, state: ConversationState) -> AgentResponse:
        system_prompt = self._build_system_prompt(state)
        messages = state.get_history_messages(max_turns=6)
        
        logger.info("escalation_agent_processing", trace_id=state.session.trace_id)
        
        # The LLM will generate the response and the structured packet.
        content, tokens = await self._call_llm(system_prompt, messages, state)
        
        # We could parse out the packet from the content if it's mixed in,
        # but the prompt says: "Format your response to the customer clearly, explaining: What info has been shared..."
        # So the content is for the user. We will just use the entire content.
        
        # We don't need handover from escalation, it is the final state for the bot.
        
        return AgentResponse(
            agent_name=self.name,
            content=content.strip(),
            kb_articles_cited=[],
            needs_handover=False,
            tokens_used=tokens
        )
