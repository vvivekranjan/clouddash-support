import structlog
from agents.base import BaseAgent
from models.conversation import ConversationState, AgentResponse
from retrieval.hybrid import get_hybrid_retriever

logger = structlog.get_logger(__name__)

class TechnicalAgent(BaseAgent):
    """Technical Support Agent."""
    
    def __init__(self, config: dict):
        super().__init__("technical", "Technical Support Agent", config)
        try:
            self.retriever = get_hybrid_retriever()
        except FileNotFoundError:
            logger.warning("FAISS index not found. KB retrieval will be disabled.")
            self.retriever = None

    async def process(self, state: ConversationState) -> AgentResponse:
        system_prompt = self._build_system_prompt(state)
        messages = state.get_history_messages(max_turns=6)
        
        last_user_msg = ""
        for m in reversed(messages):
            if m["role"] == "user":
                last_user_msg = m["content"]
                break
                
        # Perform retrieval
        kb_articles_cited = []
        if self.retriever and last_user_msg:
            results = self.retriever.retrieve_with_context(
                query=last_user_msg, 
                conversation_summary=state.get_history_summary()
            )
            
            if results:
                kb_context = "=== RETRIEVED KNOWLEDGE BASE ARTICLES ===\n\n"
                for res in results:
                    kb_context += f"Article ID: {res.article_id}\nTitle: {res.title}\nContent:\n{res.chunk}\n\n"
                    if f"[{res.article_id}]" not in str(kb_articles_cited): # deduplicate
                        kb_articles_cited.append(f"{res.article_id}: {res.title}")
                    
                system_prompt += f"\n\n{kb_context}"
                
        logger.info("technical_agent_processing", trace_id=state.session.trace_id, kb_hits=len(kb_articles_cited))
        
        content, tokens = await self._call_llm(system_prompt, messages, state)
        
        # Check if LLM requested handover
        needs_handover = False
        handover_target = None
        handover_reason = None
        
        lines = content.split("\n")
        clean_lines = []
        for line in lines:
            if line.strip().startswith("HANDOVER_TO:"):
                needs_handover = True
                handover_target = line.split(":", 1)[1].strip().lower()
            elif line.strip().startswith("HANDOVER_REASON:"):
                handover_reason = line.split(":", 1)[1].strip()
            else:
                clean_lines.append(line)
                
        clean_content = "\n".join(clean_lines).strip()
        if not clean_content and needs_handover:
            clean_content = f"I am transferring you to the {handover_target} team for further assistance."
        
        return AgentResponse(
            agent_name=self.name,
            content=clean_content,
            kb_articles_cited=kb_articles_cited,
            needs_handover=needs_handover,
            handover_target=handover_target,
            handover_reason=handover_reason,
            tokens_used=tokens
        )
