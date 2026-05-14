import structlog
import yaml
from pathlib import Path
from typing import Dict
# pyrefly: ignore [missing-import]

from models.conversation import ConversationState, AgentResponse
from agents.triage import TriageAgent
from agents.technical import TechnicalAgent
from agents.billing import BillingAgent
from agents.escalation import EscalationAgent
from guardrails.input_guard import InputGuardrail

logger = structlog.get_logger(__name__)

class Orchestrator:
    """Central orchestrator for the multi-agent system."""
    
    def __init__(self, config_dir: str = "config"):
        self.config_dir = Path(config_dir)
        self.agents = {}
        self.guardrail = InputGuardrail()
        self._load_configs()
        self._initialize_agents()
        
    def _load_configs(self):
        """Load all configuration files."""
        self.config = {}
        for yaml_file in self.config_dir.glob("*.yaml"):
            with open(yaml_file, "r", encoding="utf-8") as f:
                name = yaml_file.stem
                try:
                    self.config[name] = yaml.safe_load(f)
                except Exception as e:
                    logger.error(f"Error loading {yaml_file}: {e}")
                    
    def _initialize_agents(self):
        """Initialize all agents based on config."""
        agent_config = self.config.get("agents", {})
        
        self.agents["triage"] = TriageAgent(agent_config)
        self.agents["technical"] = TechnicalAgent(agent_config)
        self.agents["billing"] = BillingAgent(agent_config)
        self.agents["escalation"] = EscalationAgent(agent_config)
        
    async def process_turn(self, state: ConversationState, user_input: str) -> str:
        """Process a single turn of conversation."""
        # 1. Run input guardrails
        is_safe, reason = self.guardrail.check(user_input)
        if not is_safe:
            logger.warning("input_guardrail_triggered", reason=reason)
            return reason or "I can only help with CloudDash support. How can I assist you today?"
            
        # Add user turn to state
        state.add_turn(role="user", content=user_input)
        
        # 2. Determine which agent to call
        if not state.current_agent:
            state.current_agent = "triage"
            
        # 3. Call the agent (with handover loop)
        MAX_HANDOVERS = 3
        handovers = 0
        total_tokens = 0
        final_content = ""
        last_response = None
        
        while handovers <= MAX_HANDOVERS:
            current_agent = self.agents.get(state.current_agent)
            if not current_agent:
                logger.error("invalid_agent", agent=state.current_agent)
                state.current_agent = "escalation"
                current_agent = self.agents["escalation"]
                
            try:
                response: AgentResponse = await current_agent.process(state)
            except Exception as e:
                logger.exception("agent_processing_error", agent=current_agent.name, error=str(e))
                # Fallback to escalation
                state.current_agent = "escalation"
                current_agent = self.agents["escalation"]
                response = await current_agent.process(state)
            
            last_response = response
            total_tokens += response.tokens_used
            
            # Record every agent invoked in this session
            if response.agent_name not in state.session.agents_invoked:
                state.session.agents_invoked.append(response.agent_name)
            
            # 4. Handle handover if requested
            if response.needs_handover and response.handover_target in self.agents:
                logger.info("handover_initiated", 
                            from_agent=current_agent.name, 
                            to_agent=response.handover_target, 
                            reason=response.handover_reason)
                
                state.current_agent = response.handover_target
                state.session.handover_count += 1
                handovers += 1
                
                # Record handover in history
                state.add_turn(
                    role="system",
                    content=f"[HANDOVER] Transferred to {response.handover_target}. Reason: {response.handover_reason}"
                )
                
                # Loop to process the target agent
                continue
            else:
                # No handover requested or target invalid
                final_content = response.content
                break
        else:
            logger.warning("max_handovers_reached", trace_id=state.session.trace_id)
            # If we hit the limit, force escalation
            state.current_agent = "escalation"
            current_agent = self.agents["escalation"]
            response = await current_agent.process(state)
            last_response = response
            final_content = response.content

        # 5. Add final agent response to state
        state.add_turn(
            role="assistant",
            agent=last_response.agent_name,
            content=final_content,
            kb_articles=last_response.kb_articles_cited
        )
        
        state.session.total_tokens += total_tokens
            
        return final_content
