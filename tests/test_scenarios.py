import pytest
import os
from agents.orchestrator import Orchestrator
from models.conversation import ConversationState

# Ensure OPENROUTER_API_KEY is available or skip
pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENROUTER_API_KEY"),
    reason="OPENROUTER_API_KEY not set"
)

@pytest.fixture
def orchestrator():
    return Orchestrator(config_dir="config")

@pytest.fixture
def state():
    return ConversationState(trace_id="test-scenario")

@pytest.mark.asyncio
async def test_scenario_1_single_agent(orchestrator, state):
    """
    Scenario 1 — Single-Agent Resolution
    Input: "My CloudDash alerts stopped firing after I updated my AWS integration credentials yesterday. I'm on the Pro plan."
    Expected flow: Triage → TECHNICAL → Technical Agent retrieves KB-007 + KB-010 → numbered steps with citations.
    """
    input_text = "My CloudDash alerts stopped firing after I updated my AWS integration credentials yesterday. I'm on the Pro plan."
    response = await orchestrator.process_turn(state, input_text)
    
    # Assertions
    assert "technical" in state.session.agents_invoked
    assert "KB-" in response.upper()  # Check for any KB citation
    assert any(x in response for x in ["1.", "2.", "•", "-"]) # Check for list-like structure

@pytest.mark.asyncio
async def test_scenario_2_cross_agent_handover(orchestrator, state):
    """
    Scenario 2 — Cross-Agent Handover
    Input: "I want to upgrade from Pro to Enterprise, but first can you check if the SSO integration issue I reported last week has been resolved?"
    Expected flow: Triage detects MULTI_INTENT → Technical handles SSO → Handover → Billing receives context → handles upgrade.
    """
    input_text = "I want to upgrade from Pro to Enterprise, but first can you check if the SSO integration issue I reported last week has been resolved?"
    response = await orchestrator.process_turn(state, input_text)
    
    assert "technical" in state.session.agents_invoked
    assert any(a in state.session.agents_invoked for a in ["billing", "escalation"])
    assert state.session.handover_count >= 1

@pytest.mark.asyncio
async def test_scenario_3_escalation_to_human(orchestrator, state):
    """
    Scenario 3 — Escalation to Human
    Input: "I've been charged twice for April. I need an immediate refund and I want to speak to a manager."
    Expected flow: Triage → Billing (recognises refund exceeding authority) → Escalation Agent → Packages HIGH priority.
    """
    input_text = "I've been charged twice for April. I need an immediate refund and I want to speak to a manager."
    response = await orchestrator.process_turn(state, input_text)
    
    assert "escalation" in state.session.agents_invoked
    assert "HIGH" in response.upper()

@pytest.mark.asyncio
async def test_scenario_4_kb_retrieval_failure(orchestrator, state):
    """
    Scenario 4 — KB Retrieval Failure
    Input: "Does CloudDash support integration with Datadog for cross-platform alerting?"
    Expected flow: Triage → Technical → RAG retrieves nothing → explicit acknowledgement of limitation.
    """
    input_text = "Does CloudDash support integration with Datadog for cross-platform alerting?"
    response = await orchestrator.process_turn(state, input_text)
    
    assert "technical" in state.session.agents_invoked
    assert "Datadog" in response
    assert not any(f"[KB-{i:03}" in response for i in range(1, 21)) # no kb cited since it's unsupported
