import pytest
from handover.protocol import HandoverPayload, ContextSnapshot

def test_handover_payload_validation():
    snapshot = ContextSnapshot(
        intent="TECHNICAL",
        history_summary="User asked about alert delays."
    )
    
    payload = HandoverPayload(
        source_agent="triage",
        target_agent="technical",
        reason="Needs technical support",
        context_snapshot=snapshot
    )
    
    assert payload.source_agent == "triage"
    assert payload.target_agent == "technical"

def test_handover_invalid_same_agent():
    snapshot = ContextSnapshot(
        intent="TECHNICAL",
        history_summary="User asked about alert delays."
    )
    
    with pytest.raises(ValueError, match="Cannot hand over to the same agent"):
        payload = HandoverPayload(
            source_agent="triage",
            target_agent="triage",
            reason="Routing to self",
            context_snapshot=snapshot
        )
        payload.validate_or_raise()
