import json

import pytest

from swarm import Agent, Swarm
from swarm.checkpoint import FileCheckpointStore
from tests.mock_client import MockOpenAIClient
from tests.test_resume import assistant_response


def test_checkpoint_resume_restores_handoff_agent_registry(tmp_path):
    calls = []

    def transfer_to_refund_specialist():
        calls.append("transfer")
        return refund_agent

    def check_refund_policy(order_id: str):
        calls.append(("check_refund_policy", order_id))
        return "Refund policy allows this order."

    triage_agent = Agent(
        name="Triage",
        functions=[transfer_to_refund_specialist],
    )
    refund_agent = Agent(
        name="Refund Specialist",
        functions=[check_refund_policy],
    )
    messages = [{"role": "user", "content": "Please refund ORD-H"}]
    stub_dir = tmp_path / "stubs"
    stub_path = stub_dir / "handoff-resume.checkpoint.json"

    first_client = MockOpenAIClient()
    first_client.chat.completions.create.side_effect = [
        assistant_response(
            [
                {
                    "id": "call-transfer",
                    "name": "transfer_to_refund_specialist",
                    "args": {},
                }
            ]
        ),
        RuntimeError("simulated process restart before next model call"),
    ]
    first_store = FileCheckpointStore(stub_dir)

    with pytest.raises(RuntimeError, match="simulated process restart"):
        Swarm(client=first_client).run(
            agent=triage_agent,
            messages=messages,
            checkpoint_store=first_store,
            run_id="handoff-resume",
            agents=[triage_agent, refund_agent],
        )

    before_restart = json.loads(stub_path.read_text(encoding="utf-8"))
    assert before_restart["active_agent_name"] == "Refund Specialist"
    assert before_restart["completed_call_ids"] == ["call-transfer"]

    restarted_client = MockOpenAIClient()
    restarted_client.set_sequential_responses(
        [
            assistant_response(
                [
                    {
                        "id": "call-policy",
                        "name": "check_refund_policy",
                        "args": {"order_id": "ORD-H"},
                    }
                ]
            ),
            assistant_response([], content="Refund specialist resumed."),
        ]
    )
    restarted_store = FileCheckpointStore(stub_dir)

    response = Swarm(client=restarted_client).run(
        agent=triage_agent,
        messages=messages,
        checkpoint_store=restarted_store,
        run_id="handoff-resume",
        agents=[triage_agent, refund_agent],
    )

    assert calls == ["transfer", ("check_refund_policy", "ORD-H")]
    assert response.agent == refund_agent
    assert response.messages[-1]["content"] == "Refund specialist resumed."
    assert any(
        message["role"] == "tool"
        and message["tool_name"] == "check_refund_policy"
        and "Refund policy allows" in message["content"]
        for message in response.messages
    )

    final_stub = json.loads(stub_path.read_text(encoding="utf-8"))
    assert final_stub["status"] == "completed"
    assert final_stub["active_agent_name"] == "Refund Specialist"
    assert final_stub["completed_call_ids"] == [
        "call-transfer",
        "call-policy",
    ]
