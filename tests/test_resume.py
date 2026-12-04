import json

import pytest
from openai.types.chat.chat_completion import ChatCompletion, Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
    Function,
)

from swarm import Agent, Swarm
from swarm.checkpoint import FileCheckpointStore
from tests.mock_client import MockOpenAIClient


class ExternalInterfaceStuck(RuntimeError):
    pass


def assistant_response(calls, content=""):
    tool_calls = [
        ChatCompletionMessageToolCall(
            id=call.get("id", f"call-{index}"),
            type="function",
            function=Function(
                name=call["name"],
                arguments=json.dumps(call.get("args", {}), ensure_ascii=False),
            ),
        )
        for index, call in enumerate(calls)
    ]
    return ChatCompletion(
        id="mock-cc-id",
        created=1234567890,
        model="gpt-4o",
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(
                    role="assistant",
                    content=content,
                    tool_calls=tool_calls or None,
                ),
            )
        ],
    )


def make_ticket_agent(query_calls, quota_calls, fail_first_quota=False):
    def query_order(order_id: str):
        query_calls.append(order_id)
        return json.dumps(
            {"order_id": order_id, "status": "paid", "amount": 120},
            ensure_ascii=False,
        )

    def deduct_quota(order_id: str, amount: int):
        quota_calls.append({"order_id": order_id, "amount": amount})
        if fail_first_quota and len(quota_calls) == 1:
            raise ExternalInterfaceStuck("quota interface did not return")
        return json.dumps(
            {"order_id": order_id, "deducted": amount, "quota_left": 8},
            ensure_ascii=False,
        )

    return Agent(
        name="TicketSpecialist",
        functions=[query_order, deduct_quota],
    )


class TestResumeGroup:
    def test_resume_continues_failed_step_and_skips_completed_calls(self, tmp_path):
        query_calls = []
        quota_calls = []
        agent = make_ticket_agent(
            query_calls, quota_calls, fail_first_quota=True
        )
        messages = [
            {"role": "user", "content": "查询订单 ORD-1，并扣除 10 点额度"}
        ]
        stub_dir = tmp_path / "stubs"
        stub_path = stub_dir / "ticket-resume.checkpoint.json"

        first_client = MockOpenAIClient()
        first_client.set_response(
            assistant_response(
                [
                    {
                        "id": "call-query-1",
                        "name": "query_order",
                        "args": {"order_id": "ORD-1"},
                    },
                    {
                        "id": "call-quota-2",
                        "name": "deduct_quota",
                        "args": {"order_id": "ORD-1", "amount": 10},
                    },
                ]
            )
        )
        first_store = FileCheckpointStore(stub_dir)
        first_swarm = Swarm(client=first_client)

        with pytest.raises(ExternalInterfaceStuck):
            first_swarm.run(
                agent=agent,
                messages=messages,
                checkpoint_store=first_store,
                run_id="ticket-resume",
            )

        stub = json.loads(stub_path.read_text(encoding="utf-8"))
        assert stub["generation"] > 1
        assert stub["status"] == "failed"
        assert stub["completed_call_ids"] == ["call-query-1"]
        assert stub["pending_call_id"] == "call-quota-2"
        assert stub["completed_calls"][0]["message"]["tool_call_id"] == (
            "call-query-1"
        )
        assert '"ORD-1"' in stub["completed_calls"][0]["content"]

        restarted_client = MockOpenAIClient()
        restarted_client.set_response(
            assistant_response([], content="已按存根续跑并完成工单")
        )
        restarted_store = FileCheckpointStore(stub_dir)
        restarted_swarm = Swarm(client=restarted_client)

        response = restarted_swarm.run(
            agent=agent,
            messages=messages,
            checkpoint_store=restarted_store,
            run_id="ticket-resume",
        )

        assert query_calls == ["ORD-1"]
        assert quota_calls == [
            {"order_id": "ORD-1", "amount": 10},
            {"order_id": "ORD-1", "amount": 10},
        ]
        restarted_client.chat.completions.create.assert_called_once()
        assert response.messages[-1]["role"] == "assistant"
        assert response.messages[-1]["content"] == "已按存根续跑并完成工单"

        tool_messages = [
            message for message in response.messages if message["role"] == "tool"
        ]
        assert [message["tool_call_id"] for message in tool_messages] == [
            "call-query-1",
            "call-quota-2",
        ]
        assert '"status": "paid"' in tool_messages[0]["content"]
        assert '"deducted": 10' in tool_messages[1]["content"]

        final_stub = json.loads(stub_path.read_text(encoding="utf-8"))
        assert final_stub["status"] == "completed"
        assert final_stub["completed_call_ids"] == [
            "call-query-1",
            "call-quota-2",
        ]
        assert final_stub["result_messages"] == response.messages

    def test_duplicate_trigger_after_completion_uses_first_run(self, tmp_path):
        query_calls = []
        quota_calls = []
        agent = make_ticket_agent(query_calls, quota_calls)
        messages = [{"role": "user", "content": "查询订单 ORD-2，并扣除 5 点额度"}]
        stub_dir = tmp_path / "stubs"

        first_client = MockOpenAIClient()
        first_client.set_sequential_responses(
            [
                assistant_response(
                    [
                        {
                            "id": "call-query-3",
                            "name": "query_order",
                            "args": {"order_id": "ORD-2"},
                        },
                        {
                            "id": "call-quota-4",
                            "name": "deduct_quota",
                            "args": {"order_id": "ORD-2", "amount": 5},
                        },
                    ]
                ),
                assistant_response([], content="第一次触发已经完成"),
            ]
        )
        first_store = FileCheckpointStore(stub_dir)
        first_swarm = Swarm(client=first_client)

        response = first_swarm.run(
            agent=agent,
            messages=messages,
            checkpoint_store=first_store,
            run_id="ticket-duplicate",
        )

        assert response.messages[-1]["content"] == "第一次触发已经完成"
        assert query_calls == ["ORD-2"]
        assert len(quota_calls) == 1
        assert first_client.chat.completions.create.call_count == 2

        duplicate_client = MockOpenAIClient()
        duplicate_client.set_response(
            assistant_response([], content="重复触发不应产生新回复")
        )
        duplicate_store = FileCheckpointStore(stub_dir)
        duplicate_swarm = Swarm(client=duplicate_client)

        duplicate_response = duplicate_swarm.run(
            agent=agent,
            messages=messages,
            checkpoint_store=duplicate_store,
            run_id="ticket-duplicate",
        )

        assert duplicate_response.messages[-1]["content"] == "第一次触发已经完成"
        duplicate_client.chat.completions.create.assert_not_called()
        assert query_calls == ["ORD-2"]
        assert len(quota_calls) == 1
