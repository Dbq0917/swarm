# Standard library imports
import copy
import contextlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, List, Callable, Union

# Package/library imports
from openai import OpenAI


# Local imports
from .util import function_to_json, debug_print, merge_chunk
from .types import (
    Agent,
    AgentFunction,
    ChatCompletionMessage,
    ChatCompletionMessageToolCall,
    Function,
    Response,
    Result,
)
from .checkpoint import (
    CheckpointAgentUnavailable,
    CheckpointStore,
    FileCheckpointStore,
    MemoryCheckpointStore,
    RunCheckpoint,
    ToolCallReceipt,
    ToolCallState,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_PAUSED,
)

__CTX_VARS_NAME__ = "context_variables"


class Swarm:
    def __init__(self, client=None):
        if not client:
            client = OpenAI()
        self.client = client

    def get_chat_completion(
        self,
        agent: Agent,
        history: List,
        context_variables: dict,
        model_override: str,
        stream: bool,
        debug: bool,
    ) -> ChatCompletionMessage:
        context_variables = defaultdict(str, context_variables)
        instructions = (
            agent.instructions(context_variables)
            if callable(agent.instructions)
            else agent.instructions
        )
        messages = [{"role": "system", "content": instructions}] + history
        debug_print(debug, "Getting chat completion for...:", messages)

        tools = [function_to_json(f) for f in agent.functions]
        # hide context_variables from model
        for tool in tools:
            params = tool["function"]["parameters"]
            params["properties"].pop(__CTX_VARS_NAME__, None)
            if __CTX_VARS_NAME__ in params["required"]:
                params["required"].remove(__CTX_VARS_NAME__)

        create_params = {
            "model": model_override or agent.model,
            "messages": messages,
            "tools": tools or None,
            "tool_choice": agent.tool_choice,
            "stream": stream,
        }

        if tools:
            create_params["parallel_tool_calls"] = agent.parallel_tool_calls

        return self.client.chat.completions.create(**create_params)

    def handle_function_result(self, result, debug) -> Result:
        match result:
            case Result() as result:
                return result

            case Agent() as agent:
                return Result(
                    value=json.dumps({"assistant": agent.name}),
                    agent=agent,
                )
            case _:
                try:
                    return Result(value=str(result))
                except Exception as e:
                    error_message = f"Failed to cast response to string: {result}. Make sure agent functions return a string or Result object. Error: {str(e)}"
                    debug_print(debug, error_message)
                    raise TypeError(error_message)

    def handle_tool_calls(
        self,
        tool_calls: List[ChatCompletionMessageToolCall],
        functions: List[AgentFunction],
        context_variables: dict,
        debug: bool,
    ) -> Response:
        partial_response = Response(
            messages=[], agent=None, context_variables={})
        active_functions = functions

        for tool_call in tool_calls:
            tool_message, result = self.execute_tool_call(
                tool_call, active_functions, context_variables, debug
            )
            partial_response.messages.append(tool_message)
            if result is not None:
                partial_response.context_variables.update(result.context_variables)
                if result.agent:
                    partial_response.agent = result.agent
                    active_functions = result.agent.functions

        return partial_response

    def execute_tool_call(
        self,
        tool_call: ChatCompletionMessageToolCall,
        functions: List[AgentFunction],
        context_variables: dict,
        debug: bool,
    ) -> tuple[dict, Result | None]:
        name = tool_call.function.name
        function_map = {f.__name__: f for f in functions}

        if name not in function_map:
            debug_print(debug, f"Tool {name} not found in function map.")
            return (
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "tool_name": name,
                    "content": f"Error: Tool {name} not found.",
                },
                None,
            )

        args = json.loads(tool_call.function.arguments or "{}")
        debug_print(debug, f"Processing tool call: {name} with arguments {args}")

        func = function_map[name]
        if __CTX_VARS_NAME__ in func.__code__.co_varnames:
            args[__CTX_VARS_NAME__] = context_variables

        raw_result = func(**args)
        result: Result = self.handle_function_result(raw_result, debug)
        context_variables.update(result.context_variables)

        return (
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "tool_name": name,
                "content": result.value,
            },
            result,
        )

    def resolve_checkpoint_store(
        self,
        checkpoint_store: CheckpointStore | str | Path | None,
        checkpoint_dir: str | Path | None,
        checkpoint: RunCheckpoint | str | Path | None,
        run_id: str | None,
    ) -> tuple[CheckpointStore | None, str | None]:
        store: CheckpointStore | None = None

        if isinstance(checkpoint_store, (str, Path)):
            store = FileCheckpointStore(checkpoint_store)
        elif isinstance(checkpoint_store, CheckpointStore):
            store = checkpoint_store
        elif checkpoint_dir is not None:
            store = FileCheckpointStore(checkpoint_dir)
        elif isinstance(checkpoint, (str, Path)):
            checkpoint_path = Path(checkpoint)
            store = FileCheckpointStore(checkpoint_path.parent)
            if not run_id:
                file_name = checkpoint_path.name
                suffix = ".checkpoint.json"
                run_id = (
                    file_name[: -len(suffix)]
                    if file_name.endswith(suffix)
                    else checkpoint_path.stem
                )
        elif isinstance(checkpoint, RunCheckpoint):
            store = MemoryCheckpointStore()
            store.save(checkpoint)
            run_id = run_id or checkpoint.run_id

        if store is not None and not run_id:
            run_id = "default"

        return store, run_id

    def resolve_agent(
        self,
        preferred_agent: Agent | None,
        agent_name: str,
        agents: List[Agent] | dict[str, Agent] | None,
    ) -> Agent:
        if preferred_agent is not None and preferred_agent.name == agent_name:
            return preferred_agent

        registry: List[Agent]
        if isinstance(agents, dict):
            registry = list(agents.values())
        elif agents is not None:
            registry = list(agents)
        else:
            registry = []

        for candidate in registry:
            if isinstance(candidate, Agent) and candidate.name == agent_name:
                return candidate

        raise CheckpointAgentUnavailable(
            f"Checkpoint resumes agent {agent_name!r}, but the supplied `agent` "
            "and `agents` registry do not contain a matching Agent. Pass the "
            "resumed specialist as `agent` or include it in `agents`."
        )

    @staticmethod
    def save_checkpoint(store: CheckpointStore, checkpoint: RunCheckpoint) -> None:
        checkpoint.advance()
        store.save(checkpoint)

    def process_checkpoint_queue(
        self,
        *,
        checkpoint: RunCheckpoint,
        store: CheckpointStore,
        active_agent: Agent,
        context_variables: dict,
        history: List,
        debug: bool,
    ) -> Agent:
        for state in checkpoint.tool_queue:
            if state.status == "completed" and state.receipt is not None:
                continue

            tool_call = ChatCompletionMessageToolCall(
                id=state.call_id,
                function=Function(
                    name=state.name,
                    arguments=json.dumps(state.arguments, ensure_ascii=False),
                ),
                type="function",
            )
            state.status = "in_progress"
            checkpoint.pending_call_id = state.call_id
            checkpoint.last_error = None
            checkpoint.messages = history
            self.save_checkpoint(store, checkpoint)

            try:
                tool_message, result = self.execute_tool_call(
                    tool_call,
                    active_agent.functions,
                    context_variables,
                    debug,
                )
            except Exception as exc:
                checkpoint.status = STATUS_FAILED
                checkpoint.last_error = f"{type(exc).__name__}: {exc}"
                checkpoint.messages = history
                self.save_checkpoint(store, checkpoint)
                raise

            history.append(tool_message)
            if result is not None and result.agent is not None:
                active_agent = result.agent

            receipt = ToolCallReceipt(
                sequence=state.sequence,
                call_id=state.call_id,
                name=state.name,
                arguments=state.arguments,
                content=tool_message.get("content", ""),
                message=tool_message,
                agent_name=active_agent.name,
                context_variables=dict(context_variables),
            )
            state.status = "completed"
            state.receipt = receipt
            checkpoint.completed_calls.append(receipt)
            if state.call_id not in checkpoint.completed_call_ids:
                checkpoint.completed_call_ids.append(state.call_id)
            checkpoint.pending_call_id = None
            checkpoint.active_agent_name = active_agent.name
            checkpoint.context_variables = context_variables
            checkpoint.messages = history
            self.save_checkpoint(store, checkpoint)

        checkpoint.tool_queue = []
        checkpoint.pending_call_id = None
        checkpoint.active_agent_name = active_agent.name
        checkpoint.context_variables = context_variables
        checkpoint.messages = history
        self.save_checkpoint(store, checkpoint)
        return active_agent

    def run_and_stream(
        self,
        agent: Agent,
        messages: List,
        context_variables: dict = {},
        model_override: str = None,
        debug: bool = False,
        max_turns: int = float("inf"),
        execute_tools: bool = True,
    ):
        active_agent = agent
        context_variables = copy.deepcopy(context_variables)
        history = copy.deepcopy(messages)
        init_len = len(messages)

        assistant_turns = 0
        while assistant_turns < max_turns:

            message = {
                "content": "",
                "sender": agent.name,
                "role": "assistant",
                "function_call": None,
                "tool_calls": defaultdict(
                    lambda: {
                        "function": {"arguments": "", "name": ""},
                        "id": "",
                        "type": "",
                    }
                ),
            }

            # get completion with current history, agent
            completion = self.get_chat_completion(
                agent=active_agent,
                history=history,
                context_variables=context_variables,
                model_override=model_override,
                stream=True,
                debug=debug,
            )

            yield {"delim": "start"}
            for chunk in completion:
                delta = json.loads(chunk.choices[0].delta.json())
                if delta["role"] == "assistant":
                    delta["sender"] = active_agent.name
                yield delta
                delta.pop("role", None)
                delta.pop("sender", None)
                merge_chunk(message, delta)
            yield {"delim": "end"}

            message["tool_calls"] = list(
                message.get("tool_calls", {}).values())
            if not message["tool_calls"]:
                message["tool_calls"] = None
            debug_print(debug, "Received completion:", message)
            history.append(message)
            assistant_turns += 1

            if not message["tool_calls"] or not execute_tools:
                debug_print(debug, "Ending turn.")
                break

            # convert tool_calls to objects
            tool_calls = []
            for tool_call in message["tool_calls"]:
                function = Function(
                    arguments=tool_call["function"]["arguments"],
                    name=tool_call["function"]["name"],
                )
                tool_call_object = ChatCompletionMessageToolCall(
                    id=tool_call["id"], function=function, type=tool_call["type"]
                )
                tool_calls.append(tool_call_object)

            # handle function calls, updating context_variables, and switching agents
            partial_response = self.handle_tool_calls(
                tool_calls, active_agent.functions, context_variables, debug
            )
            history.extend(partial_response.messages)
            context_variables.update(partial_response.context_variables)
            if partial_response.agent:
                active_agent = partial_response.agent

        yield {
            "response": Response(
                messages=history[init_len:],
                agent=active_agent,
                context_variables=context_variables,
            )
        }

    def run(
        self,
        agent: Agent,
        messages: List,
        context_variables: dict = {},
        model_override: str = None,
        stream: bool = False,
        debug: bool = False,
        max_turns: int = float("inf"),
        execute_tools: bool = True,
        checkpoint_store: CheckpointStore | str | Path | None = None,
        run_id: str | None = None,
        checkpoint: RunCheckpoint | str | Path | None = None,
        agents: List[Agent] | dict[str, Agent] | None = None,
        checkpoint_dir: str | Path | None = None,
    ) -> Response:
        if stream:
            return self.run_and_stream(
                agent=agent,
                messages=messages,
                context_variables=context_variables,
                model_override=model_override,
                debug=debug,
                max_turns=max_turns,
                execute_tools=execute_tools,
            )

        store, run_id = self.resolve_checkpoint_store(
            checkpoint_store=checkpoint_store,
            checkpoint_dir=checkpoint_dir,
            checkpoint=checkpoint,
            run_id=run_id,
        )
        if store is None or not run_id:
            return self._run_standard(
                agent=agent,
                messages=messages,
                context_variables=context_variables,
                model_override=model_override,
                debug=debug,
                max_turns=max_turns,
                execute_tools=execute_tools,
            )

        return self._run_checkpointed(
            agent=agent,
            messages=messages,
            context_variables=context_variables,
            model_override=model_override,
            debug=debug,
            max_turns=max_turns,
            execute_tools=execute_tools,
            store=store,
            run_id=run_id,
            agents=agents,
        )

    def _run_standard(
        self,
        agent: Agent,
        messages: List,
        context_variables: dict = {},
        model_override: str = None,
        stream: bool = False,
        debug: bool = False,
        max_turns: int = float("inf"),
        execute_tools: bool = True,
    ) -> Response:
        if stream:
            return self.run_and_stream(
                agent=agent,
                messages=messages,
                context_variables=context_variables,
                model_override=model_override,
                debug=debug,
                max_turns=max_turns,
                execute_tools=execute_tools,
            )
        active_agent = agent
        context_variables = copy.deepcopy(context_variables)
        history = copy.deepcopy(messages)
        init_len = len(messages)
        assistant_turns = 0

        while assistant_turns < max_turns and active_agent:

            # get completion with current history, agent
            completion = self.get_chat_completion(
                agent=active_agent,
                history=history,
                context_variables=context_variables,
                model_override=model_override,
                stream=stream,
                debug=debug,
            )
            message = completion.choices[0].message
            debug_print(debug, "Received completion:", message)
            message.sender = active_agent.name
            history.append(
                json.loads(message.model_dump_json())
            )  # to avoid OpenAI types (?)
            assistant_turns += 1

            if not message.tool_calls or not execute_tools:
                debug_print(debug, "Ending turn.")
                break

            # handle function calls, updating context_variables, and switching agents
            partial_response = self.handle_tool_calls(
                message.tool_calls, active_agent.functions, context_variables, debug
            )
            history.extend(partial_response.messages)
            context_variables.update(partial_response.context_variables)
            if partial_response.agent:
                active_agent = partial_response.agent

        return Response(
            messages=history[init_len:],
            agent=active_agent,
            context_variables=context_variables,
        )

    def _run_checkpointed(
        self,
        *,
        agent: Agent,
        messages: List,
        context_variables: dict,
        model_override: str | None,
        debug: bool,
        max_turns: int,
        execute_tools: bool,
        store: CheckpointStore,
        run_id: str,
        agents: List[Agent] | dict[str, Agent] | None,
    ) -> Response:
        with contextlib.ExitStack() as stack:
            stack.enter_context(store.run_lock(run_id))
            stub = store.load(run_id)

            if (
                stub is not None
                and stub.status == STATUS_COMPLETED
                and stub.result_messages is not None
            ):
                completed_agent = self.resolve_agent(
                    agent, stub.active_agent_name, agents
                )
                return Response(
                    messages=stub.result_messages,
                    agent=completed_agent,
                    context_variables=(
                        stub.result_context_variables or stub.context_variables
                    ),
                )

            if stub is None:
                context_variables = copy.deepcopy(context_variables)
                history = copy.deepcopy(messages)
                init_len = len(messages)
                active_agent = agent
                assistant_turns = 0
                stub = RunCheckpoint.from_run(
                    run_id=run_id,
                    messages=history,
                    agent=active_agent,
                    context_variables=context_variables,
                )
                self.save_checkpoint(store, stub)
            else:
                context_variables = copy.deepcopy(stub.context_variables)
                history = copy.deepcopy(stub.messages)
                init_len = stub.initial_message_count
                active_agent = self.resolve_agent(
                    agent, stub.active_agent_name, agents
                )
                assistant_turns = stub.assistant_turns

            last_message = None
            while active_agent is not None and (
                assistant_turns < max_turns
                or any(state.status != "completed" for state in stub.tool_queue)
            ):
                if stub.tool_queue:
                    active_agent = self.process_checkpoint_queue(
                        checkpoint=stub,
                        store=store,
                        active_agent=active_agent,
                        context_variables=context_variables,
                        history=history,
                        debug=debug,
                    )
                    continue

                completion = self.get_chat_completion(
                    agent=active_agent,
                    history=history,
                    context_variables=context_variables,
                    model_override=model_override,
                    stream=False,
                    debug=debug,
                )
                message = completion.choices[0].message
                debug_print(debug, "Received completion:", message)
                message.sender = active_agent.name
                history.append(json.loads(message.model_dump_json()))
                last_message = message
                assistant_turns += 1

                stub.assistant_turns = assistant_turns
                stub.messages = history
                stub.active_agent_name = active_agent.name
                stub.context_variables = context_variables
                self.save_checkpoint(store, stub)

                if not message.tool_calls or not execute_tools:
                    debug_print(debug, "Ending turn.")
                    break

                tool_calls = []
                for tool_call in message.tool_calls:
                    tool_calls.append(
                        ChatCompletionMessageToolCall(
                            id=tool_call.id,
                            function=Function(
                                arguments=tool_call.function.arguments,
                                name=tool_call.function.name,
                            ),
                            type=tool_call.type,
                        )
                    )

                stub.tool_queue = []
                for index, tool_call in enumerate(tool_calls):
                    arguments = json.loads(tool_call.function.arguments or "{}")
                    stub.tool_queue.append(
                        ToolCallState(
                            sequence=len(stub.completed_calls) + index + 1,
                            call_id=tool_call.id or f"{assistant_turns}:{index}",
                            name=tool_call.function.name,
                            arguments=arguments,
                        )
                    )
                stub.pending_call_id = None
                stub.messages = history
                self.save_checkpoint(store, stub)

                active_agent = self.process_checkpoint_queue(
                    checkpoint=stub,
                    store=store,
                    active_agent=active_agent,
                    context_variables=context_variables,
                    history=history,
                    debug=debug,
                )

            response = Response(
                messages=history[init_len:],
                agent=active_agent,
                context_variables=context_variables,
            )
            waiting_for_external_tools = (
                not execute_tools
                and last_message is not None
                and bool(getattr(last_message, "tool_calls", None))
            )
            stub.messages = history
            stub.assistant_turns = assistant_turns
            stub.active_agent_name = (
                active_agent.name if active_agent is not None else stub.active_agent_name
            )
            stub.context_variables = context_variables
            stub.status = STATUS_PAUSED if waiting_for_external_tools else STATUS_COMPLETED
            stub.result_messages = response.messages
            stub.result_context_variables = context_variables
            self.save_checkpoint(store, stub)
            return response
