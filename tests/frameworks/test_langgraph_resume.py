"""Guards the LangGraph internals the LangChain adapter reads across approval resumes.

LangGraph re-runs a node from the start on every resume. When one ``ToolNode``
task holds several confirmation-gated calls, the adapter holds every call back
until each gated call has a decision, so nothing runs twice. To do that it
reads private task state (``__pregel_scratchpad`` and friends). Without that
state it warns and falls back to the old behaviour rather than failing, so a
LangGraph release that renames it would quietly reintroduce the double run.
These tests fail loudly instead. CI runs them on the LangGraph floor and,
weekly, on the latest release.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

pytest.importorskip("langgraph.checkpoint.memory")

from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool as lc_tool  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.config import get_config  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode  # noqa: E402
from langgraph.types import Command  # noqa: E402

from dotfetch import DotFetch  # noqa: E402
from dotfetch.adapters.embedders.simple import SimpleEmbedder  # noqa: E402
from dotfetch.langchain import LangChainAdapter  # noqa: E402

THREAD = {"configurable": {"thread_id": "resume-guard"}}


def _ai(*calls: tuple[str, str, dict[str, Any]]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id} for call_id, name, args in calls],
    )


def _graph(tools: list[Any], checkpointer: Any = None) -> Any:
    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


async def test_a_tool_node_task_exposes_the_state_the_adapter_reads():
    seen: list[dict[str, Any]] = []

    nodes: list[Any] = []

    @lc_tool
    def probe(x: int) -> str:
        """Record the run config and the running task's node."""
        config = get_config()
        seen.append(config)
        # The running task, through which the adapter finds the ToolNode and its tools.
        task = config["configurable"]["__pregel_call"].args[0]()
        nodes.extend(getattr(task.proc, "steps", None) or (task.proc,))
        return "ok"

    graph = _graph([probe])
    await graph.ainvoke({"messages": [_ai(("P", "probe", {"x": 1}))]}, THREAD)
    [config] = seen
    configurable = config["configurable"]
    scratchpad = configurable["__pregel_scratchpad"]
    assert isinstance(scratchpad.resume, list)
    assert callable(scratchpad.get_null_resume)
    assert scratchpad.get_null_resume(True) is None  # nothing pending: takes nothing
    assert callable(configurable["__pregel_send"])
    assert callable(configurable["__pregel_read"])
    assert configurable["__pregel_checkpointer"] is not None
    [node] = [step for step in nodes if isinstance(step, ToolNode)]
    assert set(node.tools_by_name) == {"probe"}
    messages = configurable["__pregel_read"]("messages")
    assert any(getattr(m, "tool_calls", None) for m in messages)
    assert "__pregel_push" not in (config["metadata"].get("langgraph_triggers") or ())


async def test_create_agent_runs_each_tool_call_as_a_pushed_task():
    pytest.importorskip("langchain.agents")
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    seen: list[Any] = []

    @lc_tool
    def probe(x: int) -> str:
        """Record the run config."""
        seen.append(get_config()["metadata"].get("langgraph_triggers"))
        return "ok"

    class Scripted(GenericFakeChatModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            return self

    model = Scripted(messages=iter([_ai(("P", "probe", {"x": 1})), AIMessage(content="done")]))
    agent = create_agent(model, [probe], checkpointer=InMemorySaver())
    await agent.ainvoke({"messages": [("user", "probe")]}, THREAD)
    [triggers] = seen
    assert "__pregel_push" in triggers


@pytest.mark.parametrize("sync", [False, True])
async def test_gated_calls_in_one_tool_node_step_run_once_over_several_resumes(sync, caplog):
    fetcher = DotFetch(embedder=SimpleEmbedder(dimension=256))
    sent: list[str] = []

    @fetcher.register(requires_confirmation=True)
    def send_email(to: str) -> str:
        """Send an email message to a recipient."""
        sent.append(to)
        return f"sent:{to}"

    await fetcher.sync()
    try:
        tools = await LangChainAdapter(fetcher).select("send an email message", limit=3)
        graph = _graph(tools)

        async def run(value: Any) -> dict[str, Any]:
            if sync:
                import asyncio

                return await asyncio.to_thread(graph.invoke, value, THREAD)
            return await graph.ainvoke(value, THREAD)

        message = _ai(("A", "send_email", {"to": "a@x"}), ("B", "send_email", {"to": "b@x"}))
        with caplog.at_level(logging.WARNING, logger="dotfetch"):
            result = await run({"messages": [message]})
            for _ in range(4):
                if "__interrupt__" not in result:
                    break
                [pending] = result["__interrupt__"]
                call_id = pending.value["tool_call_id"]
                result = await run(Command(resume={"approved": True, "tool_call_id": call_id}))
        assert "__interrupt__" not in result
        assert "does not expose the task state" not in caplog.text
        assert sorted(sent) == ["a@x", "b@x"]  # each once, not again on the second resume
        contents = {
            m.tool_call_id: m.content for m in result["messages"] if isinstance(m, ToolMessage)
        }
        assert contents == {"A": "sent:a@x", "B": "sent:b@x"}
    finally:
        await fetcher.close()


async def test_calls_sharing_an_id_are_not_run_on_one_approval():
    """An approval names its call by id, so with a repeated id it says too little."""
    fetcher = DotFetch(embedder=SimpleEmbedder())
    ran: list[str] = []

    @fetcher.register
    def delete_file(path: str) -> str:
        """Delete a file from the shared project workspace."""
        ran.append(path)
        return f"deleted {path}"

    graph = _graph(await LangChainAdapter(fetcher).select("delete a file", limit=1))
    calls = _ai(
        ("X", "delete_file", {"path": "scratch.txt"}), ("X", "delete_file", {"path": "prod.db"})
    )
    result = await graph.ainvoke({"messages": [calls]}, THREAD)
    if "__interrupt__" in result:
        result = await graph.ainvoke(
            Command(resume={"approved": True, "tool_call_id": "X"}), THREAD
        )
    assert ran == []
    assert "__interrupt__" not in result
    assert sum(isinstance(message, ToolMessage) for message in result["messages"]) == 2
