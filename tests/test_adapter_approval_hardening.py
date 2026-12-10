"""Regression tests for the framework adapters' human-approval handling.

Three hardening fixes, each exercised against the real framework package:

- CrewAI: an approval is bound to the tool *and* the arguments the approver
  saw, is used at most once, and is dropped by the ``after_tool_call`` hook.
- LangGraph: an approval is specific to one tool call; a bare ``True`` is
  refused when it could have been meant for another gated call.
- Agent Framework: a tool gated only by a ``SecurityPolicy`` pattern is wrapped
  with ``approval_mode="always_require"`` so AF can approve it.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import pytest

from dotfetch import DotFetch
from dotfetch.adapters.embedders.simple import SimpleEmbedder
from dotfetch.core.security import SecurityPolicy

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")


async def _build(**kwargs: Any) -> DotFetch:
    g = DotFetch(embedder=SimpleEmbedder(dimension=256), **kwargs)
    g.sent = []  # type: ignore[attr-defined]

    @g.register(requires_confirmation=True)
    def send_email(to: str, subject: str = "hello") -> str:
        """Send an email message to a recipient."""
        g.sent.append(to)  # type: ignore[attr-defined]
        return f"sent:{to}"

    @g.register
    def get_weather(city: str) -> str:
        """Get the current weather forecast for a city."""
        return f"sunny in {city}"

    @g.register
    def delete_record(record_id: str) -> str:
        """Delete a stored record by its identifier."""
        g.sent.append(f"deleted:{record_id}")  # type: ignore[attr-defined]
        return f"deleted:{record_id}"

    await g.sync()
    return g


@pytest.fixture
async def fetcher():
    g = await _build()
    yield g
    await g.close()


# --------------------------------------------------------------------------- #
# CrewAI: the approval is bound to (tool, arguments) and never outlives its call
# --------------------------------------------------------------------------- #


async def _crewai_email_tool(fetcher: DotFetch, approve: Any) -> Any:
    from dotfetch.crewai import CrewAIAdapter

    tools = await CrewAIAdapter(fetcher, approve=approve).select("send an email message", limit=6)
    return next(t for t in tools if t.name == "send_email")


def _crewai_hook_context(tool: Any, arguments: dict[str, Any]) -> Any:
    from crewai.hooks import ToolCallHookContext

    return ToolCallHookContext(
        tool_name=tool.name, tool_input=arguments, tool=tool.to_structured_tool()
    )


def _not_run(result: Any) -> bool:
    return "approval" in str(getattr(result, "message", result))


async def test_crewai_approval_is_bound_to_the_arguments(fetcher):
    """An approval left behind (CrewAI skipped the tool body) must not run other arguments."""
    pytest.importorskip("crewai.hooks")
    from dotfetch.integrations.frameworks import crewai as adapter

    seen: list[dict[str, Any]] = []
    tool = await _crewai_email_tool(fetcher, lambda request: seen.append(request.arguments) or True)

    def scenario() -> Any:
        # The hook approves {"to": "bob@x"}; CrewAI then skips the body (e.g. a
        # cache hit) and, in this scenario, never reaches the after-hook either.
        assert (
            adapter._fetcher_before_tool_call(_crewai_hook_context(tool, {"to": "bob@x"})) is None
        )
        # A later call arrives without the hook, with different arguments.
        return tool.run(to="mallory@x")

    result = await asyncio.to_thread(scenario)
    assert seen == [{"to": "bob@x"}]
    assert fetcher.sent == []
    assert _not_run(result)


async def test_crewai_approval_is_used_at_most_once(fetcher):
    pytest.importorskip("crewai.hooks")
    from dotfetch.integrations.frameworks import crewai as adapter

    tool = await _crewai_email_tool(fetcher, lambda request: True)

    def scenario() -> tuple[Any, Any, Any]:
        adapter._fetcher_before_tool_call(_crewai_hook_context(tool, {"to": "bob@x"}))
        first = tool.run(to="bob@x")  # the approved call: same tool, same arguments
        second = tool.run(to="bob@x")  # the same arguments again, with no new approval
        # A mismatched call consumes the approval too: it is not kept for later.
        adapter._fetcher_before_tool_call(_crewai_hook_context(tool, {"to": "bob@x"}))
        tool.run(to="mallory@x")
        third = tool.run(to="bob@x")
        return first, second, third

    first, second, third = await asyncio.to_thread(scenario)
    assert first == "sent:bob@x"
    assert _not_run(second) and _not_run(third)
    assert fetcher.sent == ["bob@x"]


async def test_crewai_after_hook_drops_an_unused_approval(fetcher):
    """CrewAI runs after_tool_call even when it skipped the body; the approval goes with it."""
    pytest.importorskip("crewai.hooks")
    from crewai.hooks import get_after_tool_call_hooks, get_before_tool_call_hooks

    from dotfetch.integrations.frameworks import crewai as adapter

    tool = await _crewai_email_tool(fetcher, lambda request: True)
    assert adapter._fetcher_before_tool_call in get_before_tool_call_hooks()
    assert adapter._fetcher_after_tool_call in get_after_tool_call_hooks()

    def scenario() -> Any:
        context = _crewai_hook_context(tool, {"to": "bob@x"})
        adapter._fetcher_before_tool_call(context)
        adapter._fetcher_after_tool_call(context)  # body skipped: cache hit
        return tool.run(to="bob@x")  # identical arguments, but that call is over

    result = await asyncio.to_thread(scenario)
    assert fetcher.sent == []
    assert _not_run(result)


async def test_crewai_approval_survives_schema_defaults_and_argument_order(fetcher):
    """The hook sees the model's raw input; the body sees it validated, defaults filled in."""
    pytest.importorskip("crewai.hooks")
    from dotfetch.integrations.frameworks import crewai as adapter

    tool = await _crewai_email_tool(fetcher, lambda request: True)

    def scenario() -> Any:
        adapter._fetcher_before_tool_call(
            _crewai_hook_context(tool, {"subject": "hello", "to": "bob@x"})
        )
        return tool.run(to="bob@x")  # subject omitted: the schema default is "hello"

    assert await asyncio.to_thread(scenario) == "sent:bob@x"
    assert fetcher.sent == ["bob@x"]


async def test_crewai_real_kickoff_still_approves_exactly_once(fetcher):
    """End to end through a real Crew: hook -> body -> after-hook."""
    pytest.importorskip("crewai.hooks")
    from crewai import Agent, Crew, Task
    from crewai.llms.base_llm import BaseLLM

    from dotfetch.crewai import CrewAIAdapter
    from dotfetch.integrations.frameworks import crewai as adapter

    class ScriptedLLM(BaseLLM):
        script: list[str] = []

        def call(self, messages: Any, *args: Any, **kwargs: Any) -> str:
            return self.script.pop(0) if self.script else "Thought: done\nFinal Answer: done"

        def supports_function_calling(self) -> bool:
            return False

        def supports_stop_words(self) -> bool:
            return True

        def get_context_window_size(self) -> int:
            return 8000

    steps = [
        f"Thought: use send_email\nAction: send_email\nAction Input: {json.dumps(args)}"
        for args in ({"to": "bob@x"}, {"to": "bob@x"}, {"to": "eve@x"})
    ]
    decisions = iter([True, True, False])
    tools = await CrewAIAdapter(fetcher, approve=lambda request: next(decisions)).select(
        "send an email message", limit=6
    )
    agent = Agent(
        role="clerk",
        goal="help",
        backstory="b",
        llm=ScriptedLLM(model="scripted", script=steps),
        tools=tools,
        max_iter=6,
    )
    task = Task(description="email people", expected_output="done", agent=agent)
    await Crew(agents=[agent], tasks=[task]).kickoff_async()
    # The first call runs. The repeat is answered by CrewAI (cache / repeated-
    # usage guard) or runs again with its own approval; the refused one never runs.
    assert fetcher.sent and set(fetcher.sent) == {"bob@x"}
    assert adapter._APPROVED.get() is None


# --------------------------------------------------------------------------- #
# LangGraph: the approval is specific to one tool call
# --------------------------------------------------------------------------- #

THREAD = {"configurable": {"thread_id": "t1"}}


def _ai(*calls: tuple[str, str, dict[str, Any]]) -> Any:
    from langchain_core.messages import AIMessage

    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id} for call_id, name, args in calls],
    )


async def _tool_node_graph(fetcher: DotFetch) -> Any:
    """A graph whose single ``ToolNode`` task runs every tool call of the last AI message."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    from dotfetch.langchain import LangChainAdapter

    tools = await LangChainAdapter(fetcher).select("send an email message", limit=6)
    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    return builder.compile(checkpointer=InMemorySaver())


async def _agent(fetcher: DotFetch, message: Any) -> Any:
    """A real ``create_agent`` graph whose scripted model issues ``message`` then stops."""
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.memory import InMemorySaver

    from dotfetch.langchain import LangChainAdapter

    class ScriptedModel(GenericFakeChatModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            return self

    tools = await LangChainAdapter(fetcher).select("send an email message", limit=6)
    model = ScriptedModel(messages=iter([message, AIMessage(content="done")]))
    return create_agent(model, tools, checkpointer=InMemorySaver())


def _tool_messages(result: dict[str, Any]) -> dict[str, Any]:
    from langchain_core.messages import ToolMessage

    return {m.tool_call_id: m for m in result["messages"] if isinstance(m, ToolMessage)}


async def _run(graph: Any, value: Any, sync: bool) -> dict[str, Any]:
    if sync:  # ToolNode's sync path runs the calls on a thread pool
        return await asyncio.to_thread(graph.invoke, value, THREAD)
    return await graph.ainvoke(value, THREAD)


async def _resume_until_done(graph: Any, value: Any, sync: bool) -> dict[str, Any]:
    result = await _run(graph, value, sync)
    for _ in range(4):
        if "__interrupt__" not in result:
            return result
        result = await _run(graph, value, sync)
    raise AssertionError("the run never finished")


@pytest.mark.parametrize("sync", [False, True])
async def test_langgraph_bare_approval_is_refused_when_several_gated_calls_share_a_run(
    fetcher, sync
):
    pytest.importorskip("langgraph.prebuilt")
    from langgraph.types import Command

    graph = await _tool_node_graph(fetcher)
    message = _ai(("A", "send_email", {"to": "a@x"}), ("B", "send_email", {"to": "b@x"}))
    first = await _run(graph, {"messages": [message]}, sync)
    assert first["__interrupt__"][0].value["tool_call_id"] in {"A", "B"}

    # A bare True could reach either call's interrupt(), so neither may run on it.
    result = await _resume_until_done(graph, Command(resume=True), sync)
    assert fetcher.sent == []
    messages = _tool_messages(result)
    assert set(messages) == {"A", "B"}
    assert all(m.status == "error" and "approval" in m.content for m in messages.values())


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("approved_id", ["A", "B"])
async def test_langgraph_approval_naming_a_call_only_runs_that_call(fetcher, sync, approved_id):
    pytest.importorskip("langgraph.prebuilt")
    from langgraph.types import Command

    graph = await _tool_node_graph(fetcher)
    message = _ai(("A", "send_email", {"to": "a@x"}), ("B", "send_email", {"to": "b@x"}))
    await _run(graph, {"messages": [message]}, sync)

    other_id = "B" if approved_id == "A" else "A"
    decision = {"approved": True, "tool_call_id": approved_id}
    # Whichever call LangGraph hands the decision to, it is the named call's:
    # the other call is still undecided, so the run pauses for it and nothing
    # runs until it has a decision (a call run now would run again next resume).
    paused = await _run(graph, Command(resume=decision), sync)
    assert [i.value["tool_call_id"] for i in paused["__interrupt__"]] == [other_id]
    assert fetcher.sent == []

    rejection = {"approved": False, "tool_call_id": other_id}
    result = await _run(graph, Command(resume=rejection), sync)
    assert fetcher.sent == [f"{approved_id.lower()}@x"]
    messages = _tool_messages(result)
    assert messages[approved_id].content == f"sent:{approved_id.lower()}@x"
    assert messages[other_id].status == "error" and "rejected" in messages[other_id].content


async def test_langgraph_bare_approval_still_works_for_a_single_gated_call(fetcher):
    """The documented ``Command(resume=True)``, with an ungated call alongside."""
    pytest.importorskip("langchain.agents")
    from langgraph.types import Command

    for build in (_agent, None):
        fetcher.sent.clear()
        message = _ai(("A", "send_email", {"to": "a@x"}), ("W", "get_weather", {"city": "Oslo"}))
        if build is None:
            graph = await _tool_node_graph(fetcher)
            first = await graph.ainvoke({"messages": [message]}, THREAD)
        else:
            graph = await build(fetcher, message)
            first = await graph.ainvoke({"messages": [("user", "email a")]}, THREAD)
        [pending] = first["__interrupt__"]
        assert pending.value["tool_call_id"] == "A" and fetcher.sent == []

        result = await graph.ainvoke(Command(resume=True), THREAD)
        assert fetcher.sent == ["a@x"]
        messages = _tool_messages(result)
        assert messages["A"].content == "sent:a@x"
        assert messages["W"].content == "sunny in Oslo"


@pytest.mark.parametrize(
    ("decision", "runs"),
    [
        ({"approved": True, "tool_call_id": "A"}, True),
        ({"approved": True, "tool_call_id": ["A", "Z"]}, True),
        ({"approved": True, "tool_call_id": "Z"}, False),
        ({"approved": True, "tool_call_id": None}, False),
        ({"approved": False, "tool_call_id": "A"}, False),
    ],
)
async def test_langgraph_decision_naming_a_call_in_the_simple_case(fetcher, decision, runs):
    pytest.importorskip("langchain.agents")
    from langgraph.types import Command

    agent = await _agent(fetcher, _ai(("A", "send_email", {"to": "a@x"})))
    await agent.ainvoke({"messages": [("user", "email a")]}, THREAD)
    result = await agent.ainvoke(Command(resume=decision), THREAD)
    assert fetcher.sent == (["a@x"] if runs else [])
    assert (_tool_messages(result)["A"].status == "error") is not runs


async def test_langgraph_agent_with_two_gated_calls_resumes_by_interrupt_id(fetcher):
    """``create_agent`` runs each call as its own task; LangGraph's resume map is per call."""
    pytest.importorskip("langchain.agents")
    from langgraph.types import Command

    message = _ai(("A", "send_email", {"to": "a@x"}), ("B", "send_email", {"to": "b@x"}))
    agent = await _agent(fetcher, message)
    first = await agent.ainvoke({"messages": [("user", "email both")]}, THREAD)
    pending = {i.value["tool_call_id"]: i.id for i in first["__interrupt__"]}
    assert set(pending) == {"A", "B"} and fetcher.sent == []

    # Approve only B, addressed to B's interrupt: A stays paused and does not run.
    second = await agent.ainvoke(Command(resume={pending["B"]: True}), THREAD)
    assert fetcher.sent == ["b@x"]
    assert [i.value["tool_call_id"] for i in second["__interrupt__"]] == ["A"]

    third = await agent.ainvoke(
        Command(resume={pending["A"]: {"approved": True, "tool_call_id": "A"}}), THREAD
    )
    assert sorted(fetcher.sent) == ["a@x", "b@x"]
    assert {k: m.content for k, m in _tool_messages(third).items()} == {
        "A": "sent:a@x",
        "B": "sent:b@x",
    }


def _count_executions(fetcher: DotFetch) -> list[str]:
    """Record every tool the fetcher executes, gated or not."""
    executed: list[str] = []
    original = fetcher.execute

    async def spy(call: Any, *args: Any, **kwargs: Any) -> Any:
        executed.append(call.tool_name)
        return await original(call, *args, **kwargs)

    fetcher.execute = spy  # type: ignore[method-assign]
    return executed


async def _approve_one_at_a_time(graph: Any, first: dict[str, Any], decide: Any, sync: bool):
    """Resume once per pending interrupt, answering it with ``decide(tool_call_id)``."""
    from langgraph.types import Command

    result = first
    for _ in range(6):
        if "__interrupt__" not in result:
            return result
        [pending] = result["__interrupt__"]
        call_id = pending.value["tool_call_id"]
        result = await _run(graph, Command(resume=decide(call_id)), sync)
    raise AssertionError("the run never finished")


@pytest.mark.parametrize("sync", [False, True])
async def test_langgraph_calls_approved_over_several_resumes_run_once(fetcher, sync):
    """LangGraph re-runs the whole ToolNode on each resume; an approved call must not repeat."""
    pytest.importorskip("langgraph.prebuilt")
    graph = await _tool_node_graph(fetcher)
    message = _ai(
        ("A", "send_email", {"to": "a@x"}),
        ("B", "send_email", {"to": "b@x"}),
        ("C", "send_email", {"to": "c@x"}),
    )
    first = await _run(graph, {"messages": [message]}, sync)
    result = await _approve_one_at_a_time(
        graph, first, lambda call_id: {"approved": True, "tool_call_id": call_id}, sync
    )
    assert sorted(fetcher.sent) == ["a@x", "b@x", "c@x"]
    assert {k: m.content for k, m in _tool_messages(result).items()} == {
        "A": "sent:a@x",
        "B": "sent:b@x",
        "C": "sent:c@x",
    }


@pytest.mark.parametrize("sync", [False, True])
async def test_langgraph_decisions_are_matched_by_call_id_not_order(fetcher, sync):
    """Decide the calls in a different order from the one the interrupts came in."""
    pytest.importorskip("langgraph.prebuilt")
    from langgraph.types import Command

    graph = await _tool_node_graph(fetcher)
    message = _ai(
        ("A", "send_email", {"to": "a@x"}),
        ("B", "send_email", {"to": "b@x"}),
        ("C", "send_email", {"to": "c@x"}),
    )
    result = await _run(graph, {"messages": [message]}, sync)
    for call_id, approve in (("C", True), ("A", False), ("B", True)):
        assert "__interrupt__" in result and fetcher.sent == []
        decision = {"approved": approve, "tool_call_id": call_id}
        result = await _run(graph, Command(resume=decision), sync)
        pending = {i.value["tool_call_id"] for i in result.get("__interrupt__", ())}
        assert call_id not in pending  # a decided call is never asked about again
    assert "__interrupt__" not in result
    assert sorted(fetcher.sent) == ["b@x", "c@x"]
    messages = _tool_messages(result)
    assert messages["A"].status == "error" and "rejected" in messages["A"].content
    assert (messages["B"].content, messages["C"].content) == ("sent:b@x", "sent:c@x")


@pytest.mark.parametrize("sync", [False, True])
async def test_langgraph_approve_one_reject_the_other_over_two_resumes(fetcher, sync):
    pytest.importorskip("langgraph.prebuilt")
    graph = await _tool_node_graph(fetcher)
    message = _ai(("A", "send_email", {"to": "a@x"}), ("B", "send_email", {"to": "b@x"}))
    first = await _run(graph, {"messages": [message]}, sync)
    result = await _approve_one_at_a_time(
        graph, first, lambda call_id: {"approved": call_id == "A", "tool_call_id": call_id}, sync
    )
    assert fetcher.sent == ["a@x"]
    messages = _tool_messages(result)
    assert messages["A"].content == "sent:a@x"
    assert messages["B"].status == "error" and "rejected" in messages["B"].content


@pytest.mark.parametrize("sync", [False, True])
async def test_langgraph_ungated_call_beside_a_gated_one_runs_once(fetcher, sync):
    """A call needing no approval also waits for the attempt LangGraph keeps."""
    pytest.importorskip("langgraph.prebuilt")
    from langgraph.types import Command

    executed = _count_executions(fetcher)
    graph = await _tool_node_graph(fetcher)
    message = _ai(("A", "send_email", {"to": "a@x"}), ("W", "get_weather", {"city": "Oslo"}))
    first = await _run(graph, {"messages": [message]}, sync)
    assert "__interrupt__" in first

    result = await _run(graph, Command(resume=True), sync)
    assert sorted(executed) == ["get_weather", "send_email"]
    assert {k: m.content for k, m in _tool_messages(result).items()} == {
        "A": "sent:a@x",
        "W": "sunny in Oslo",
    }


async def test_langgraph_ungated_call_runs_when_the_graph_cannot_pause(fetcher):
    """Without a checkpointer nothing interrupts, so nothing waits."""
    pytest.importorskip("langgraph.prebuilt")
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    from dotfetch.langchain import LangChainAdapter

    tools = await LangChainAdapter(fetcher).select("send an email message", limit=6)
    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile()

    message = _ai(("A", "send_email", {"to": "a@x"}), ("W", "get_weather", {"city": "Oslo"}))
    result = await graph.ainvoke({"messages": [message]})
    messages = _tool_messages(result)
    assert messages["W"].content == "sunny in Oslo"
    assert messages["A"].status == "error" and "approval" in messages["A"].content
    assert fetcher.sent == []


@pytest.mark.parametrize("sync", [False, True])
async def test_langgraph_reject_first_then_approve(fetcher, sync):
    """The call asked about first is rejected and the second approved, over two resumes."""
    pytest.importorskip("langgraph.prebuilt")
    graph = await _tool_node_graph(fetcher)
    message = _ai(("A", "send_email", {"to": "a@x"}), ("B", "send_email", {"to": "b@x"}))
    first = await _run(graph, {"messages": [message]}, sync)
    [asked] = first["__interrupt__"]
    rejected = asked.value["tool_call_id"]
    approved = "B" if rejected == "A" else "A"

    result = await _approve_one_at_a_time(
        graph,
        first,
        lambda call_id: {"approved": call_id != rejected, "tool_call_id": call_id},
        sync,
    )
    assert fetcher.sent == [f"{approved.lower()}@x"]
    messages = _tool_messages(result)
    assert messages[approved].content == f"sent:{approved.lower()}@x"
    assert messages[rejected].status == "error" and "rejected" in messages[rejected].content


@pytest.mark.parametrize("sync", [False, True])
async def test_langgraph_decision_naming_an_unknown_call_runs_nothing_twice(fetcher, sync):
    """A decision naming no call of the step is spent on one call and nothing repeats."""
    pytest.importorskip("langgraph.prebuilt")
    from langgraph.types import Command

    executed = _count_executions(fetcher)
    graph = await _tool_node_graph(fetcher)
    message = _ai(
        ("A", "send_email", {"to": "a@x"}),
        ("B", "send_email", {"to": "b@x"}),
        ("W", "get_weather", {"city": "Oslo"}),
    )
    first = await _run(graph, {"messages": [message]}, sync)
    stale = await _run(graph, Command(resume={"approved": True, "tool_call_id": "Z"}), sync)
    # Refused gated calls still reach the fetcher, which refuses them: count what ran.
    assert fetcher.sent == [] and "get_weather" not in executed
    result = await _approve_one_at_a_time(
        graph, stale, lambda call_id: {"approved": True, "tool_call_id": call_id}, sync
    )
    assert first["__interrupt__"]
    assert len(fetcher.sent) == len(set(fetcher.sent))  # nothing ran twice
    assert executed.count("get_weather") == 1
    messages = _tool_messages(result)
    assert set(messages) == {"A", "B", "W"}
    assert messages["W"].content == "sunny in Oslo"
    # The stale decision was taken by one gated call, which was not run on it.
    assert len(fetcher.sent) == 1
    [ran] = [k for k in ("A", "B") if messages[k].content.startswith("sent:")]
    [refused] = [k for k in ("A", "B") if k != ran]
    assert messages[refused].status == "error" and "approval" in messages[refused].content


@pytest.mark.parametrize("sync", [False, True])
async def test_langgraph_bare_approval_with_several_gated_calls_runs_the_ungated_one_once(
    fetcher, sync
):
    pytest.importorskip("langgraph.prebuilt")
    from langgraph.types import Command

    executed = _count_executions(fetcher)
    graph = await _tool_node_graph(fetcher)
    message = _ai(
        ("A", "send_email", {"to": "a@x"}),
        ("B", "send_email", {"to": "b@x"}),
        ("W", "get_weather", {"city": "Oslo"}),
    )
    await _run(graph, {"messages": [message]}, sync)
    result = await _resume_until_done(graph, Command(resume=True), sync)
    assert executed.count("get_weather") == 1 and fetcher.sent == []
    messages = _tool_messages(result)
    assert messages["W"].content == "sunny in Oslo"
    assert all(messages[k].status == "error" for k in ("A", "B"))


async def test_langgraph_missing_internals_fall_back_with_a_warning(fetcher, monkeypatch, caplog):
    """Without the task state it reads, the adapter warns and still decides every call."""
    pytest.importorskip("langgraph.prebuilt")
    from dotfetch.integrations.frameworks import langchain as adapter

    original = adapter._task_decisions

    def without_scratchpad(config: Any) -> Any:
        configurable = dict(config.get("configurable") or {})
        configurable.pop("__pregel_scratchpad", None)
        return original({**config, "configurable": configurable})

    monkeypatch.setattr(adapter, "_task_decisions", without_scratchpad)
    monkeypatch.setattr(adapter, "_warned_internals_missing", False)
    graph = await _tool_node_graph(fetcher)
    message = _ai(("A", "send_email", {"to": "a@x"}), ("B", "send_email", {"to": "b@x"}))
    first = await _run(graph, {"messages": [message]}, False)
    with caplog.at_level("WARNING", logger="dotfetch"):
        result = await _approve_one_at_a_time(
            graph, first, lambda call_id: {"approved": True, "tool_call_id": call_id}, False
        )
    assert "does not expose the task state" in caplog.text
    assert caplog.text.count("does not expose the task state") == 1
    assert set(fetcher.sent) == {"a@x", "b@x"}  # may repeat: the pre-fix behaviour
    assert set(_tool_messages(result)) == {"A", "B"}


@pytest.mark.parametrize("sync", [False, True])
async def test_langgraph_calls_routed_to_nodes_of_your_own_each_run_once(fetcher, sync):
    """Calls of one message run by separate nodes are separate tasks: nothing holds them."""
    pytest.importorskip("langgraph.prebuilt")
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, MessagesState, StateGraph

    from dotfetch.langchain import LangChainAdapter

    tools = await LangChainAdapter(fetcher).select("send an email message", limit=6)
    [email] = [t for t in tools if t.name == "send_email"]

    def node_for(call_id: str) -> Any:
        # Pass the node's config on: before Python 3.11 an async node's callees
        # see the graph run (get_config, interrupt) only through it.
        def run(state: dict[str, Any], config) -> dict[str, Any]:
            [call] = [c for c in state["messages"][0].tool_calls if c["id"] == call_id]
            return {"messages": [email.invoke({**call, "type": "tool_call"}, config)]}

        async def arun(state: dict[str, Any], config) -> dict[str, Any]:
            [call] = [c for c in state["messages"][0].tool_calls if c["id"] == call_id]
            return {"messages": [await email.ainvoke({**call, "type": "tool_call"}, config)]}

        return run if sync else arun

    builder = StateGraph(MessagesState)
    builder.add_node("send_a", node_for("A"))
    builder.add_node("send_b", node_for("B"))
    builder.add_edge(START, "send_a")
    builder.add_edge("send_a", "send_b")
    builder.add_edge("send_b", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    message = _ai(("A", "send_email", {"to": "a@x"}), ("B", "send_email", {"to": "b@x"}))
    first = await _run(graph, {"messages": [message]}, sync)
    result = await _approve_one_at_a_time(
        graph, first, lambda call_id: {"approved": True, "tool_call_id": call_id}, sync
    )
    assert fetcher.sent == ["a@x", "b@x"]
    assert {k: m.content for k, m in _tool_messages(result).items()} == {
        "A": "sent:a@x",
        "B": "sent:b@x",
    }


async def test_langgraph_sibling_for_a_tool_the_tool_node_lacks_does_not_hold_a_call(fetcher):
    """A ToolNode answers a call to a tool it does not hold with an error; it never asks."""
    pytest.importorskip("langgraph.prebuilt")
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode
    from langgraph.types import Command

    from dotfetch.langchain import LangChainAdapter

    @fetcher.register(requires_confirmation=True)
    def wipe_disk(disk: str) -> str:
        """Erase every file on a disk."""
        fetcher.sent.append(f"wiped:{disk}")
        return f"wiped:{disk}"

    await fetcher.sync()
    tools = await LangChainAdapter(fetcher).select("send an email message", limit=6)
    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode([t for t in tools if t.name == "send_email"]))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    message = _ai(("A", "send_email", {"to": "a@x"}), ("B", "wipe_disk", {"disk": "c"}))
    first = await graph.ainvoke({"messages": [message]}, THREAD)
    assert [i.value["tool_call_id"] for i in first["__interrupt__"]] == ["A"]
    result = await graph.ainvoke(Command(resume={"approved": True, "tool_call_id": "A"}), THREAD)
    assert "__interrupt__" not in result
    assert fetcher.sent == ["a@x"]
    messages = _tool_messages(result)
    assert messages["A"].content == "sent:a@x"
    assert messages["B"].status == "error"


async def test_langgraph_plain_tool_matching_a_confirmation_pattern_does_not_hold_a_call(fetcher):
    """A LangChain tool of your own never asks, even if a confirmation pattern matches it."""
    pytest.importorskip("langgraph.prebuilt")
    from langchain_core.tools import tool as lc_tool
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode
    from langgraph.types import Command

    from dotfetch.langchain import LangChainAdapter

    assert fetcher.requires_confirmation("delete_cache")  # the default "delete_*" pattern

    @lc_tool
    def delete_cache(key: str) -> str:
        """Drop a cache entry."""
        return f"dropped:{key}"

    tools = await LangChainAdapter(fetcher).select("send an email message", limit=6)
    builder = StateGraph(MessagesState)
    email = [t for t in tools if t.name == "send_email"]
    builder.add_node("tools", ToolNode([*email, delete_cache]))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    message = _ai(("A", "send_email", {"to": "a@x"}), ("B", "delete_cache", {"key": "k"}))
    first = await graph.ainvoke({"messages": [message]}, THREAD)
    assert [i.value["tool_call_id"] for i in first["__interrupt__"]] == ["A"]
    result = await graph.ainvoke(Command(resume={"approved": True, "tool_call_id": "A"}), THREAD)
    assert "__interrupt__" not in result
    assert fetcher.sent == ["a@x"]
    messages = _tool_messages(result)
    assert messages["A"].content == "sent:a@x"
    assert messages["B"].content == "dropped:k"


def test_langgraph_named_call_ids():
    pytest.importorskip("langchain_core")
    from dotfetch.integrations.frameworks.langchain import _named_call_ids

    assert _named_call_ids(True) is None
    assert _named_call_ids({"approved": True}) is None
    assert _named_call_ids({"approved": True, "tool_call_id": "A"}) == {"A"}
    assert _named_call_ids({"approved": True, "tool_call_id": ("A", "B")}) == {"A", "B"}
    assert _named_call_ids({"approved": True, "tool_call_id": None}) == frozenset()


# --------------------------------------------------------------------------- #
# Agent Framework: SecurityPolicy-pattern-gated tools get AF's approval flow
# --------------------------------------------------------------------------- #


async def test_af_policy_pattern_gated_tool_requires_af_approval():
    pytest.importorskip("agent_framework")
    from dotfetch.integrations.agent_framework_bridge import (
        DotFetchToolBridge,
        _tool_approval_mode,
    )

    g = await _build(security_policy=SecurityPolicy(require_confirmation=["delete_*"]))
    try:
        definitions = {t.name: t for t in g.list_tools_sync()}
        assert definitions["delete_record"].requires_confirmation is False  # pattern only
        assert _tool_approval_mode(definitions["delete_record"]) is None  # no policy in sight
        assert _tool_approval_mode(definitions["delete_record"], g) == "always_require"
        assert _tool_approval_mode(definitions["get_weather"], g) is None

        native = {
            t.name: t
            for t in DotFetchToolBridge(g, as_function_tool=True).wrap_tools(
                list(definitions.values())
            )
        }
        assert native["delete_record"].approval_mode == "always_require"
        assert native["send_email"].approval_mode == "always_require"
        assert native["get_weather"].approval_mode == "never_require"

        # AF only invokes an always_require tool once it is approved; that call
        # must then get past dotfetch's confirmation gate (it never could before).
        result = await native["delete_record"].invoke(arguments={"record_id": "r1"})
        assert " ".join(c.text or "" for c in result) == "deleted:r1"
        assert g.sent == ["deleted:r1"]
    finally:
        await g.close()


async def test_af_bare_wrapper_of_a_pattern_gated_tool_keeps_the_fetcher_gate():
    from dotfetch.integrations.agent_framework_bridge import DotFetchToolBridge

    g = await _build(security_policy=SecurityPolicy(require_confirmation=["delete_*"]))
    try:
        bare = {
            t.__name__: t
            for t in DotFetchToolBridge(g, as_function_tool=False).wrap_tools(g.list_tools_sync())
        }
        result = json.loads(await bare["delete_record"](record_id="r1"))
        assert "error" in result
        assert g.sent == []
    finally:
        await g.close()
