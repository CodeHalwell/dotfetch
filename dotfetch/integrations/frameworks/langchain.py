"""LangChain native tool adapter for dotfetch.

Selects a relevant slice of dotfetch tools and wraps each as a LangChain
``StructuredTool``, the native tool object LangChain chat models, ``create_agent``
and LangGraph's ``ToolNode`` all consume. Every call routes through
``fetcher.execute``, and the tools use LangChain's and LangGraph's own mechanisms:

- **Errors** -- a failed call raises LangChain's ``ToolException`` and the tool
  has ``handle_tool_error=True``, so the model receives an error ``ToolMessage``
  (``status="error"``) and can correct itself instead of the run ending.
  ``error_formatter`` redacts the text; ``error_mode="raise"`` lets
  :class:`~dotfetch.integrations.frameworks.base.ToolExecutionError`
  propagate instead.
- **Approval** -- a confirmation-gated call (``requires_confirmation=True`` or a
  ``SecurityPolicy(require_confirmation=[...])`` pattern) pauses the graph with
  LangGraph's ``interrupt()``. Resume with ``Command(resume=True)`` (or
  ``{"approved": True}``) to run it exactly once; anything else rejects it.
  An approval can name the call it is for,
  ``{"approved": True, "tool_call_id": request["tool_call_id"]}``, and is then
  only ever used by that call. Naming it is required when one ``ToolNode`` run
  holds several gated calls: a bare ``True`` could reach any of them, so it is
  refused there and the call is not run. In such a step named decisions are
  matched by id, and no call in the step runs until every gated call has a
  decision, because LangGraph re-runs the node on each resume.
  This needs a LangGraph run with a checkpointer; elsewhere the model is told
  the call needs approval and it is not run.
- **Run context** -- a dotfetch tool reads the LangGraph run (``context=``,
  ``store``, ``config``, ``tool_call_id``) with :func:`current_tool_runtime`, or
  through :func:`dotfetch.current_tool_invocation`.
- **Tracing** -- an active OpenTelemetry span, else the current LangSmith run,
  becomes the dotfetch ``ToolCall``'s trace and parent span.

Per-turn selection lives in :class:`~dotfetch.langgraph.LangGraphAdapter`
(``create_agent`` middleware). The ``langchain-core`` import is lazy so
``import dotfetch`` never requires LangChain.

Public entry point: :class:`LangChainAdapter`.
"""

from __future__ import annotations

import contextvars
import functools
import logging
import threading
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from dotfetch.core.invocation import current_tool_invocation
from dotfetch.integrations.frameworks.base import (
    DEFAULT_TOOL_LIMIT,
    PER_RUN_TIER,
    BaseFrameworkAdapter,
    ToolConfirmationRequiredError,
    ToolExecutionError,
    ToolSpec,
    _run_coroutine_sync,
)
from dotfetch.integrations.frameworks.native import (
    ErrorFormatter,
    ErrorMode,
    check_error_mode,
    execute_spec,
    failure_text,
    otel_ids,
)

if TYPE_CHECKING:
    from dotfetch.core.fetcher import DotFetch

logger = logging.getLogger(__name__)

FRAMEWORK_NAME = "langchain"

_INSTALL_HINT = (
    "LangChain support requires `langchain-core`. Install it with "
    "`pip install 'dotfetch[langchain]'` (or `uv add 'dotfetch[langchain]'`)."
)

_PENDING_APPROVAL_TEXT = (
    "This tool call requires human approval and was not run. Ask the user to "
    "approve it, or continue without it."
)
_REJECTED_TEXT = "The user rejected this tool call, so it was not run."
_AWAITING_OTHERS_TEXT = (
    "This tool call has not run yet: other tool calls in the same step are still "
    "waiting for a human decision."
)


class _Wait:
    """Type of :data:`_WAIT`."""

    def __repr__(self) -> str:
        return "_WAIT"


#: Returned by :func:`_ask_approval` (and ``_decide``) for a call that must not run yet.
#: A sentinel object, so it cannot be confused with any value a resume carries.
_WAIT = _Wait()
_NO_DECISION = object()

#: The id of the tool call being run, set by the tool's ``invoke``/``ainvoke``.
_CALL_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "dotfetch_langchain_call_id", default=None
)


@dataclass(frozen=True)
class DotFetchToolRuntime:
    """The LangChain / LangGraph run a dotfetch tool is executing in.

    Read inside a dotfetch tool handler with :func:`current_tool_runtime`.

    Attributes:
        config: The ``RunnableConfig`` for this call (``configurable``,
            ``metadata``, ``tags``, callbacks), or ``None`` outside a run.
        tool_call_id: The model-issued id of this call, when the tool was
            invoked with a ``ToolCall`` (as ``ToolNode`` and agents do).
        context: The LangGraph run's ``context=`` object (the static runtime
            context), or ``None``.
        store: The LangGraph ``BaseStore`` attached to the graph, or ``None``.
    """

    config: Any = None
    tool_call_id: str | None = None
    context: Any = None
    store: Any = None
    extras: Mapping[str, Any] = field(default_factory=dict)


def current_tool_runtime() -> DotFetchToolRuntime | None:
    """The LangChain/LangGraph run of the dotfetch tool currently executing.

    ``None`` outside a tool call driven by this adapter.
    """
    invocation = current_tool_invocation()
    if invocation is None or not isinstance(invocation.native_context, DotFetchToolRuntime):
        return None
    return invocation.native_context


def _call_id(tool_input: Any) -> str | None:
    if isinstance(tool_input, Mapping) and tool_input.get("type") == "tool_call":
        call_id = tool_input.get("id")
        return str(call_id) if call_id is not None else None
    return None


def _runtime() -> DotFetchToolRuntime:
    """Capture the current run's config and LangGraph runtime, best effort."""
    config = None
    context = None
    store = None
    try:
        from langchain_core.runnables.config import var_child_runnable_config

        config = var_child_runnable_config.get()
    except Exception:  # pragma: no cover - langchain-core internals moved
        logger.debug("Could not read the LangChain RunnableConfig.", exc_info=True)
    try:
        from langgraph.runtime import get_runtime

        runtime = get_runtime()
        context = getattr(runtime, "context", None)
        store = getattr(runtime, "store", None)
    except Exception:  # not in a LangGraph run, or LangGraph not installed
        pass
    return DotFetchToolRuntime(
        config=config, tool_call_id=_CALL_ID.get(), context=context, store=store
    )


def _metadata(runtime: DotFetchToolRuntime) -> dict[str, Any]:
    config = runtime.config or {}
    configurable = config.get("configurable") or {}
    metadata = config.get("metadata") or {}
    extras: dict[str, Any] = {}
    if configurable.get("thread_id") is not None:
        extras["thread_id"] = configurable["thread_id"]
    for key in ("langgraph_node", "langgraph_step"):
        if key in metadata:
            extras[key] = metadata[key]
    return extras


def _trace_ids() -> tuple[str | None, str | None]:
    """The active OTel span, else the current LangSmith run tree."""
    ids = otel_ids()
    if ids != (None, None):
        return ids
    try:
        from langsmith.run_helpers import get_current_run_tree

        run = get_current_run_tree()
    except Exception:
        return None, None
    if run is None:
        return None, None
    trace_id = getattr(run, "trace_id", None)
    span_id = getattr(run, "id", None)
    return (str(trace_id) if trace_id else None, str(span_id) if span_id else None)


def _is_approval(answer: Any) -> bool:
    """Whether a ``Command(resume=...)`` value approves the call.

    Only ``True`` or a mapping with ``"approved": True`` approves; anything
    else (strings included) rejects, so a loosely worded answer never runs a
    gated tool.
    """
    if answer is True:
        return True
    return isinstance(answer, Mapping) and answer.get("approved") is True


def _named_call_ids(answer: Any) -> frozenset[str] | None:
    """The tool call ids a resume value says it is for, or ``None`` if it names none.

    ``{"approved": ..., "tool_call_id": <id>}``; the id may also be a list of ids.
    """
    if not isinstance(answer, Mapping) or "tool_call_id" not in answer:
        return None
    named = answer["tool_call_id"]
    if isinstance(named, str):
        return frozenset({named})
    if isinstance(named, (list, tuple, set, frozenset)):
        return frozenset(item for item in named if isinstance(item, str))
    return frozenset()  # names something that is not a call id: matches no call


def _gated_tool_names(fetcher: DotFetch) -> set[str]:
    """Every name (bare and framework-facing) of the fetcher's confirmation-gated tools."""
    from dotfetch.integrations.frameworks.base import _native_tool_names

    definitions = fetcher.list_tools_sync()
    native = _native_tool_names(definitions)
    names: set[str] = set()
    for definition in definitions:
        if fetcher.requires_confirmation(definition):
            names.add(definition.name)
            names.add(native.get(f"{definition.namespace}.{definition.name}", definition.name))
    return names


def _pending_sibling_calls(
    configurable: Mapping[str, Any], call_id: str
) -> list[tuple[str, str]] | None:
    """``(id, name)`` of the other unanswered tool calls issued alongside ``call_id``.

    Read from the graph's ``messages`` state: the AI message carrying this call,
    minus the calls that already have a ``ToolMessage``. ``None`` when that
    cannot be determined (no ``messages`` channel, or the call is not in it).
    """
    read = configurable.get("__pregel_read")
    if read is None:
        return None
    try:
        messages = list(read("messages") or ())
    except Exception:
        return None
    for index in range(len(messages) - 1, -1, -1):
        calls = getattr(messages[index], "tool_calls", None) or ()
        if not any(isinstance(c, Mapping) and c.get("id") == call_id for c in calls):
            continue
        answered = {getattr(m, "tool_call_id", None) for m in messages[index + 1 :]}
        return [
            (str(c.get("id")), str(c.get("name")))
            for c in calls
            if isinstance(c, Mapping) and c.get("id") != call_id and c.get("id") not in answered
        ]
    return None


def _shares_its_id(configurable: Mapping[str, Any], call_id: str) -> bool:
    """Whether another tool call of the same AI message carries ``call_id`` too.

    Decisions are matched to calls by id. Some local and OpenAI-compatible
    servers repeat one, and then a single approval is taken for every call
    that shares it.
    """
    read = configurable.get("__pregel_read")
    if read is None:
        return False
    try:
        messages = list(read("messages") or ())
    except Exception:
        return False
    for message in reversed(messages):
        calls = getattr(message, "tool_calls", None) or ()
        count = sum(isinstance(c, Mapping) and c.get("id") == call_id for c in calls)
        if count:
            return count > 1
    return False


def _other_pending_calls(configurable: Mapping[str, Any], call_id: str) -> list[str] | None:
    """Names of the other unanswered tool calls issued alongside ``call_id``."""
    pending = _pending_sibling_calls(configurable, call_id)
    return None if pending is None else [name for _, name in pending]


def _bare_approval_is_ambiguous(spec: ToolSpec, config: Mapping[str, Any]) -> bool:
    """Whether an approval that names no call could have been meant for another call.

    LangGraph hands a node's resume values to its ``interrupt()`` calls in the
    order they happen to be made. A ``ToolNode`` runs its calls concurrently,
    so when one run holds several gated calls a bare ``True`` reaches whichever
    asks first, not necessarily the call the human was shown. Anything that
    cannot be shown to be unambiguous counts as ambiguous.
    """
    call_id = _CALL_ID.get()
    if call_id is None:
        # Invoked with plain arguments from the caller's own node: its
        # interrupts are sequential and LangGraph matches them in order.
        return False
    configurable = config.get("configurable") or {}
    others = _other_pending_calls(configurable, call_id)
    if others is None:
        return True
    fetcher = spec._fetcher
    try:
        gated = _gated_tool_names(fetcher)
        if not any(name in gated or fetcher.requires_confirmation(name) for name in others):
            return False
    except Exception:
        logger.debug("Could not tell which sibling tool calls are gated.", exc_info=True)
        return True
    # Several gated calls are pending. ``create_agent`` runs each tool call as
    # its own task (a ``Send``), and LangGraph then insists on a resume map
    # keyed by interrupt id, so each value was addressed to one call's
    # interrupt. In a single task the values are shared, hence ambiguous.
    triggers = (config.get("metadata") or {}).get("langgraph_triggers") or ()
    own_task = "__pregel_push" in triggers
    return not (own_task and configurable.get("__pregel_resume_map"))


_NOT_KNOWN = object()


def _tool_node_tools(configurable: Mapping[str, Any]) -> Any:
    """The ``ToolNode``'s tools by name for this task, or ``None`` if its node is not one.

    The running task is reached through LangGraph's ``__pregel_call``, whose
    first argument is a weak reference to it, and its node is the step of its
    ``proc`` with a ``tools_by_name`` mapping. :data:`_NOT_KNOWN` when the task
    cannot be read.
    """
    call = configurable.get("__pregel_call")
    args = getattr(call, "args", None) or ()
    try:
        task = args[0]() if args and callable(args[0]) else None
    except Exception:
        task = None
    proc = getattr(task, "proc", None)
    if proc is None:
        return _NOT_KNOWN
    for step in getattr(proc, "steps", None) or (proc,):
        tools = getattr(step, "tools_by_name", None)
        if isinstance(tools, Mapping):
            return tools
    return None


def _asks_for_approval(tool: Any) -> bool:
    """Whether ``tool`` is one of this adapter's tools and interrupts for approval.

    Only those ask: another tool in the ``ToolNode`` never interrupts, even
    when the fetcher's confirmation patterns match its name.
    """
    asks = getattr(tool, "_dotfetch_asks_approval", None)
    if not callable(asks):
        return False
    try:
        return bool(asks())
    except Exception:
        logger.debug("Could not tell whether a sibling tool asks for approval.", exc_info=True)
        return False


def _gated_siblings_sharing_the_task(spec: ToolSpec, config: Mapping[str, Any]) -> set[str]:
    """Ids of the other confirmation-gated calls that run in this call's task.

    Only a ``ToolNode`` task runs several calls of one AI message together,
    sharing its interrupts and its resume values; it runs every call of the
    message. A sibling counts only when its tool in that node is one of this
    adapter's and asks for approval: a call naming a tool the node does not
    hold fails without asking, and other tools never ask.
    So this is empty when the call runs in a task of its own (``create_agent``
    sends each tool call as a separate task), when the task's node is not a
    ``ToolNode`` (a node of your own that calls the tools, say), and when this
    cannot be read.
    """
    call_id = _CALL_ID.get()
    if call_id is None:
        return set()
    configurable = config.get("configurable") or {}
    triggers = (config.get("metadata") or {}).get("langgraph_triggers") or ()
    if "__pregel_push" in triggers:
        return set()
    siblings = _pending_sibling_calls(configurable, call_id)
    if not siblings:
        return set()
    node_tools = _tool_node_tools(configurable)
    if node_tools is _NOT_KNOWN:
        _warn_internals_missing()
        return set()
    if node_tools is None:
        return set()
    return {sibling_id for sibling_id, name in siblings if _asks_for_approval(node_tools.get(name))}


#: Guards taking this resume's value into the task's list (see ``_task_decisions``).
#: A thread lock: ToolNode's sync path runs calls on threads, and its async path
#: runs them on one event loop, which this also serialises because the guarded
#: section never awaits. Keep it free of ``await``.
_RESUME_LOCK = threading.Lock()
_warned_internals_missing = False


def _warn_internals_missing() -> None:
    """Say once that tool calls sharing a ``ToolNode`` step are back to the old behaviour."""
    global _warned_internals_missing
    if _warned_internals_missing:
        return
    _warned_internals_missing = True
    logger.warning(
        "This LangGraph version does not expose the task state dotfetch reads to "
        "hold back tool calls that share a ToolNode step with approval-gated calls. "
        "Such calls may run again when the run resumes after an approval."
    )


def _task_decisions(config: Mapping[str, Any]) -> list[Any] | None:
    """Every decision this attempt of the task holds: earlier resumes' and this one's.

    LangGraph keeps a task's resume values in a list, and the value of the
    current ``Command(resume=...)`` apart until an ``interrupt()`` takes it.
    This takes it the same way ``interrupt()`` does -- appended to the list,
    which is written back to the checkpoint -- so the list is complete
    whichever call in the task reads it first. ``None`` if the LangGraph
    internals this relies on are not there.
    """
    configurable = config.get("configurable") or {}
    scratchpad = configurable.get("__pregel_scratchpad")
    resume = getattr(scratchpad, "resume", None)
    take = getattr(scratchpad, "get_null_resume", None)
    send = configurable.get("__pregel_send")
    if not isinstance(resume, list) or not callable(take) or not callable(send):
        _warn_internals_missing()
        return None
    with _RESUME_LOCK:
        try:
            new = take(True)
        except Exception:
            _warn_internals_missing()
            logger.debug("Could not read this resume's value.", exc_info=True)
            return None
        if new is not None:
            resume.append(new)
            send([("__resume__", resume)])
        return list(resume)


def _decision_for(decisions: list[Any], call_id: str) -> Any:
    """The first decision naming ``call_id``, or :data:`_NO_DECISION`."""
    for decision in decisions:
        named = _named_call_ids(decision)
        if named and call_id in named:
            return decision
    return _NO_DECISION


def _must_wait_for_other_decisions(decisions: list[Any], gated_ids: set[str]) -> bool:
    """Whether a call must hold off because its task will be interrupted in this attempt.

    LangGraph runs a node again from the start on every resume and discards
    what an interrupted attempt did. When one ``ToolNode`` task holds gated
    calls, their decisions arrive one resume at a time, so a call that ran in
    an earlier attempt -- an approved one, or one needing no approval -- would
    run again on the next resume. A call therefore runs only in the attempt
    where every gated call in the task has a decision, the attempt whose
    results LangGraph keeps.

    A gated call has a decision when one names it. The others each take one
    decision that names no gated call of the task (a bare ``True``, say),
    so the task is interrupted again while there are fewer of those than
    gated calls left without a named decision.

    Counting those is safe because ``interrupt()`` hands each one to a gated
    call that has no named decision, and that call then ends without
    interrupting again: a bare approval that is ambiguous, or a decision
    naming some other call, is reported as not run. So with as many of them as
    undecided gated calls, this attempt is the last one and nothing in it
    runs twice.
    """
    named: set[str] = set()
    unattributed = 0
    for decision in decisions:
        ids = _named_call_ids(decision)
        if ids and ids & gated_ids:
            named |= ids & gated_ids
        else:
            unattributed += 1
    return len(gated_ids - named) > unattributed


def _ungated_call_must_wait(spec: ToolSpec) -> bool:
    """Whether a call needing no approval must wait for its gated siblings' decisions."""
    try:
        from langgraph.config import get_config
    except ImportError:
        return False
    try:
        config = get_config()
    except RuntimeError:  # not inside a graph run
        return False
    if (config.get("configurable") or {}).get("__pregel_checkpointer") is None:
        return False  # gated calls report "not run" instead of interrupting
    gated = _gated_siblings_sharing_the_task(spec, config)
    if not gated:
        return False
    decisions = _task_decisions(config)
    if decisions is None:
        return False
    return _must_wait_for_other_decisions(decisions, gated)


def _interrupt_for(request: dict[str, Any], call_id: str | None, siblings: set[str]) -> Any:
    """``interrupt()`` until it returns a decision that is not addressed to a sibling.

    ``interrupt()`` hands out a task's resume values by position, and the calls
    of a ``ToolNode`` task reach it in no fixed order. A value naming another
    gated call of the task is left for that call, which finds it by its id.

    The loop ends: each pass either takes the next of the task's resume values,
    a finite list, or raises ``GraphInterrupt`` once they are used up.
    """
    while True:
        answer = _interrupt(request)
        named = _named_call_ids(answer)
        if named and call_id not in named and named & siblings:
            continue
        return answer


def _interrupt(request: dict[str, Any]) -> Any:
    from langgraph.types import interrupt

    return interrupt(request)


def _ask_approval(spec: ToolSpec, arguments: Mapping[str, Any]) -> bool | _Wait | None:
    """Pause the LangGraph run for a human decision on this call.

    Returns ``True``/``False`` once the run is resumed with a decision for this
    call, or ``None`` when the call has no usable decision and must not run as
    approved: there is no resumable LangGraph run to pause (no graph, or no
    checkpointer), the decision names a different ``tool_call_id``, or an
    approval names no call while several gated calls share the run. Returns
    :data:`_WAIT` for an approved call whose task still has gated calls
    without a decision (see :func:`_must_wait_for_other_decisions`). Raises
    LangGraph's ``GraphInterrupt`` to pause the run.

    In a task shared with other gated calls, a decision naming this call is
    found by its ``tool_call_id`` wherever it sits among the task's resume
    values, rather than by the order the calls reached ``interrupt()``.
    """
    try:
        from langgraph.config import get_config
    except ImportError:
        return None
    try:
        config = get_config()
    except RuntimeError:  # not inside a graph run
        return None
    configurable = config.get("configurable") or {}
    if configurable.get("__pregel_checkpointer") is None:
        # An interrupt could never be resumed, so the model is told instead.
        logger.debug(
            "Tool %r needs approval but this LangGraph run has no checkpointer; "
            "reporting it as not run.",
            spec.native_name,
        )
        return None
    call_id = _CALL_ID.get()
    triggers = (config.get("metadata") or {}).get("langgraph_triggers") or ()
    if (
        call_id is not None
        and "__pregel_push" not in triggers  # a task of its own: nothing is shared
        and _shares_its_id(configurable, call_id)
    ):
        logger.warning(
            "Tool %r needs approval, but several tool calls in this message have the id %r, "
            "so an approval could not be matched to one of them; the call was not run.",
            spec.native_name,
            call_id,
        )
        return None
    request = {
        "type": "fetcher_approval",
        "tool": spec.native_name,
        "description": spec.description,
        "arguments": dict(arguments),
        "tool_call_id": call_id,
    }
    siblings = _gated_siblings_sharing_the_task(spec, config)
    decisions = _task_decisions(config) if siblings else None
    answer = _NO_DECISION
    if decisions is not None and call_id is not None:
        answer = _decision_for(decisions, call_id)
    if answer is _NO_DECISION:
        answer = _interrupt_for(request, call_id, siblings)

    def approved() -> bool | _Wait:
        if decisions is None or call_id is None:
            return True
        current = _task_decisions(config) or decisions
        gated = siblings | {call_id}
        return _WAIT if _must_wait_for_other_decisions(current, gated) else True

    named = _named_call_ids(answer)
    if named is not None:
        if call_id is None or call_id not in named:
            logger.warning(
                "The approval decision LangGraph resumed tool %r (call %r) with names "
                "another tool call; the call was not run.",
                spec.native_name,
                call_id,
            )
            return None
        if not _is_approval(answer):
            return False
        return approved()
    if not _is_approval(answer):
        return False
    if _bare_approval_is_ambiguous(spec, config):
        logger.warning(
            "Tool %r (call %r) was approved without naming the call while other "
            "confirmation-gated calls were pending, so it was not run. Resume with "
            '{"approved": True, "tool_call_id": <the interrupt value\'s tool_call_id>}.',
            spec.native_name,
            call_id,
        )
        return None
    return approved()


def _needs_approval(spec: ToolSpec) -> bool:
    fetcher = spec._fetcher
    if fetcher is None:
        return False
    return fetcher.requires_confirmation(spec.tool or spec.name, spec._namespace)


async def _execute(
    spec: ToolSpec,
    arguments: dict[str, Any],
    runtime: DotFetchToolRuntime,
    *,
    approved: bool,
    framework: str,
    trace_ids: tuple[str | None, str | None],
) -> Any:
    return await execute_spec(
        spec,
        arguments,
        framework=framework,
        native_context=runtime,
        deps=runtime.context,
        tool_call_id=runtime.tool_call_id,
        metadata=_metadata(runtime),
        approved=approved,
        trace_ids=trace_ids,
    )


def _tool_exception(exc: ToolExecutionError, formatter: ErrorFormatter | None) -> Exception:
    from langchain_core.tools import ToolException

    if isinstance(exc, ToolConfirmationRequiredError):
        return ToolException(_PENDING_APPROVAL_TEXT)
    return ToolException(failure_text(exc, formatter))


_TOOL_CLASSES: dict[Any, Any] = {}


def _tool_class() -> Any:
    """``StructuredTool`` subclass that records the ``ToolCall`` id while it runs."""
    try:
        from langchain_core.tools import StructuredTool
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc
    if not isinstance(StructuredTool, type):  # a test stub
        return StructuredTool
    cached = _TOOL_CLASSES.get(StructuredTool)
    if cached is not None:
        return cached

    from pydantic import PrivateAttr

    class DotFetchStructuredTool(StructuredTool):  # type: ignore[misc, valid-type]
        """A dotfetch tool as a LangChain ``StructuredTool``."""

        #: Whether a call of this tool interrupts the graph for approval.
        _dotfetch_asks_approval: Any = PrivateAttr(default=None)

        def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
            token = _CALL_ID.set(_call_id(input))
            try:
                return super().invoke(input, config, **kwargs)
            finally:
                _CALL_ID.reset(token)

        async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
            token = _CALL_ID.set(_call_id(input))
            try:
                return await super().ainvoke(input, config, **kwargs)
            finally:
                _CALL_ID.reset(token)

    _TOOL_CLASSES[StructuredTool] = DotFetchStructuredTool
    return DotFetchStructuredTool


def _spec_to_langchain(
    spec: ToolSpec,
    *,
    error_mode: ErrorMode = "model",
    error_formatter: ErrorFormatter | None = None,
    framework: str = FRAMEWORK_NAME,
) -> Any:
    """Wrap a :class:`ToolSpec` as a LangChain ``StructuredTool``.

    Args:
        spec: The tool to wrap.
        error_mode: ``"model"`` (errors become an error ``ToolMessage``,
            confirmation-gated calls interrupt for approval) or ``"raise"``.
        error_formatter: Rewrites failure text before the model sees it.
        framework: Name recorded on the :class:`ToolInvocationContext`.

    Raises:
        ImportError: If ``langchain-core`` is not installed.
    """
    error_mode = check_error_mode(error_mode)
    tool_cls = _tool_class()
    model_mode = error_mode == "model"

    def _decide(arguments: dict[str, Any]) -> bool | _Wait | None:
        """``True`` to run approved, ``False`` if rejected, ``None`` to just run.

        :data:`_WAIT` when the call must not run in this attempt.
        """
        if not model_mode:
            return None
        if not _needs_approval(spec):
            return _WAIT if _ungated_call_must_wait(spec) else None
        return _ask_approval(spec, arguments)

    async def _arun(**kwargs: Any) -> Any:
        runtime = _runtime()
        decision = _decide(kwargs)
        if decision is False or decision is _WAIT:
            from langchain_core.tools import ToolException

            if decision is _WAIT:
                logger.debug(
                    "Holding back %r until its step's gated calls have decisions.", spec.native_name
                )
            raise ToolException(_REJECTED_TEXT if decision is False else _AWAITING_OTHERS_TEXT)
        try:
            return await _execute(
                spec,
                kwargs,
                runtime,
                approved=decision is True,
                framework=framework,
                trace_ids=_trace_ids(),
            )
        except ToolExecutionError as exc:
            if not model_mode:
                raise
            raise _tool_exception(exc, error_formatter) from exc

    def _run(**kwargs: Any) -> Any:
        # Read the run state and ask for approval on this thread: LangGraph's
        # interrupt() and config live in this thread's context, not the bridge's.
        runtime = _runtime()
        decision = _decide(kwargs)
        if decision is False or decision is _WAIT:
            from langchain_core.tools import ToolException

            if decision is _WAIT:
                logger.debug(
                    "Holding back %r until its step's gated calls have decisions.", spec.native_name
                )
            raise ToolException(_REJECTED_TEXT if decision is False else _AWAITING_OTHERS_TEXT)
        trace_ids = _trace_ids()
        try:
            return _run_coroutine_sync(
                _execute(
                    spec,
                    kwargs,
                    runtime,
                    approved=decision is True,
                    framework=framework,
                    trace_ids=trace_ids,
                )
            )
        except ToolExecutionError as exc:
            if not model_mode:
                raise
            raise _tool_exception(exc, error_formatter) from exc

    tool = tool_cls.from_function(
        func=_run,
        coroutine=_arun,
        name=spec.native_name,
        description=spec.description,
        args_schema=spec.parameters,
        handle_tool_error=model_mode,
    )
    if hasattr(tool, "_dotfetch_asks_approval"):
        tool._dotfetch_asks_approval = lambda: model_mode and _needs_approval(spec)
    return tool


class LangChainAdapter(BaseFrameworkAdapter):
    """Route dotfetch-selected tools into LangChain.

    :meth:`select` returns native ``StructuredTool`` objects for
    ``model.bind_tools(...)`` or ``create_agent(tools=...)``; each call still
    goes through ``fetcher.execute`` (retries, timeouts, circuit breakers and the
    security policy apply)::

        from dotfetch.langchain import LangChainAdapter

        adapter = LangChainAdapter(fetcher)
        tools = await adapter.select("email the quarterly report", limit=3)
        llm = ChatOpenAI(model="gpt-5.5").bind_tools(tools)

    For selection that changes every model turn inside an agent, use
    :meth:`middleware` with ``langchain.agents.create_agent`` (or
    :class:`~dotfetch.langgraph.LangGraphAdapter`).

    Args:
        fetcher: The registry to select from and execute against.
        default_limit: Default selection budget.
        error_mode: Default ``ErrorMode`` for the tools this adapter builds.
        error_formatter: Rewrites failure text before the model sees it.
    """

    live_tier = PER_RUN_TIER
    _live_delegate = "_bound_select"
    _framework_name = FRAMEWORK_NAME

    def __init__(
        self,
        fetcher: DotFetch,
        *,
        default_limit: int = DEFAULT_TOOL_LIMIT,
        error_mode: ErrorMode = "model",
        error_formatter: ErrorFormatter | None = None,
    ) -> None:
        super().__init__(fetcher, default_limit=default_limit)
        self._error_mode = check_error_mode(error_mode)
        self._error_formatter = error_formatter

    def _mode(self, error_mode: ErrorMode | None) -> ErrorMode:
        return self._error_mode if error_mode is None else check_error_mode(error_mode)

    @staticmethod
    def convert(
        spec: ToolSpec,
        *,
        error_mode: ErrorMode = "model",
        error_formatter: ErrorFormatter | None = None,
    ) -> Any:
        """Wrap a single :class:`ToolSpec` as a LangChain ``StructuredTool``."""
        return _spec_to_langchain(spec, error_mode=error_mode, error_formatter=error_formatter)

    async def select(
        self,
        query: str,
        *,
        limit: int | None = None,
        score_threshold: float = 0.0,
        namespaces: list[str] | None = None,
        tools_already_used: list[str] | None = None,
        required: list[str] | None = None,
        always_include: list[str] | None = None,
        error_mode: ErrorMode | None = None,
    ) -> list[Any]:
        """Select tools for ``query`` once, as ``StructuredTool`` objects."""
        from dotfetch.integrations.frameworks.base import DotFetchToolset

        mode = self._mode(error_mode)
        specs = await DotFetchToolset(self._fetcher).select(
            query,
            tools_already_used=tools_already_used,
            **self._selection_kwargs(limit, score_threshold, namespaces, required, always_include),
        )
        return [
            _spec_to_langchain(
                s,
                error_mode=mode,
                error_formatter=self._error_formatter,
                framework=self._framework_name,
            )
            for s in specs
        ]

    async def middleware(
        self,
        *,
        limit: int | None = None,
        score_threshold: float = 0.0,
        namespaces: list[str] | None = None,
        required: list[str] | None = None,
        always_include: list[str] | None = None,
        error_mode: ErrorMode | None = None,
        sticky: bool = True,
        max_offered: int | None = None,
        query_from_results: bool = True,
    ) -> Any:
        """A ``create_agent`` middleware that re-selects dotfetch tools every model turn.

        The middleware carries the whole in-scope catalogue as its ``tools``, so
        pass it alone: ``create_agent(model, middleware=[await adapter.middleware()])``.
        See :class:`~dotfetch.integrations.frameworks.langgraph_live.DotFetchToolMiddleware`.
        """
        from dotfetch.integrations.frameworks.langgraph_live import build_middleware

        return await build_middleware(
            self._fetcher,
            **self._selection_kwargs(limit, score_threshold, namespaces, required, always_include),
            error_mode=self._mode(error_mode),
            error_formatter=self._error_formatter,
            sticky=sticky,
            max_offered=max_offered,
            query_from_results=query_from_results,
            framework=self._framework_name,
        )

    def _bound_select(self, **select_kwargs: Any) -> Callable[[str], Awaitable[list[Any]]]:
        """The per-run live object: :meth:`select` bound to the selection keywords."""
        return functools.partial(self.select, **select_kwargs)


__all__ = ["DotFetchToolRuntime", "LangChainAdapter", "current_tool_runtime"]
