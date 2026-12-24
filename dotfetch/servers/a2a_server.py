"""
A2A Server implementation for dotfetch.

Exposes dotfetch as an A2A agent with tool discovery and execution skills.
"""

from __future__ import annotations

import json
import logging
import urllib.parse
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from dotfetch.schema.a2a import AgentCard, AgentSkill, TaskResponse
from dotfetch.schema.execution import ToolCall
from dotfetch.servers.guard import bearer_token_matches, host_allowed, remote_error

if TYPE_CHECKING:
    from dotfetch import DotFetch

logger = logging.getLogger(__name__)

#: Largest ``tasks/send`` body accepted. It is parsed in memory.
MAX_REQUEST_BYTES = 10 * 1024 * 1024


def generate_agent_card(
    fetcher: DotFetch, base_url: str, *, requires_auth: bool = False
) -> AgentCard:
    """
    Generate an Agent Card for the DotFetch instance.

    Args:
        fetcher: DotFetch instance
        base_url: Base URL where the A2A server is hosted
        requires_auth: Advertise that tasks need a bearer token.

    Returns:
        Agent card describing dotfetch's capabilities
    """
    return AgentCard(
        name="dotfetch",
        description=(
            f"Intelligent tool routing and execution service with "
            f"{fetcher.tool_count} tools available"
        ),
        url=base_url,
        version="1.0.0",
        skills=[
            AgentSkill(
                id="tool_discovery",
                name="Tool Discovery",
                description=(
                    "Find relevant tools for a given task using semantic search. "
                    "Returns a list of tools with their names, descriptions, and schemas."
                ),
                input_modes=["text"],
                output_modes=["text"],
            ),
            AgentSkill(
                id="tool_execution",
                name="Tool Execution",
                description=(
                    "Execute a registered tool by name with provided arguments. "
                    "Supports retries, timeouts, and circuit breakers."
                ),
                input_modes=["text"],
                output_modes=["text"],
            ),
        ],
        authentication={"schemes": ["bearer"]} if requires_auth else None,
        provider={
            "organization": "dotfetch",
            "url": "https://github.com/CodeHalwell/dotfetch",
        },
    )


def _invalid_params(request_id: Any, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "error": {"code": -32602, "message": message}, "id": request_id}


def _first_text(messages: Any) -> str:
    """The first non-empty text part in ``messages``; ``ValueError`` on a malformed shape."""
    if not isinstance(messages, list):
        raise ValueError("'messages' must be a list")
    for message in messages:
        parts = message.get("parts", []) if isinstance(message, dict) else None
        if not isinstance(parts, list):
            raise ValueError("each message must be an object with a 'parts' list")
        for part in parts:
            if not isinstance(part, dict):
                raise ValueError("each part must be an object")
            text = part.get("text")
            if part.get("type") == "text" and isinstance(text, str) and text:
                return text
    raise ValueError("no text part found; expected at least one message with a text part")


def create_a2a_server(
    fetcher: DotFetch,
    base_url: str = "http://localhost:8080",
    *,
    auth_token: str | None = None,
    allowed_hosts: Sequence[str] | None = None,
) -> Any:
    """
    Create a FastAPI application serving the A2A protocol.

    The ``tool_execution`` skill runs any registered tool by name. This app
    is therefore only as private as you make it: set ``auth_token``, or mount
    it behind something that authenticates callers.

    Args:
        fetcher: DotFetch instance to expose
        base_url: Base URL for the server
        auth_token: When set, ``POST /tasks/send`` must carry
            ``Authorization: Bearer <auth_token>``. The agent card stays
            public so the agent can be discovered.
        allowed_hosts: ``Host`` header values to accept (``"name:port"`` or
            ``"name:*"``). When set, a request for any other host is refused,
            as is a browser request whose ``Origin`` is another host -- the
            two checks that stop DNS rebinding and cross-site requests.
            :meth:`DotFetch.serve_a2a` fills this in for a loopback bind.

    Returns:
        FastAPI application instance

    Raises:
        ImportError: If FastAPI is not installed
    """
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import JSONResponse
    except ImportError as e:
        raise ImportError(
            "FastAPI is required for A2A server. Install with: pip install fastapi uvicorn (or uv add fastapi uvicorn)"
        ) from e

    app = FastAPI(
        title="dotfetch A2A Server",
        description="Agent-to-Agent protocol server for dotfetch",
        version="1.0.0",
        # The agent card is the public description. FastAPI's own pages are
        # served by GET, which the token below does not cover.
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    # Generate agent card
    agent_card = generate_agent_card(fetcher, base_url, requires_auth=bool(auth_token))
    hosts = list(allowed_hosts) if allowed_hosts else None

    @app.middleware("http")
    async def guard(request: Any, call_next: Any) -> Any:
        """Refuse requests this server should not act on, before any handler.

        A middleware rather than per-route checks so that nothing added
        later is reachable around it.
        """
        headers = request.headers
        if hosts is not None:
            if not host_allowed(headers.get("host"), hosts):
                return JSONResponse({"detail": "Invalid Host header"}, status_code=421)
            origin = headers.get("origin")
            if origin and not host_allowed(urllib.parse.urlsplit(origin).netloc, hosts):
                return JSONResponse({"detail": "Origin not allowed"}, status_code=403)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            # JSON only, whatever the installed FastAPI does with other
            # bodies: a web page can send text/plain (or no content type at
            # all) cross-site without a preflight, and FastAPI releases
            # before strict content-type checking parsed the latter as JSON.
            content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if content_type != "application/json":
                return JSONResponse(
                    {"detail": "Content-Type must be application/json"}, status_code=415
                )
            declared = headers.get("content-length", "")
            if not declared.isdigit():
                return JSONResponse({"detail": "Content-Length required"}, status_code=411)
            if int(declared) > MAX_REQUEST_BYTES:
                return JSONResponse({"detail": "Request too large"}, status_code=413)
            if auth_token:
                if not bearer_token_matches(headers.get("authorization"), auth_token or ""):
                    return JSONResponse(
                        {"detail": "Missing or invalid bearer token"},
                        status_code=401,
                        headers={"WWW-Authenticate": "Bearer"},
                    )
        return await call_next(request)

    @app.get("/.well-known/agent.json")
    async def get_agent_card() -> dict[str, Any]:
        """Serve the Agent Card."""
        return agent_card.model_dump()

    @app.post("/tasks/send")
    async def send_task(request: dict[str, Any]) -> dict[str, Any]:
        """Handle a JSON-RPC 2.0 ``tasks/send`` request."""
        request_id = request.get("id")
        if request.get("jsonrpc") != "2.0":
            raise HTTPException(status_code=400, detail="Invalid JSON-RPC version")
        if request.get("method") != "tasks/send":
            raise HTTPException(status_code=400, detail="Invalid method")

        params = request.get("params")
        if not isinstance(params, dict):
            return _invalid_params(request_id, "'params' must be an object")
        skill_id = params.get("skill_id")
        if not skill_id:
            return _invalid_params(request_id, "Missing skill_id")
        try:
            query_text = _first_text(params.get("messages", []))
        except ValueError as exc:
            return _invalid_params(request_id, str(exc))

        try:
            if skill_id == "tool_discovery":
                result = await handle_tool_discovery(fetcher, query_text)
            elif skill_id == "tool_execution":
                result = await handle_tool_execution(fetcher, query_text)
            else:
                raise HTTPException(status_code=404, detail=f"Unknown skill: {skill_id}")
        except HTTPException:
            raise
        except Exception as e:
            # Logged, not returned: the text of an unexpected exception is
            # about this process, and the caller may be anyone.
            logger.error(f"Error handling A2A task: {e}", exc_info=True)
            return {
                "jsonrpc": "2.0",
                "error": {"code": -32603, "message": "Internal error"},
                "id": request_id,
            }

        # A failed execution is a completed task whose status says so; the
        # inner status and error travel up into the envelope.
        response = TaskResponse(
            status=result.get("status", "success"), result=result, error=result.get("error")
        )
        return {"jsonrpc": "2.0", "result": response.model_dump(), "id": request_id}

    return app


async def handle_tool_discovery(fetcher: DotFetch, query: str) -> dict[str, Any]:
    """Semantic search for tools relevant to ``query``, as OpenAI-style schemas."""
    tools = await fetcher.retrieve_tools(query, limit=5)
    return {"query": query, "tools_found": len(tools), "tools": tools}


async def handle_tool_execution(fetcher: DotFetch, query: str) -> dict[str, Any]:
    """
    Handle tool_execution skill.

    Args:
        fetcher: DotFetch instance
        query: JSON text carrying ``tool_name`` and ``arguments``

    Returns:
        Dictionary with execution result
    """
    try:
        data = json.loads(query)

        if not isinstance(data, dict):
            raise ValueError("Input must be a JSON object")

        tool_name = data.get("tool_name") or data.get("name")
        if not tool_name:
            raise ValueError("Missing 'tool_name' in JSON input")

        arguments = data.get("arguments", {})
        if not isinstance(arguments, dict):
            raise ValueError("'arguments' must be a JSON object")

        result = await fetcher.execute(ToolCall(tool_name=tool_name, arguments=arguments))

        return {
            "status": result.status.value,
            "result": result.result,
            "error": remote_error(result),
            "tool_name": result.tool_name,
            "latency_ms": result.latency_ms,
        }

    except json.JSONDecodeError:
        return {
            "status": "error",
            "error": "Invalid input format. Expected JSON object with 'tool_name' and 'arguments'.",
            "message": (
                "Tool execution via A2A requires structured JSON input. "
                "Format: {\"tool_name\": \"name\", \"arguments\": {\"arg1\": \"value1\"}}"
            ),
            "query": query,
        }
    except ValueError as e:
        return {
            "status": "error",
            "error": str(e),
            "query": query,
        }
