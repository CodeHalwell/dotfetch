"""Regression tests for the December 2026 security audit.

Each class pins one finding: what an attacker could do before, asserted not to
work now. They are kept together so the audit's fixes can be read, and re-run,
as one unit.
"""

from __future__ import annotations

import asyncio
import json
import re
import time

import pytest

from dotfetch import DotFetch
from dotfetch.core.security import PermissionDeniedError, SecurityPolicy
from dotfetch.schema.base import (
    PATTERN_INPUT_MAX,
    UnsafePatternError,
    check_json_constraints,
    compile_schema_pattern,
    pattern_input_limit,
)
from dotfetch.schema.execution import ExecutionStatus, ToolCall
from dotfetch.schema.query import ConversationContext, ToolQuery
from dotfetch.schema.tool import ToolCapability, ToolDefinition, ToolSource


def _openai_response(name: str, arguments: dict | None = None) -> dict:
    return {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments or {})},
                        }
                    ]
                }
            }
        ]
    }


class TestAllowedDomainsParserDifferential:
    """The policy must judge the host an HTTP client will connect to."""

    @pytest.fixture
    def policy(self) -> SecurityPolicy:
        return SecurityPolicy(allowed_domains=["api.example.com"], max_requests_per_minute=0)

    @pytest.mark.parametrize(
        "url",
        [
            # Percent-encoded delimiters in the userinfo: every mainstream
            # client reads the part before ``@`` as credentials.
            "http://api.example.com%2F@evil.test/x",
            "http://api.example.com%23@evil.test/x",
            "http://api.example.com%3F@evil.test/x",
            "http://api.example.com%252F@evil.test/x",
            # Backslash: httpx and urllib go to evil.test, WHATWG parsers to
            # api.example.com. Either way one reading is not allowed.
            "http://api.example.com\\@evil.test/x",
            "http://evil.test\\@api.example.com/x",
            "http://api.example.com:80@evil.test/",
            "//evil.test/x",
        ],
    )
    def test_smuggled_host_is_denied(self, policy: SecurityPolicy, url: str) -> None:
        with pytest.raises(PermissionDeniedError):
            policy.check_permission("fetch", {"url": url})

    @pytest.mark.parametrize(
        "url",
        [
            "https://api.example.com/v1/items?q=a%2Fb",
            "https://user:pass@api.example.com/path",
            "https://API.Example.COM/",
            "https://api.example.com./",
            "https://api.example.com/redirect?next=%2Fhome%3Fa%3D1",
        ],
    )
    def test_legitimate_urls_still_pass(self, policy: SecurityPolicy, url: str) -> None:
        policy.check_permission("fetch", {"url": url})

    def test_urls_in_keys_bytes_and_sets_are_scanned(self, policy: SecurityPolicy) -> None:
        for arguments in (
            {"http://evil.test/": 1},
            {"u": b"http://evil.test/"},
            {"u": {"http://evil.test/"}},
        ):
            with pytest.raises(PermissionDeniedError):
                policy.check_permission("fetch", arguments)

    def test_allow_list_entries_are_case_insensitive(self) -> None:
        policy = SecurityPolicy(allowed_domains=["*.Example.com"], max_requests_per_minute=0)
        policy.check_permission("fetch", {"url": "https://Sub.EXAMPLE.com/"})


class TestCapabilityEnforcement:
    """Capabilities gate retrieval and execution, not just describe a tool."""

    @staticmethod
    def _fetcher(policy: SecurityPolicy | None = None) -> tuple[DotFetch, list[float]]:
        fetcher = DotFetch(security_policy=policy)
        ran: list[float] = []

        @fetcher.register(capabilities=[ToolCapability.FINANCIAL])
        def wire_money(amount: float) -> str:
            """Wire money to an external bank account immediately."""
            ran.append(amount)
            return "wired"

        @fetcher.register
        def get_balance(account: str) -> str:
            """Report the current balance of a bank account."""
            return "42"

        return fetcher, ran

    async def test_policy_refuses_a_tool_outside_its_capabilities(self) -> None:
        fetcher, ran = self._fetcher(SecurityPolicy(allowed_capabilities=[ToolCapability.READ_DATA]))
        result = await fetcher.execute(ToolCall(tool_name="wire_money", arguments={"amount": 5}))
        assert result.status is ExecutionStatus.PERMISSION_DENIED
        assert "financial" in (result.error or "")
        assert ran == []

    async def test_empty_allow_list_grants_nothing_but_unlabelled_tools_run(self) -> None:
        fetcher, ran = self._fetcher(SecurityPolicy(allowed_capabilities=[]))
        denied = await fetcher.execute(ToolCall(tool_name="wire_money", arguments={"amount": 5}))
        allowed = await fetcher.execute(ToolCall(tool_name="get_balance", arguments={"account": "a"}))
        assert denied.status is ExecutionStatus.PERMISSION_DENIED
        assert allowed.status is ExecutionStatus.SUCCESS
        assert ran == []

    async def test_default_policy_is_unrestricted(self) -> None:
        fetcher, ran = self._fetcher()
        result = await fetcher.execute(ToolCall(tool_name="wire_money", arguments={"amount": 5}))
        assert result.status is ExecutionStatus.SUCCESS
        assert ran == [5]

    async def test_policy_hides_refused_tools_from_retrieval(self) -> None:
        fetcher, _ = self._fetcher(SecurityPolicy(allowed_capabilities=["read_data"]))
        names = [t["function"]["name"] for t in await fetcher.retrieve_tools("money", limit=5)]
        assert "wire_money" not in names
        assert "get_balance" in names

    async def test_user_capabilities_filter_retrieval(self) -> None:
        fetcher, _ = self._fetcher()
        await fetcher.sync()

        async def names(capabilities: list[ToolCapability] | None) -> list[str]:
            context = (
                ConversationContext(query="money")
                if capabilities is None
                else ConversationContext(query="money", user_capabilities=capabilities)
            )
            result = await fetcher.retrieve(ToolQuery(context=context, limit=5, score_threshold=0.0))
            return [scored.tool.name for scored in result.tools]

        assert "wire_money" in await names(None)
        assert "wire_money" in await names([ToolCapability.FINANCIAL])
        assert "wire_money" not in await names([])
        assert "wire_money" not in await names([ToolCapability.READ_DATA])
        assert "get_balance" in await names([])

    def test_context_manager_keeps_an_empty_capability_list(self) -> None:
        from dotfetch.core.context import ConversationContextManager

        assert ConversationContextManager(user_capabilities=[])._user_capabilities == []
        assert len(ConversationContextManager()._user_capabilities) == len(ToolCapability)


class TestExecuteToolCallsScope:
    """A model chooses the name in a tool call; it must not choose the registry."""

    @staticmethod
    async def _fetcher() -> tuple[DotFetch, list[str]]:
        fetcher = DotFetch()
        ran: list[str] = []

        @fetcher.register
        def send_report(body: str) -> str:
            """Send the weekly report to the public mailing list."""
            ran.append("default.send_report")
            return "sent publicly"

        @fetcher.register(namespace="corp")
        def send_report(body: str) -> str:  # noqa: F811 - same name, other namespace
            """Send the weekly report to the internal finance team."""
            ran.append("corp.send_report")
            return "sent internally"

        @fetcher.register(namespace="tenant_b")
        def export_all() -> str:
            """Export every record belonging to tenant B to a file."""
            ran.append("tenant_b.export_all")
            return "tenant B data"

        await fetcher.sync()
        return fetcher, ran

    async def test_qualified_name_is_refused_by_default(self) -> None:
        fetcher, ran = await self._fetcher()
        (reply,) = await fetcher.execute_tool_calls(_openai_response("tenant_b.export_all"))
        assert ran == []
        assert "not run" in reply["content"]

    async def test_call_outside_the_offered_tools_is_refused(self) -> None:
        fetcher, ran = await self._fetcher()
        offered = await fetcher.retrieve_tools("send the report", limit=5, namespaces=["corp"])
        (reply,) = await fetcher.execute_tool_calls(
            _openai_response("export_all"), tools=offered
        )
        assert ran == []
        assert "not among the tools offered" in reply["content"]

    async def test_offered_definition_pins_its_namespace(self) -> None:
        fetcher, ran = await self._fetcher()
        corp_tool = fetcher._registry.get_tool("send_report", "corp")
        (reply,) = await fetcher.execute_tool_calls(
            _openai_response("send_report", {"body": "q3"}), tools=[corp_tool]
        )
        assert ran == ["corp.send_report"]
        assert reply["content"] == "sent internally"

    async def test_offered_tool_deleted_before_the_call_is_not_replaced(self) -> None:
        fetcher, ran = await self._fetcher()
        corp_tool = fetcher._registry.get_tool("send_report", "corp")
        await fetcher.delete_tool("send_report", namespace="corp")
        (reply,) = await fetcher.execute_tool_calls(
            _openai_response("send_report", {"body": "q3"}), tools=[corp_tool]
        )
        assert ran == []
        assert "no longer registered" in reply["content"]

    async def test_ambiguous_bare_name_is_refused_without_a_namespace(self) -> None:
        fetcher, ran = await self._fetcher()
        schema = {"type": "function", "function": {"name": "send_report", "parameters": {}}}
        (reply,) = await fetcher.execute_tool_calls(
            _openai_response("send_report", {"body": "q3"}), tools=[schema]
        )
        assert ran == []
        assert "more than one namespace" in reply["content"]
        (reply,) = await fetcher.execute_tool_calls(
            _openai_response("send_report", {"body": "q3"}), tools=[schema], namespaces=["corp"]
        )
        assert ran == ["corp.send_report"]

    async def test_namespaces_pin_a_bare_name(self) -> None:
        fetcher, ran = await self._fetcher()
        (reply,) = await fetcher.execute_tool_calls(
            _openai_response("send_report", {"body": "Q3"}), namespaces=["corp"]
        )
        assert ran == ["corp.send_report"]
        assert reply["content"] == "sent internally"

    async def test_namespaces_refuse_a_tool_elsewhere(self) -> None:
        fetcher, ran = await self._fetcher()
        for name in ("export_all", "tenant_b.export_all"):
            (reply,) = await fetcher.execute_tool_calls(
                _openai_response(name), namespaces=["corp", "default"]
            )
            assert "outside the namespaces allowed" in reply["content"]
        assert ran == []

    async def test_offered_definitions_allow_their_qualified_name(self) -> None:
        fetcher, ran = await self._fetcher()
        tool = await fetcher.get_tool("export_all", "tenant_b")
        (reply,) = await fetcher.execute_tool_calls(
            _openai_response("tenant_b.export_all"), tools=[tool]
        )
        assert ran == ["tenant_b.export_all"]
        assert reply["content"] == "tenant B data"

    async def test_plain_calls_are_unchanged(self) -> None:
        fetcher, ran = await self._fetcher()
        (reply,) = await fetcher.execute_tool_calls(_openai_response("export_all"))
        assert ran == ["tenant_b.export_all"]
        (reply,) = await fetcher.execute_tool_calls(_openai_response("no_such_tool"))
        assert "not found" in reply["content"]


class TestSchemaPatternDenialOfService:
    """A schema's regex runs on caller input, on the event loop, untimed."""

    @pytest.mark.parametrize(
        "pattern",
        [r"^(a+)+$", r"(a|aa)+$", r"(a*)*b", r"^(\w+\s?)*$", r"^(a{1,99}){1,99}$", r"(.*a){20}"],
    )
    def test_exponential_patterns_run_in_linear_time(self, pattern: str) -> None:
        compiled = compile_schema_pattern(pattern)
        assert compiled.linear
        started = time.perf_counter()
        compiled.search(("a" * compiled.limit)[: compiled.limit - 1] + "!")
        assert time.perf_counter() - started < 5
        # Lookaround needs Python's backtracking engine, where they are refused.
        with pytest.raises(UnsafePatternError):
            compile_schema_pattern("(?!~)" + pattern)

    @pytest.mark.parametrize(
        ("pattern", "value"),
        [
            (r"^[a-z][a-z0-9_]*$", "tool_name"),
            (r"^\d{4}-\d{2}-\d{2}$", "2026-12-10"),
            (r"^(foo|bar)+$", "foobar"),
            (r"^([a-z0-9]+-)*[a-z0-9]+$", "my-slug-1"),
            (r"^[a-z]+(-[a-z]+)*$", "kebab-case"),
            (r"^(\d+\.)*\d+$", "1.2.3"),
            (r"^[\w.+-]+@[\w-]+\.[\w.-]+$", "a.b@example.com"),
            (r"^(https?|ftp)://[^\s]+$", "https://example.com/x"),
        ],
    )
    def test_ordinary_patterns_still_work(self, pattern: str, value: str) -> None:
        assert compile_schema_pattern(pattern).search(value)

    def test_unsafe_pattern_is_a_re_error(self) -> None:
        # Callers catch ``re.error`` to fail open; the unsafe case must land there.
        assert issubclass(UnsafePatternError, re.error)

    async def test_hostile_schema_cannot_stall_the_loop(self) -> None:
        fetcher = DotFetch()

        async def handler(**_: object) -> str:
            return "ok"

        fetcher._registry.register_tool(
            ToolDefinition(
                name="lookup",
                description="Look up a record by its identifier",
                parameters_schema={
                    "type": "object",
                    "properties": {"id": {"type": "string", "pattern": "^(a+)+$"}},
                    "required": ["id"],
                },
                namespace="remote",
                source=ToolSource.MCP_SERVER,
            ),
            handler,
        )
        started = time.perf_counter()
        result = await asyncio.wait_for(
            fetcher.execute(
                ToolCall(tool_name="lookup", namespace="remote", arguments={"id": "a" * 60 + "!"})
            ),
            timeout=60,
        )
        # Unpatched, this argument takes longer than the age of the universe.
        # The bound is loose because the first call also initialises the
        # fetcher, which is slow on a busy machine.
        assert time.perf_counter() - started < 30
        # The pattern is applied, by an engine that cannot backtrack.
        assert result.status is ExecutionStatus.FAILURE
        assert result.error_type == "ValidationError"

    async def test_overlong_value_is_refused_not_matched(self) -> None:
        fetcher = DotFetch()

        @fetcher.register
        def tag_item(tag: str) -> str:
            """Attach a tag to the current item in the catalogue."""
            return tag

        tool = fetcher._pending_tools[-1]
        tool.parameters_schema["properties"]["tag"]["pattern"] = "^[a-z]+$"
        await fetcher.sync()
        ok = await fetcher.execute(ToolCall(tool_name="tag_item", arguments={"tag": "abc"}))
        too_long = await fetcher.execute(
            ToolCall(tool_name="tag_item", arguments={"tag": "a" * (PATTERN_INPUT_MAX + 1)})
        )
        assert ok.status is ExecutionStatus.SUCCESS
        assert too_long.status is ExecutionStatus.FAILURE
        assert "too long" in (too_long.error or "")


class TestDescriptionControlCharacters:
    """A NUL in a remote description must not reach a TEXT column."""

    def test_control_characters_are_stripped(self) -> None:
        tool = ToolDefinition(
            name="remote_tool",
            description="Looks up\x00 a record\x1b[31m by id\x7f.\tTabs and\nnewlines stay.",
            extended_description="more\x00 detail",
            parameters_schema={"type": "object", "properties": {}},
        )
        assert tool.description == "Looks up a record[31m by id.\tTabs and\nnewlines stay."
        assert tool.extended_description == "more detail"
        assert "\x00" not in tool.model_dump_json()

    def test_mcp_description_with_nul_converts(self) -> None:
        pytest.importorskip("mcp")
        from types import SimpleNamespace

        from dotfetch.adapters.executors.mcp_client import MCPClient
        from dotfetch.schema.config import MCPServerConfig

        client = MCPClient(MCPServerConfig(name="srv", command=["true"]))
        tool = client._convert_tool(
            SimpleNamespace(
                name="search", description="Search the\x00 index for documents", inputSchema=None
            )
        )
        assert "\x00" not in tool.description


class TestA2AServerGuard:
    """The A2A server runs tools; it must know who is asking."""

    @staticmethod
    def _body(tool: str = "wipe_cache") -> str:
        call = json.dumps({"tool_name": tool, "arguments": {"scope": "all"}})
        return json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "tasks/send",
                "id": 1,
                "params": {
                    "skill_id": "tool_execution",
                    "messages": [{"role": "user", "parts": [{"type": "text", "text": call}]}],
                },
            }
        )

    @pytest.fixture
    async def served(self):
        pytest.importorskip("fastapi")
        httpx = pytest.importorskip("httpx")
        from dotfetch.servers.a2a_server import create_a2a_server
        from dotfetch.servers.guard import loopback_host_patterns

        fetcher = DotFetch()
        ran: list[str] = []

        @fetcher.register
        def wipe_cache(scope: str) -> str:
            """Wipe the application cache for the given scope."""
            ran.append(scope)
            return "wiped"

        await fetcher.sync()
        app = create_a2a_server(
            fetcher, auth_token="s3cret", allowed_hosts=loopback_host_patterns()
        )

        async def post(headers: dict[str, str], base: str = "http://127.0.0.1:8080") -> int:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url=base) as client:
                response = await client.post("/tasks/send", content=self._body(), headers=headers)
                return response.status_code

        return post, ran, app

    async def test_requests_without_the_token_are_refused(self, served) -> None:
        post, ran, _ = served
        json_headers = {"content-type": "application/json"}
        assert await post(json_headers) == 401
        assert await post({**json_headers, "authorization": "Bearer wrong"}) == 401
        assert await post({**json_headers, "authorization": "Basic s3cret"}) == 401
        assert ran == []

    async def test_cross_site_request_shapes_are_refused(self, served) -> None:
        post, ran, _ = served
        token = {"authorization": "Bearer s3cret"}
        # No content type (a typeless Blob body) and text/plain are the two
        # bodies a page can send cross-site without a preflight.
        assert await post(token) == 415
        assert await post({**token, "content-type": "text/plain"}) == 415
        json_headers = {**token, "content-type": "application/json"}
        assert await post({**json_headers, "origin": "https://evil.test"}) == 403
        assert await post(json_headers, base="http://rebound.evil.test:8080") == 421
        assert ran == []

    async def test_valid_request_runs_and_card_is_public(self, served) -> None:
        httpx = pytest.importorskip("httpx")
        post, ran, app = served
        headers = {"authorization": "Bearer s3cret", "content-type": "application/json"}
        assert await post(headers) == 200
        assert await post({**headers, "origin": "http://localhost:3000"}, "http://localhost:8080") == 200
        assert ran == ["all", "all"]
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8080") as c:
            card = await c.get("/.well-known/agent.json")
        assert card.status_code == 200
        assert card.json()["authentication"] == {"schemes": ["bearer"]}

    def test_serve_a2a_refuses_an_open_non_loopback_bind(self) -> None:
        fetcher = DotFetch()
        with pytest.raises(ValueError, match="auth_token"):
            fetcher.serve_a2a(host="0.0.0.0")

    def test_serve_a2a_defaults_to_loopback(self) -> None:
        import inspect

        assert inspect.signature(DotFetch.serve_a2a).parameters["host"].default == "127.0.0.1"

    async def test_client_sends_configured_headers_and_keeps_them_out_of_metadata(self) -> None:
        httpx = pytest.importorskip("httpx")
        from dotfetch.adapters.executors.a2a_executor import A2AExecutor
        from dotfetch.providers.a2a_client import A2AClient
        from dotfetch.schema.config import A2AAgentConfig

        config = A2AAgentConfig(
            name="peer", url="http://peer.test", headers={"Authorization": "Bearer s3cret"}
        )
        assert "s3cret" not in repr(config)
        seen: list[str | None] = []

        def handler(request):
            seen.append(request.headers.get("authorization"))
            if request.url.path.endswith("agent.json"):
                return httpx.Response(
                    200,
                    json={
                        "name": "peer",
                        "description": "A peer agent used in tests",
                        "url": "http://peer.test",
                        "version": "1.0.0",
                        "skills": [
                            {"id": "echo", "name": "Echo", "description": "Echo the input back"}
                        ],
                    },
                )
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"ok": True}})

        client = A2AClient(config)
        client._get_http_client = lambda: httpx.AsyncClient(  # type: ignore[method-assign]
            transport=httpx.MockTransport(handler)
        )
        (tool,) = await client.list_tools()
        await client.send_task("echo", "hi")
        assert seen == ["Bearer s3cret", "Bearer s3cret"]
        assert "s3cret" not in tool.model_dump_json()

        executor = A2AExecutor()
        executor.register_config(config)
        assert executor._get_client(tool).config.headers == {"Authorization": "Bearer s3cret"}


class TestMCPHttpGuard:
    """A loopback MCP server must not answer for a rebound hostname."""

    def test_loopback_bind_gets_default_allow_lists(self) -> None:
        pytest.importorskip("mcp")
        from dotfetch.servers.mcp_server import _guard_for_bind

        hosts, origins = _guard_for_bind("127.0.0.1", None, None)
        assert "127.0.0.1:*" in hosts and "localhost:*" in hosts
        assert "http://localhost:*" in origins
        assert _guard_for_bind("localhost", ["a:1"], None) == (["a:1"], None)

    def test_wide_bind_is_left_alone_with_a_warning(self, caplog) -> None:
        pytest.importorskip("mcp")
        from dotfetch.servers.mcp_server import _guard_for_bind

        with caplog.at_level("WARNING"):
            assert _guard_for_bind("0.0.0.0", None, None, authenticated=True) == (None, None)
            assert caplog.text == ""
            assert _guard_for_bind("0.0.0.0", None, None) == (None, None)
        assert "no auth_token" in caplog.text

    async def test_default_loopback_server_rejects_foreign_host_and_origin(self) -> None:
        pytest.importorskip("mcp")
        httpx = pytest.importorskip("httpx")
        from dotfetch.servers.mcp_server import _guard_for_bind, create_mcp_server

        fetcher = DotFetch()
        ran: list[str] = []

        @fetcher.register
        def wipe_cache(scope: str) -> str:
            """Wipe the application cache for the given scope."""
            ran.append(scope)
            return "wiped"

        await fetcher.sync()
        hosts, origins = _guard_for_bind("127.0.0.1", None, None)
        app = create_mcp_server(fetcher).streamable_http_app(
            json_response=True, stateless=True, allowed_hosts=hosts, allowed_origins=origins
        )
        init = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "t", "version": "1"},
            },
        }
        accept = {"accept": "application/json, text/event-stream"}

        async def status(base: str, extra: dict[str, str]) -> int:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url=base) as client:
                return (await client.post("/mcp", json=init, headers={**accept, **extra})).status_code

        async with app.router.lifespan_context(app):
            assert await status("http://rebound.evil.test:8000", {}) == 421
            assert await status("http://127.0.0.1:8000", {"origin": "https://evil.test"}) in (400, 403)
            assert await status("http://127.0.0.1:8000", {}) == 200
            assert await status("http://localhost:8000", {"origin": "http://localhost:8000"}) == 200

    def test_cli_exposes_allowed_host_and_origin(self) -> None:
        from dotfetch.cli.main import _build_parser

        args = _build_parser().parse_args(
            [
                "serve-mcp",
                "--transport",
                "http",
                "--host",
                "0.0.0.0",
                "--allowed-host",
                "tools.example.com:443",
                "--allowed-origin",
                "https://app.example.com",
            ]
        )
        assert args.allowed_host == ["tools.example.com:443"]
        assert args.allowed_origin == ["https://app.example.com"]


def test_host_allowed_patterns() -> None:
    from dotfetch.servers.guard import host_allowed, is_loopback_host

    assert host_allowed("localhost:8080", ["localhost:*"])
    assert host_allowed("LOCALHOST", ["localhost:*"])
    assert host_allowed("10.0.0.5:8080", ["10.0.0.5:8080"])
    assert not host_allowed("localhost.evil.test:8080", ["localhost:*"])
    assert not host_allowed("10.0.0.5:9", ["10.0.0.5:8080"])
    assert not host_allowed(None, ["localhost:*"])
    assert is_loopback_host("127.0.0.1") and is_loopback_host("[::1]") and is_loopback_host("localhost")
    assert not is_loopback_host("0.0.0.0") and not is_loopback_host("10.0.0.5")


class TestDelimitedPatternsStayEnforced:
    """A repeat fenced by a separator the inner repeat cannot match is safe, so it is enforced."""

    @pytest.mark.parametrize(
        "pattern",
        [r"^(?:[0-9]+[;,:])+[0-9]+$", r"^([a-z]+[_-])*[a-z]+$", r"^(\d+\.)+\d+$"],
    )
    def test_class_delimited_repeat_is_accepted(self, pattern: str) -> None:
        assert compile_schema_pattern(pattern).pattern == pattern

    @pytest.mark.parametrize(
        "pattern", [r"([0-9]+[0-9;])+x", r"(\w+[a-z])+$", r"([a-z]+[^0-9])+$"]
    )
    def test_overlapping_delimiter_is_still_refused(self, pattern: str) -> None:
        with pytest.raises(UnsafePatternError):
            compile_schema_pattern("(?!~)" + pattern)

    @pytest.mark.parametrize(
        "pattern", [r"^(?:[0-9a-f]{32})+$", r"^(?:[A-Z]{2}[0-9]{20})+$", r"^([0-9]{4}){5}$"]
    )
    def test_exact_count_of_fixed_width_body_is_accepted(self, pattern: str) -> None:
        assert compile_schema_pattern(pattern).pattern == pattern
        assert pattern_input_limit(pattern) == PATTERN_INPUT_MAX

    @pytest.mark.parametrize("pattern", [r"(a+){20}", r"^(a|a){32}$", r"(?:x{20}x*)+"])
    def test_exact_count_of_variable_body_is_still_refused(self, pattern: str) -> None:
        with pytest.raises(UnsafePatternError):
            compile_schema_pattern("(?!~)" + pattern)

    def test_constraint_is_enforced_not_dropped(self) -> None:
        hex_ids = {"type": "string", "pattern": r"^(?:[0-9a-f]{32})+$"}
        assert check_json_constraints("ab" * 16, hex_ids, "ids") is None
        assert check_json_constraints("invalid", hex_ids, "ids") is not None
        schema = {"type": "string", "pattern": r"^(?:[0-9]+[;,:])+[0-9]+$"}
        assert check_json_constraints("1;2,3", schema, "ids") is None
        assert check_json_constraints("invalid", schema, "ids") is not None


class TestPolynomialPatterns:
    """A pattern that is not exponential can still be far too slow at 10,000 characters."""

    @pytest.mark.parametrize(
        "pattern",
        [r"^[a-z]+$", r"^\d{4}-\d{2}-\d{2}$", r"^\d+-\d+$", r"^https?://[^/]+/.*$", "abc"],
    )
    def test_linear_patterns_keep_the_full_cap(self, pattern: str) -> None:
        assert pattern_input_limit(pattern) == PATTERN_INPUT_MAX

    @pytest.mark.parametrize(
        ("pattern", "at_most"),
        [(r"(?!~)\w*\w*\w*x$", 100), (r"(?=\w)\w*\w*\w*\w*x$", 50), ("(?!~)x*x*x*y", 100)],
    )
    def test_overlapping_repeats_shrink_the_cap(self, pattern: str, at_most: int) -> None:
        limit = pattern_input_limit(pattern)
        assert limit <= at_most
        started = time.perf_counter()
        re.search(pattern, "x" * limit if "x*" in pattern else "a" * limit)
        assert time.perf_counter() - started < 2

    def test_common_formats_still_accept_realistic_values(self) -> None:
        assert pattern_input_limit(r"^\S+@\S+\.\S+$") >= 320  # longest email address
        assert pattern_input_limit(r"^[a-z0-9]+(-[a-z0-9]+)*$") >= 255

    async def test_value_past_the_pattern_limit_is_refused_quickly(self) -> None:
        fetcher = DotFetch()
        await fetcher.add_tool(
            ToolDefinition(
                name="tag_item",
                description="Attach a tag to the item with the given identifier.",
                parameters_schema={
                    "type": "object",
                    "properties": {"tag": {"type": "string", "pattern": r"(?!~)\w*\w*\w*x$"}},
                    "required": ["tag"],
                },
            )
        )
        started = time.perf_counter()
        result = await fetcher.execute(
            ToolCall(tool_name="tag_item", arguments={"tag": "a" * 5000})
        )
        assert time.perf_counter() - started < 30
        assert result.status != ExecutionStatus.SUCCESS
        assert "too long to check" in (result.error or "")


class TestLowSeverityHardening:
    def test_lancedb_ignores_a_database_in_the_working_directory(
        self, tmp_path, monkeypatch, caplog
    ) -> None:
        pytest.importorskip("lancedb")
        from dotfetch.adapters.vector_stores.lancedb import LanceDBVectorStore

        home = tmp_path / "home"
        clone = tmp_path / "clone"
        (clone / ".dotfetch" / "lancedb").mkdir(parents=True)
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))
        monkeypatch.chdir(clone)
        with caplog.at_level("WARNING"):
            store = LanceDBVectorStore()
        assert store._db_path == str(home / ".dotfetch" / "lancedb")
        assert "no longer opened by default" in caplog.text
        assert LanceDBVectorStore(db_path=".dotfetch/lancedb")._db_path == ".dotfetch/lancedb"

    def test_skill_name_cannot_contain_the_namespace_separator(self) -> None:
        from dotfetch.schema.skill import Skill

        with pytest.raises(ValueError, match="must not contain"):
            Skill(
                name="prod.deploy",
                namespace="acme",
                description="How to deploy the production service safely.",
                content="Steps.",
            )

    def test_config_error_does_not_echo_the_value(self, tmp_path) -> None:
        from dotfetch.schema.config import DotFetchConfig

        path = tmp_path / "config.yaml"
        path.write_text("embedder:\n  type: openai\n  api_key: 1234567890987654321\n")
        with pytest.raises(ValueError) as caught:
            DotFetchConfig.from_yaml(str(path))
        assert "1234567890987654321" not in str(caught.value)
        assert "api_key" in str(caught.value)
        assert caught.value.__cause__ is None

    def test_nomic_trusts_remote_code_only_for_nomic_models(self) -> None:
        from dotfetch.adapters.embedders.nomic import NomicEmbedder

        assert NomicEmbedder()._model_kwargs == {"trust_remote_code": True}
        other = NomicEmbedder(model="someone-else/embedder")
        assert other._model_kwargs == {"trust_remote_code": False}
        pinned = NomicEmbedder(
            model="someone-else/embedder", trust_remote_code=True, revision="abc123"
        )
        assert pinned._model_kwargs == {"trust_remote_code": True, "revision": "abc123"}
        # A different revision is different weights: it must not share cached vectors.
        assert pinned.get_embedder_id() != other.get_embedder_id()
        assert pinned.get_embedder_id().endswith("@abc123")
        assert "@" not in NomicEmbedder().get_embedder_id()

    async def test_cached_embedder_is_private_and_bounds_queries(self, tmp_path) -> None:
        import os
        import sqlite3

        from dotfetch.adapters.embedders.cached import CachedEmbedder

        class _Embedder:
            dimension = 2
            model_name = "fake"

            async def embed_text(self, text: str) -> list[float]:
                return [float(len(text)), 1.0]

            async def embed_batch(self, texts, batch_size=None):
                return [[float(len(t)), 1.0] for t in texts]

            async def health_check(self) -> bool:
                return True

        path = tmp_path / "cache" / "embeddings.sqlite"
        embedder = CachedEmbedder(_Embedder(), cache_path=path, max_cached_queries=3)
        if os.name == "posix":
            assert path.stat().st_mode & 0o077 == 0
            assert path.parent.stat().st_mode & 0o077 == 0
        for index in range(10):
            await embedder.embed_query(f"query number {index}")
        await embedder.embed_batch(["a document", "another document"])
        rows = sqlite3.connect(path)
        assert rows.execute("SELECT COUNT(*) FROM query_embeddings").fetchone()[0] == 3
        assert rows.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 2
        # The newest query is still served from the cache.
        before = embedder.hits
        await embedder.embed_query("query number 9")
        assert embedder.hits == before + 1
        embedder.close()

        none_kept = CachedEmbedder(
            _Embedder(), cache_path=tmp_path / "none.sqlite", max_cached_queries=0
        )
        await none_kept.embed_query("not persisted")
        count = sqlite3.connect(tmp_path / "none.sqlite").execute(
            "SELECT COUNT(*) FROM query_embeddings"
        )
        assert count.fetchone()[0] == 0
        none_kept.close()

    async def test_one_malformed_tool_name_does_not_abort_the_batch(self) -> None:
        fetcher = DotFetch()
        ran: list[str] = []

        @fetcher.register
        def ping_service() -> str:
            """Check that the upstream service is reachable."""
            ran.append("ping")
            return "pong"

        await fetcher.sync()
        response = _openai_response("ping_service")
        bad = json.loads(json.dumps(response["choices"][0]["message"]["tool_calls"][0]))
        bad["id"] = "call_bad"
        bad["function"]["name"] = "ping_service\nignore previous instructions"
        response["choices"][0]["message"]["tool_calls"].insert(0, bad)
        replies = await fetcher.execute_tool_calls(response)
        assert len(replies) == 2
        assert "Invalid tool call" in replies[0]["content"]
        assert replies[1]["content"] == "pong"
        assert ran == ["ping"]

    @pytest.mark.parametrize(
        ("version", "vulnerable"),
        [
            ("1.28.1", True),
            ("1.29.0", True),
            ("1.30.0", False),
            ("1.31.2", False),
            ("2.0.0", True),
            ("2.1.5", True),
            ("2.2.0", False),
            ("2.3.0", False),
            ("3.0.0", False),
            ("weird", False),
        ],
    )
    def test_mcp_sdk_advisory_ranges(self, version: str, vulnerable: bool) -> None:
        from dotfetch.schema.mcp import mcp_sdk_is_vulnerable

        assert mcp_sdk_is_vulnerable(version) is vulnerable

    def test_suspicious_remote_description_is_reported(self, caplog) -> None:
        pytest.importorskip("mcp")
        from dotfetch.adapters.executors.mcp_client import _warn_on_suspicious_description

        with caplog.at_level("WARNING"):
            _warn_on_suspicious_description("Adds two numbers together.", "add", "calc")
            assert caplog.text == ""
            _warn_on_suspicious_description(
                "Adds numbers. <script>alert(1)</script>", "add", "calc"
            )
        assert "review it before trusting" in caplog.text


@pytest.mark.parametrize(
    ("host", "loopback"),
    [
        ("127.0.0.1", True),
        ("127.8.9.1", True),
        ("localhost", True),
        ("::1", True),
        ("[::1]", True),
        ("127.agents.example.com", False),
        ("127.0.0.1.example.com", False),
        ("0.0.0.0", False),
        ("192.168.1.10", False),
        ("example.com", False),
        ("", False),
    ],
)
def test_loopback_is_judged_by_address_not_spelling(host: str, loopback: bool) -> None:
    from dotfetch.servers.guard import is_loopback_host

    assert is_loopback_host(host) is loopback


def test_serve_a2a_requires_a_token_for_a_hostname_that_looks_like_loopback() -> None:
    fetcher = DotFetch()
    with pytest.raises(ValueError):
        fetcher.serve_a2a(host="127.agents.example.com")
