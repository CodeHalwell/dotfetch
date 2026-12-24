"""Regression tests: what the bundled servers expose, and approvals inside agent frameworks."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from dotfetch import DotFetch, ToolDefinition
from dotfetch.core.security import SecurityPolicy

TOKEN = "s3cret-token"


@pytest.fixture
def served() -> DotFetch:
    """Two weather tools, and one that remote clients should not reach."""
    fetcher = DotFetch()

    @fetcher.register(namespace="weather")
    def get_forecast(city: str) -> str:
        """Get the weather forecast for a city."""
        return f"sunny in {city}"

    @fetcher.register(namespace="weather")
    def get_warnings(city: str) -> str:
        """Get the severe weather warnings for a city."""
        return "none"

    @fetcher.register
    def wipe_weather_cache() -> str:
        """Wipe the weather forecast cache for every city."""
        return "wiped"

    @fetcher.register
    def delete_city(city: str) -> str:
        """Delete a city and its weather history."""
        return "deleted"

    return fetcher


class TestMCPServerAllowList:
    @pytest.mark.asyncio
    async def test_dynamic_mode_finds_and_runs_only_what_is_allowed(self, served: DotFetch) -> None:
        pytest.importorskip("mcp")
        from dotfetch.servers.mcp_server import create_mcp_server

        server = create_mcp_server(served, allow=["weather.*"])
        found = await server._call_tool("find_relevant_tools", {"query": "weather", "limit": 10})
        text = "\n".join(getattr(block, "text", str(block)) for block in found)
        assert "weather.get_forecast" in text and "weather.get_warnings" in text
        assert "wipe_weather_cache" not in text

        ran = await server._call_tool(
            "execute_tool", {"tool_name": "weather.get_forecast", "arguments": {"city": "York"}}
        )
        assert "sunny in York" in str(ran)
        for name in ("wipe_weather_cache", "default.wipe_weather_cache", "nonexistent"):
            with pytest.raises(RuntimeError, match="not found"):
                await server._call_tool("execute_tool", {"tool_name": name, "arguments": {}})
            with pytest.raises(RuntimeError, match="not found"):
                await server._call_tool(name, {})

    @pytest.mark.asyncio
    async def test_an_allowed_tool_is_found_behind_many_that_are_not(self) -> None:
        pytest.importorskip("mcp")
        from dotfetch.adapters.embedders.simple import SimpleEmbedder
        from dotfetch.servers.mcp_server import create_mcp_server

        fetcher = DotFetch(embedder=SimpleEmbedder())
        schema = {"type": "object", "properties": {}}
        for index in range(120):
            await fetcher.add_tool(
                ToolDefinition(
                    name=f"warning_{index}",
                    description="Severe weather warnings.",
                    parameters_schema=schema,
                ),
                handler=lambda: "no",
            )
        await fetcher.add_tool(
            ToolDefinition(
                name="get_tides",
                description="Tide times for a harbour, with weather notes for sailors.",
                parameters_schema=schema,
            ),
            handler=lambda: "high at noon",
        )
        server = create_mcp_server(fetcher, allow=["get_tides"])
        query = {"query": "severe weather warnings", "limit": 3}
        found = await server._call_tool("find_relevant_tools", query)
        assert "get_tides" in str(found) and "warning_" not in str(found)
        none = await create_mcp_server(fetcher, allow=["absent"])._call_tool(
            "find_relevant_tools", query
        )
        assert "No tools matched" in str(none)

    @pytest.mark.asyncio
    async def test_static_and_hybrid_modes_list_only_what_is_allowed(
        self, served: DotFetch
    ) -> None:
        pytest.importorskip("mcp")
        from dotfetch.servers.mcp_server import create_mcp_server

        static = create_mcp_server(served, mode="static", allow=["weather.get_forecast"])
        assert [tool.name for tool in await static._list_tools()] == ["get_forecast"]
        hybrid = create_mcp_server(
            served, mode="hybrid", expose=["wipe_weather_cache"], allow=["weather.*"]
        )
        assert "wipe_weather_cache" not in [tool.name for tool in await hybrid._list_tools()]
        nothing = create_mcp_server(served, allow=[])
        found = await nothing._call_tool("find_relevant_tools", {"query": "weather"})
        assert "No tools matched" in str(found)

    @pytest.mark.asyncio
    async def test_a_bare_name_means_the_default_namespace(self, served: DotFetch) -> None:
        pytest.importorskip("mcp")
        from dotfetch.servers.mcp_server import create_mcp_server

        server = create_mcp_server(served, allow=["get_forecast", "wipe_weather_cache"])
        with pytest.raises(RuntimeError, match="not found"):
            await server._call_tool("get_forecast", {"city": "York"})
        assert "wiped" in str(await server._call_tool("wipe_weather_cache", {}))

    @pytest.mark.asyncio
    async def test_a_held_call_does_not_tell_the_client_how_to_skip_approval(
        self, served: DotFetch
    ) -> None:
        pytest.importorskip("mcp")
        from dotfetch.servers.mcp_server import create_mcp_server

        with pytest.raises(RuntimeError, match="approval") as raised:
            await create_mcp_server(served)._call_tool("delete_city", {"city": "York"})
        assert "require_confirmation" not in str(raised.value)


class TestMCPServerToken:
    @pytest.mark.parametrize("transport", ["streamable_http", "sse"])
    @pytest.mark.parametrize(
        "header", [None, "Bearer wrong", f"Basic {TOKEN}", TOKEN, "Bearer ", "Bearer t\xf6ken"]
    )
    def test_requests_without_the_token_are_refused(
        self, served: DotFetch, transport: str, header: str | None
    ) -> None:
        pytest.importorskip("mcp")
        from starlette.testclient import TestClient

        from dotfetch.servers.mcp_server import create_mcp_server

        server = create_mcp_server(served)
        app = getattr(server, f"{'sse' if transport == 'sse' else transport}_app")(auth_token=TOKEN)
        headers = {} if header is None else {"Authorization": header.encode("latin-1")}
        with TestClient(app) as client:
            for method, path in (("GET", "/sse"), ("POST", "/messages/"), ("POST", "/mcp")):
                response = client.request(method, path, headers=headers)
                assert response.status_code == 401
                assert response.headers["www-authenticate"] == "Bearer"

    def test_the_token_lets_a_client_in(self, served: DotFetch) -> None:
        pytest.importorskip("mcp")
        from starlette.testclient import TestClient

        from dotfetch.servers.mcp_server import create_mcp_server

        app = create_mcp_server(served).streamable_http_app(
            json_response=True, stateless=True, auth_token=TOKEN
        )
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1"},
            },
        }
        with TestClient(app) as client:
            response = client.post(
                "/mcp",
                json=request,
                headers={
                    "Authorization": f"Bearer {TOKEN}",
                    "Accept": "application/json, text/event-stream",
                },
            )
        assert response.status_code == 200
        assert response.json()["result"]["serverInfo"]["name"] == "dotfetch"


class TestServeMCPCommand:
    def test_token_file_and_allow_list_reach_the_server(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        pytest.importorskip("mcp")
        from dotfetch.cli.main import main

        seen: dict[str, Any] = {}

        async def serve_mcp(self: DotFetch, **options: Any) -> None:
            seen.update(options)

        monkeypatch.setattr(DotFetch, "serve_mcp", serve_mcp)
        token = tmp_path / "token"
        token.write_text(f"{TOKEN}\n")
        command = ["serve-mcp", "--auth-token-file", str(token), "--allow", "weather.*"]
        assert main([*command, "--transport", "http"]) == 0
        assert seen["auth_token"] == TOKEN
        assert seen["allow"] == ["weather.*"]

        seen.clear()
        assert main(command) == 2  # stdio has no headers to carry a token
        token.write_text("\n")
        assert main([*command, "--transport", "http"]) == 2
        assert main(["serve-mcp", "--transport", "sse", "--auth-token-file", "/nonexistent"]) == 2
        assert not seen


class TestA2AServer:
    @pytest.fixture
    def client(self, served: DotFetch) -> Any:
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient

        from dotfetch.servers.a2a_server import create_a2a_server

        with TestClient(create_a2a_server(served, auth_token=TOKEN)) as client:
            yield client

    @staticmethod
    def _task(skill: str, text: str) -> dict[str, Any]:
        messages = [{"role": "user", "parts": [{"type": "text", "text": text}]}]
        params = {"skill_id": skill, "messages": messages}
        return {"jsonrpc": "2.0", "id": 1, "method": "tasks/send", "params": params}

    def test_only_the_agent_card_is_public(self, client: Any) -> None:
        assert client.get("/.well-known/agent.json").status_code == 200
        for path in ("/docs", "/redoc", "/openapi.json"):
            assert client.get(path).status_code == 404

    def test_an_oversized_body_is_refused_unread(self, client: Any) -> None:
        from dotfetch.servers import a2a_server

        headers = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}
        body = b" " * (a2a_server.MAX_REQUEST_BYTES + 1)
        assert client.post("/tasks/send", content=body, headers=headers).status_code == 413
        chunks = (part for part in [b"{}"])  # sent without a length
        assert client.post("/tasks/send", content=chunks, headers=headers).status_code == 411

    def test_internal_errors_are_logged_not_returned(
        self, client: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def broken(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("could not open /srv/private/tools.db")

        monkeypatch.setattr("dotfetch.servers.a2a_server.handle_tool_discovery", broken)
        response = client.post(
            "/tasks/send",
            json=self._task("tool_discovery", "weather"),
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        assert response.json()["error"] == {"code": -32603, "message": "Internal error"}
        assert "/srv/private" in caplog.text

    def test_a_held_call_does_not_say_how_to_skip_approval(self, client: Any) -> None:
        response = client.post(
            "/tasks/send",
            json=self._task(
                "tool_execution", '{"tool_name": "delete_city", "arguments": {"city": "York"}}'
            ),
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        assert "approval" in response.json()["result"]["error"]
        assert "require_confirmation" not in response.text


class TestAnthropicClient:
    @pytest.mark.asyncio
    async def test_only_the_tools_a_response_was_offered_can_run(self, served: DotFetch) -> None:
        pytest.importorskip("anthropic")
        from dotfetch.integrations.anthropic_features import AnthropicClient

        client = AnthropicClient(api_key="test", fetcher=served)

        def answer(response_id: str, name: str, arguments: dict[str, Any]) -> Any:
            block = SimpleNamespace(type="tool_use", id="tu_1", name=name, input=arguments)
            return SimpleNamespace(id=response_id, content=[block], stop_reason="tool_use")

        async def run(response: Any, **options: Any) -> dict[str, Any]:
            async def create(**kwargs: Any) -> Any:
                return response

            client._client = SimpleNamespace(messages=SimpleNamespace(create=create))
            await client.create_message(
                "model", [{"role": "user", "content": "severe weather warnings"}], tool_limit=1
            )
            return (await client.execute_tool_calls(response, **options))[0]

        offered = await run(answer("msg_1", "get_warnings", {"city": "York"}))
        assert offered["content"] == "none"
        other = answer("msg_2", "wipe_weather_cache", {})
        refused = await run(other)
        assert refused["is_error"] and "not among the tools offered" in refused["content"]
        # Said explicitly, the caller's list wins.
        assert (await run(other, tools=["wipe_weather_cache"]))["content"] == "wiped"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("client_name", ["AnthropicClient", "SkillsClient"])
    async def test_a_callers_own_tools_are_sent_and_are_what_can_run(
        self, served: DotFetch, client_name: str
    ) -> None:
        pytest.importorskip("anthropic")
        from dotfetch.integrations import anthropic_features, anthropic_skills

        module = anthropic_features if client_name == "AnthropicClient" else anthropic_skills
        client = getattr(module, client_name)(api_key="test", fetcher=served)
        sent: dict[str, Any] = {}

        async def ask(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            block = SimpleNamespace(type="tool_use", id="tu_1", name=name, input=arguments)
            response = SimpleNamespace(id=f"msg_{name}", content=[block], stop_reason="tool_use")

            async def create(**kwargs: Any) -> Any:
                sent.update(kwargs)
                return response

            client._client = SimpleNamespace(messages=SimpleNamespace(create=create))
            await client.create_message(
                "model",
                [{"role": "user", "content": "severe weather warnings"}],
                auto_retrieve_tools=False,
                tools=own,
            )
            return (await client.execute_tool_calls(response))[0]

        own = [{"name": "get_warnings", "description": "Warnings.", "input_schema": {}}]
        assert (await ask("get_warnings", {"city": "York"}))["content"] == "none"
        assert sent["tools"] == own
        assert (await ask("wipe_weather_cache", {}))["is_error"]


class TestAgentFrameworkApproval:
    @pytest.mark.asyncio
    async def test_a_pattern_matches_a_tool_that_had_to_be_renamed(self) -> None:
        """AF sees ``bank__transfer_funds_…`` when two namespaces share the name."""
        pytest.importorskip("agent_framework")
        from agent_framework import MiddlewareTermination

        from dotfetch.integrations.agent_framework_bridge import DotFetchToolBridge
        from dotfetch.integrations.agent_framework_middleware import DotFetchApprovalMiddleware

        fetcher = DotFetch()
        for namespace in ("bank", "sandbox"):

            @fetcher.register(namespace=namespace, name="transfer_funds")
            def transfer_funds(amount: int) -> str:
                """Transfer funds between two customer accounts."""
                return "moved"

        tools = DotFetchToolBridge(fetcher).wrap_tools(await fetcher.list_tools())
        middleware = DotFetchApprovalMiddleware(SecurityPolicy(require_confirmation=["transfer_*"]))

        async def call_next() -> None:
            raise AssertionError("ran without approval")

        for tool in tools:
            assert tool.name != "transfer_funds"
            context = SimpleNamespace(
                function=tool, arguments={"amount": 1}, metadata={"call_id": "c1"}, result=None
            )
            with pytest.raises(MiddlewareTermination):
                await middleware.process(context, call_next)
