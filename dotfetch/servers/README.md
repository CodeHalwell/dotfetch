# dotfetch/servers

Server entry points that expose dotfetch over wire protocols so other agents can discover and
invoke your tools.

## Modules

- `a2a_server.py`: FastAPI app factory for serving as an A2A agent. Exposes the Agent Card at
  `/.well-known/agent.json` and implements the `tool_discovery` and `tool_execution` skills.
- `mcp_server.py`: MCP server factory with stdio, Streamable HTTP (`run_http` / `streamable_http_app`) and legacy SSE (`run_sse` / `sse_app`) transports, in dynamic (meta-tools), static (every tool) or hybrid (`expose=[...]` pinned tools + meta-tools) mode.
  Dynamic mode exposes only meta-tools (`find_relevant_tools`, `execute_tool`) to minimize context
  window usage.

## Usage

```python
from dotfetch import DotFetch

fetcher = DotFetch()
@fetcher.register
def echo(text: str) -> str:
    return text

await fetcher.sync()
await fetcher.serve_mcp(transport="stdio", mode="dynamic")  # or "http" / "sse"; or fetcher.serve_a2a(port=8080)
```

Server helpers are thin wrappers around the core facade and adapters. They do not require additional
configuration beyond what is already present in `DotFetchConfig`.

## Who can reach a server

Both servers run registered tools for whoever is asking, so decide who that is.

- **stdio MCP** is reachable only by the process that spawned it.
- **HTTP MCP** (`serve_mcp("http" | "sse")`) binds `127.0.0.1` by default and, on a loopback bind,
  accepts only loopback `Host` and `Origin` values — which is what stops a web page reaching it by
  DNS rebinding. It has no authentication. For any other bind pass `allowed_hosts=[...]`
  (`--allowed-host` on the CLI) and put it behind an authenticating proxy. A mounted
  `streamable_http_app()` gets no defaults: pass `allowed_hosts` yourself.
- **A2A** (`serve_a2a`) binds `127.0.0.1` by default. Binding anything else requires
  `auth_token=...` (checked as `Authorization: Bearer`), or `allow_unauthenticated=True` when a
  proxy in front authenticates. Callers supply the token with
  `A2AAgentConfig(headers={"Authorization": "Bearer ..."})`. `create_a2a_server(...)` takes the same
  `auth_token` and `allowed_hosts` for mounting into your own app.

Rate limits are per process, not per caller: `SecurityPolicy(max_requests_per_minute=...)` keeps
one window for the whole fetcher, so one client of a shared server can use it up for the others.
Apply per-client limits in the proxy in front.

Confirmation-gated tools stay pending over both protocols: a remote caller cannot approve one.***
