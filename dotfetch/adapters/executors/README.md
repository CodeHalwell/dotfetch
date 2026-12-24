# dotfetch/adapters/executors

Clients that run a tool somewhere other than this process: on an MCP server or an A2A agent.
Python tools do not use them; `ExecutionEngine` (`core/executor.py`) calls those directly, in this
process and with its privileges. Nothing here is a sandbox.

## Modules

- `base.py`: The `ExecutorAdapter` protocol, a single `execute(tool, call, handler)` coroutine.
- `a2a_executor.py`: Runs tool calls against remote A2A agents over HTTP, mapping A2A skill metadata
  into `ToolDefinition` objects and converting responses into `ToolResult` instances.
- `mcp_client.py`: Discovers and executes tools hosted on MCP servers (local stdio subprocesses, or remote Streamable HTTP / SSE endpoints via `MCPServerConfig(url=...)`), handling
  MCP meta-tools as well as direct tool invocations.

## Usage

You do not normally touch these classes: the fetcher attaches the right one to each discovered tool.

```python
from dotfetch import DotFetch
from dotfetch.schema.config import A2AAgentConfig, MCPServerConfig

fetcher = DotFetch()
await fetcher.add_mcp_server(MCPServerConfig(name="files", command=["my-mcp-server"]))
await fetcher.add_a2a_agent(A2AAgentConfig(name="calc", url="https://calc.example.com"))
```

Both kinds of tool then go through the same policy, timeout, retry and circuit-breaker handling as
a local one, and declare the `external_api` capability unless the config's `capabilities` says
otherwise. MCP tools whose server marks them `destructiveHint` need confirmation, unless the config
sets `confirm_destructive=False`.

For another transport, register an async function that makes the call.
