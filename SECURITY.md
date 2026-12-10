# Security policy

## Reporting a vulnerability

Please report security problems privately, not in a public issue.

Use GitHub's private reporting form:
<https://github.com/CodeHalwell/dotfetch/security/advisories/new>

Include what you found, the version, and steps or a script that reproduce it.
You should get a reply within a week. Once a fix is released the advisory is
published with credit to you, unless you would rather not be named.

## Supported versions

Fixes go into the latest release on PyPI. Older releases are not patched;
upgrade to pick up a fix.

## What dotfetch does and does not protect

dotfetch runs tools on behalf of a language model. It helps you limit what the
model can reach; it does not make an unsafe tool safe.

- **Tool handlers run with your process's privileges.** A handler that deletes
  files or runs commands will do so with whatever arguments the model sends.
  Gate such tools with `requires_confirmation=True` and write them to accept
  only what they should.
- **Scope what the model can call.** Pass `tools=` to `execute_tool_calls()`
  so a model can only call what it was offered, and give `SecurityPolicy` an
  `allowed_capabilities` list and, for tools that fetch URLs, `allowed_domains`.
- **`allowed_domains` checks hostnames in arguments, not connections.** It
  does not resolve DNS or follow redirects, so on its own it is not a defence
  against server-side request forgery to internal addresses. Enforce that at
  the network layer as well.
- **Remote tool descriptions are untrusted text.** Descriptions from MCP
  servers and A2A agents are shown to the model. Connect only to servers you
  trust.
- **Servers.** `serve_mcp` over HTTP has no authentication: keep it on
  loopback or behind an authenticating proxy. `serve_a2a` requires a bearer
  token on any non-loopback bind. See `dotfetch/servers/README.md`.
- **Rate limits are per process, not per caller.** `SecurityPolicy` keeps one
  window for the whole fetcher, so one caller of a shared server can use it
  up. Put per-client limits in the proxy in front.
