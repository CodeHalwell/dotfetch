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

- **Tool handlers run in your process, with its privileges.** There is no
  sandbox. A handler that deletes files or runs commands will do so with
  whatever arguments the model sends. If a tool needs isolating, isolate the
  process it runs in, or put it behind an MCP or HTTP server that is isolated.
  Gate such tools with `requires_confirmation=True` and write them to accept
  only what they should.
- **Scope what the model can call.** Pass `tools=` to `execute_tool_calls()`
  so a model can only call what it was offered, and give `SecurityPolicy` an
  `allowed_capabilities` list and, for tools that fetch URLs, `allowed_domains`.
  A tool that declares no capabilities passes `allowed_capabilities` unless you
  also set `deny_undeclared_capabilities=True`; tools from MCP servers and A2A
  agents declare `external_api`.
- **A timeout does not undo or stop a call.** A synchronous handler carries on
  in its thread after the timeout is reported, and a remote server may finish
  the work. dotfetch repeats a timed-out call only if the tool is registered
  with `idempotent=True`.
- **`allowed_domains` checks hostnames in arguments, not connections.** It
  does not resolve DNS or follow redirects, so on its own it is not a defence
  against server-side request forgery to internal addresses. Enforce that at
  the network layer as well.
- **Remote tool descriptions are untrusted text.** Descriptions from MCP
  servers and A2A agents are shown to the model. Connect only to servers you
  trust. The same goes for `SKILL.md` files, whose text is put in the prompt,
  and for Hugging Face models, which can carry code.
- **A shared vector store is trusted.** Whoever can write to it can change
  what is retrieved. A tool registered locally is always offered as it is
  registered here, whatever the store says.
- **Servers.** `serve_mcp` over HTTP checks a bearer token only if you pass
  `auth_token`; without one, keep it on loopback or behind an authenticating
  proxy. `allow=` limits what its clients can run; `expose=` does not.
  `serve_a2a` requires a bearer token on any non-loopback bind. See
  `dotfetch/servers/README.md`.
- **Rate limits are per process, not per caller.** `SecurityPolicy` keeps one
  window for the whole fetcher, so one caller of a shared server can use it
  up. Put per-client limits in the proxy in front.
