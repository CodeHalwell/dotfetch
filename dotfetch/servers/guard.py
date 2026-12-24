"""Host checks shared by the MCP and A2A servers.

Kept free of optional imports so either server can use it without the other's
dependencies being installed.
"""

from __future__ import annotations

import hmac
import ipaddress
from collections.abc import Sequence
from typing import Any

_LOOPBACK_NAMES = ("127.0.0.1", "localhost", "[::1]")


def is_loopback_host(host: str) -> bool:
    """Whether ``host`` is a bind address only this machine can reach."""
    bare = host.strip().strip("[]").lower()
    if bare == "localhost":
        return True
    # An IP literal, judged as an address. A hostname is never trusted for
    # how it is spelt: ``127.example.com`` resolves wherever its owner says.
    try:
        return ipaddress.ip_address(bare).is_loopback
    except ValueError:
        return False


def loopback_host_patterns() -> list[str]:
    """``Host`` header patterns naming this machine, on any port."""
    return [f"{name}:*" for name in _LOOPBACK_NAMES]


def loopback_origin_patterns() -> list[str]:
    """``Origin`` header patterns for pages served from this machine."""
    return [f"http://{name}:*" for name in _LOOPBACK_NAMES]


def bearer_token_matches(header: str | None, expected: str) -> bool:
    """Whether an ``Authorization`` header carries ``expected`` as its bearer token."""
    scheme, _, supplied = (header or "").partition(" ")
    # Constant-time, so the token cannot be recovered a byte at a time from
    # how long a refusal takes.
    return scheme.lower() == "bearer" and hmac.compare_digest(
        supplied.strip().encode("utf-8"), expected.encode("utf-8")
    )


def remote_error(result: Any) -> str | None:
    """A failed ``ToolResult``'s error, worded for a caller on another machine.

    A call held for approval explains, for the code that made it, which field
    to set to go ahead. A remote client has no such field.
    """
    if getattr(result.status, "value", result.status) == "pending_confirmation":
        return (
            f"Tool '{result.tool_name}' needs the approval of whoever runs this server; "
            "it was not run."
        )
    error = result.error
    return None if error is None else str(error)


def host_allowed(value: str | None, allowed: Sequence[str]) -> bool:
    """Whether a ``Host`` header value matches an allow-list.

    An entry matches exactly, or -- written ``name:*`` -- on any port,
    including none. The same convention as the MCP SDK's transport security.
    """
    if not value:
        return False
    value = value.strip().lower()
    for entry in allowed:
        entry = entry.strip().lower()
        if value == entry:
            return True
        if entry.endswith(":*"):
            name = entry[:-2]
            if value == name or value.startswith(name + ":"):
                return True
    return False
