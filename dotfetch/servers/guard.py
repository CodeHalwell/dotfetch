"""Host checks shared by the MCP and A2A servers.

Kept free of optional imports so either server can use it without the other's
dependencies being installed.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Sequence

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
