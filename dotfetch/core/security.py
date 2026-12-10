"""
Security policy and permission checking for dotfetch.

Implements zero-trust security controls including:
- SecurityPolicy: pattern-based rules for tool access
- PermissionChecker: capability-based access control
- validate_description: a suspicious-pattern check for tool descriptions
"""

from __future__ import annotations

import fnmatch
import functools
import inspect
import re
import time
import typing
import urllib.parse
import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dotfetch.schema.tool import ToolCapability, ToolDefinition


class ConfirmationRequiredError(Exception):
    """Raised when a tool requires human confirmation."""


class PermissionDeniedError(Exception):
    """Raised when a tool execution is not permitted."""


# Backwards compatibility aliases (deprecated — will be removed in 1.0)
_DEPRECATED_ALIASES = {
    "ConfirmationRequired": ConfirmationRequiredError,
    "PermissionDenied": PermissionDeniedError,
}


def __getattr__(name: str) -> type:
    if name in _DEPRECATED_ALIASES:
        warnings.warn(
            f"{name} is deprecated, use {_DEPRECATED_ALIASES[name].__name__} instead. "
            "This alias will be removed in version 1.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        return _DEPRECATED_ALIASES[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@functools.lru_cache(maxsize=256)
def _declares_keyword(check: typing.Any, keyword: str) -> bool:
    """Signature inspection for :func:`accepts_keyword`, cached per callable.

    ``execute()`` asks this on *every* call, and ``inspect.signature`` is not
    cheap. The answer is a property of the bound method, which is stable for
    the life of the policy object, so caching it keeps a hot path off the
    reflection machinery. Bound methods are hashable and the cache holds a
    reference, so entries are bounded by ``maxsize`` rather than by policy
    lifetime.
    """
    try:
        parameters = inspect.signature(check).parameters.values()
    except (TypeError, ValueError):  # C callables / exotic doubles
        return False
    return any(
        p.name == keyword or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters
    )


def accepts_keyword(policy: typing.Any, keyword: str) -> bool:
    """Whether ``policy.check_permission`` accepts ``keyword``.

    Callers pass an optional keyword only when the policy's signature
    declares it (or takes ``**kwargs``), so duck-typed policies predating
    it keep working — they simply behave as they did before the keyword
    existed. Inspecting the signature once is what decides; never
    call-and-retry, which would re-run rate-limit accounting on a mismatch.
    """
    check = getattr(policy, "check_permission", None)
    if not callable(check):
        return False
    try:
        return _declares_keyword(check, keyword)
    except TypeError:  # an unhashable callable — inspect it directly
        return _declares_keyword.__wrapped__(check, keyword)


def accepts_confirmation_approved(policy: typing.Any) -> bool:
    """Whether ``policy.check_permission`` accepts ``confirmation_approved``.

    Used by the callers that honour a human approval (the executor's
    ``ToolCall(require_confirmation=False)`` path, the Agent Framework
    approval middleware's replay path). A policy without the keyword keeps
    its pattern gate un-approvable, exactly as before the keyword existed.
    """
    return accepts_keyword(policy, "confirmation_approved")


class SecurityPolicy:
    """
    Rules of Engagement for tools.

    Enforces pattern-based policies for tool confirmation and access control.
    """

    def __init__(
        self,
        require_confirmation: list[str] | None = None,
        allowed_domains: list[str] | None = None,
        max_requests_per_minute: int = 60,
        allowed_capabilities: typing.Iterable[ToolCapability | str] | None = None,
    ) -> None:
        """
        Initialize security policy.

        Args:
            require_confirmation: List of tool name patterns requiring confirmation
            allowed_domains: List of allowed domains for external API access
            max_requests_per_minute: Maximum requests per minute
            allowed_capabilities: The capabilities callers of this fetcher
                hold. ``None`` (the default) places no restriction. Any other
                value -- an empty list included, which grants nothing -- makes
                the executor refuse a tool that declares a capability outside
                it, and hides such tools from retrieval. A tool declaring no
                capabilities is unaffected, so label the tools you mean to
                restrict.
        """
        self.require_confirmation = require_confirmation or [
            "delete_*",
            "payment_*",
            "drop_*",
            "refund_*",
        ]
        self.allowed_domains = allowed_domains or []
        self.max_requests_per_minute = max_requests_per_minute
        self._request_timestamps: list[float] = []
        self.allowed_capabilities: frozenset[str] | None = (
            None
            if allowed_capabilities is None
            else frozenset(getattr(cap, "value", cap) for cap in allowed_capabilities)
        )

    def missing_capabilities(self, tool: ToolDefinition) -> list[str]:
        """Capabilities ``tool`` declares that this policy does not grant.

        Empty when the policy places no capability restriction, or when the
        tool needs nothing beyond what is granted. The executor refuses a call
        for which this is non-empty; retrieval leaves such tools out.
        """
        if self.allowed_capabilities is None:
            return []
        return sorted(
            value
            for value in (getattr(cap, "value", cap) for cap in tool.capabilities)
            if value not in self.allowed_capabilities
        )

    def check_permission(
        self,
        tool_name: str,
        arguments: dict[str, typing.Any],
        *,
        confirmation_approved: bool = False,
        pending_confirmation: bool = False,
        arguments_valid: bool = True,
    ) -> None:
        """
        Check if tool execution is permitted.

        Raises:
            ConfirmationRequiredError: If tool requires human approval
            PermissionDeniedError: If execution is not permitted

        Args:
            tool_name: Name of the tool to execute
            arguments: Arguments for the tool
            confirmation_approved: When ``True``, the caller vouches that a
                human already approved this specific call, so the
                ``require_confirmation`` pattern gate is skipped. Every
                *denial* check (rate limit, allowed domains) still runs —
                approval is not a policy bypass, and this flag is never
                allowed to relax one: it reaches here from
                ``ToolCall(require_confirmation=False)``, a caller-supplied
                field, so anything it could switch off a client could switch
                off at will. Set by the executor when a call carries
                ``ToolCall(require_confirmation=False)``.
            pending_confirmation: When ``True``, the caller knows this call
                will stop at a confirmation gate *it* owns — the executor's
                ``ToolDefinition.requires_confirmation`` flag, which this
                policy cannot see — so nothing will execute. Every check
                still runs (a probe that would be denied should say so
                before a human is asked to approve it), but the call is not
                recorded against the rate limit, for the same reason this
                method defers recording past its own confirmation gate:
                the approved replay that follows is the same logical call
                and is counted then. Without this, a tool gated by the
                *flag* rather than by a ``require_confirmation`` pattern
                would have its probe counted and its replay denied.
            arguments_valid: Whether the call's arguments passed the
                executor's schema validation. ``False`` makes the call
                terminal whatever this policy decides — it returns a
                ``ValidationError``, never a pending prompt — so a match on
                a ``require_confirmation`` pattern must still be charged
                rather than deferred to a replay that will never arrive.
        """
        # Rate limit. The window is *checked* here, before any more expensive
        # work, so a flood is rejected cheaply — but the call is only
        # *recorded* once it clears the confirmation gate below. A call that
        # comes back pending confirmation never executed, and the approved
        # replay that follows is the same logical call: counting both would
        # charge one call twice and, at a small enough limit, leave
        # confirmation-gated tools permanently unexecutable. Recording after
        # the gate fixes that without trusting ``confirmation_approved``,
        # which the caller controls.
        now: float | None = None
        if self.max_requests_per_minute > 0:
            now = time.time()
            # Drop expired timestamps from the front; the list is chronological.
            split_idx = 0
            for t in self._request_timestamps:
                if now - t < 60:
                    break
                split_idx += 1
            if split_idx > 0:
                self._request_timestamps = self._request_timestamps[split_idx:]

            if len(self._request_timestamps) >= self.max_requests_per_minute:
                raise PermissionDeniedError(
                    f"Rate limit exceeded: maximum {self.max_requests_per_minute} requests per minute allowed."
                )

        if not confirmation_approved:
            for pattern in self.require_confirmation:
                if fnmatch.fnmatch(tool_name, pattern):
                    if now is not None and not arguments_valid:
                        # Deferring the charge to the approved replay is only
                        # right when a replay can happen. A call whose
                        # arguments already failed validation is terminal — the
                        # executor discards this pending result and returns the
                        # ValidationError — so nothing would ever be counted,
                        # and malformed calls to a pattern-gated tool would be
                        # unlimited. This is the same exemption abuse the
                        # tool-flag gate was fixed for, reachable through the
                        # pattern gate instead.
                        self._request_timestamps.append(now)
                    raise ConfirmationRequiredError(
                        f"Tool {tool_name} requires human approval."
                    )

        # 2. Check allowed domains if they are configured. Resolved before
        # recording, because a denial changes whether this call counts: a
        # denied call is terminal even when it would otherwise have stopped
        # at the executor's confirmation gate, and skipping it there would
        # leave a flood of rejected calls unbounded.
        denial: str | None = None
        if self.allowed_domains:
            for str_val in self._extract_all_strings(arguments):
                for domain in self._extract_domains(str_val):
                    if not self._is_domain_allowed(domain):
                        denial = (
                            f"Execution denied: Domain '{domain}' is not in allowed_domains."
                        )
                        break
                if denial is not None:
                    break

        # Past the confirmation gate the outcome is terminal — this call either
        # executes or is denied — so it counts exactly once.
        # ``pending_confirmation`` marks the one non-terminal case: a gate the
        # *executor* owns and this policy cannot see, whose approved replay is
        # counted instead. A denial is terminal regardless.
        if now is not None and (denial is not None or not pending_confirmation):
            self._request_timestamps.append(now)

        if denial is not None:
            raise PermissionDeniedError(denial)

    def would_exceed_rate_limit(self) -> str | None:
        """Whether :meth:`check_permission` would refuse on rate limit alone.

        Read-only: it neither records a call nor prunes the window, so it can
        run *before* the work the limit is meant to protect.
        ``check_permission`` remains the authority.
        """
        if self.max_requests_per_minute <= 0:
            return None
        now = time.time()
        recent = sum(1 for stamp in self._request_timestamps if now - stamp < 60)
        if recent >= self.max_requests_per_minute:
            return (
                f"Rate limit exceeded: maximum {self.max_requests_per_minute} "
                "requests per minute allowed."
            )
        return None

    def _extract_all_strings(self, data: typing.Any) -> typing.Iterator[str]:
        """Recursively extract all string values from a data structure."""
        if isinstance(data, str):
            yield data
        elif isinstance(data, (bytes, bytearray)):
            # A URL handed over as bytes reaches the tool just the same.
            yield bytes(data).decode("utf-8", errors="replace")
        elif isinstance(data, dict):
            for key, value in data.items():
                # Keys travel to the tool too (``{"<url>": ...}`` maps).
                if isinstance(key, (str, bytes, bytearray)):
                    yield from self._extract_all_strings(key)
                yield from self._extract_all_strings(value)
        elif isinstance(data, (list, tuple, set, frozenset)):
            for item in data:
                yield from self._extract_all_strings(item)

    def _extract_domains(self, value: str) -> set[str]:
        """Extract potential domains from a string value."""
        domains = set()

        # Match URLs with explicit protocol schemes (http, https, ftp, ftps)
        # and protocol-relative URLs (//example.com/path) securely,
        # avoiding matching inline comments
        url_pattern = r"(?:https?|ftps?|file)://[^\s\"\'<>]+|//(?:[a-zA-Z0-9][-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}|localhost)\b[-a-zA-Z0-9()@:%_\+.~#?&//=]*"
        for url_match in re.finditer(url_pattern, value, re.IGNORECASE):
            domains.update(self._hosts_for_url(url_match.group(0)))

        # Block data URIs that reference external resources
        if re.search(r"data:\s*[^;,]+", value, re.IGNORECASE) and "data:" in value.lower():
            # data URIs themselves don't have domains, but flag if used
            # in combination with domain references
            domains.add("<invalid_domain>")

        # We deliberately don't extract plain strings that look like "example.com"
        # because this will flag filenames (e.g. "main.py") and block valid tool calls.

        return domains

    @staticmethod
    def _hosts_for_url(url: str) -> set[str]:
        """Every host an HTTP client might connect to for ``url``.

        The policy does not make the request; a tool's HTTP client does, and
        it parses the string *as given*. Decoding first and parsing second
        (what this method used to do) therefore asks about a different URL:
        ``http://allowed.example%2F@evil.example/`` decodes to a URL whose
        host is ``allowed.example``, while httpx, requests, urllib3 and
        urllib all read ``allowed.example%2F`` as userinfo and connect to
        ``evil.example``. The same holds for ``%23``, ``%3F`` and a
        backslash before the ``@``.

        So the string is read every way a client could read it -- raw, with
        backslashes as slashes (the WHATWG reading), and after each round of
        percent-decoding -- and *every* host found is returned. The caller
        requires all of them to be allowed, which makes a parser differential
        a denial rather than a bypass.
        """
        hosts: set[str] = set()
        variants: list[str] = []
        current = url
        for _ in range(6):
            for candidate in (current, current.replace("\\", "/")):
                if candidate not in variants:
                    variants.append(candidate)
            decoded = urllib.parse.unquote(current)
            if decoded == current:
                break
            current = decoded
        else:
            # Still changing after six rounds: nothing legitimate is encoded
            # that deeply, and the next layer is one we have not looked at.
            hosts.add("<invalid_domain>")

        for candidate in variants:
            try:
                parsed = urllib.parse.urlparse(candidate)
                # Accessing ``port`` validates it, catching
                # ``http://example.com:evil.com`` -- which downstream clients
                # may parse differently.
                _ = parsed.port
                hostname = parsed.hostname
            except ValueError:
                hosts.add("<invalid_domain>")
                continue
            if parsed.scheme.lower() == "file" or not hostname:
                hosts.add("<invalid_domain>")
                continue
            # A trailing dot names the same host; clients accept both.
            hosts.add(hostname.rstrip(".").lower() or "<invalid_domain>")
        return hosts

    def _is_domain_allowed(self, domain: str) -> bool:
        """Check if a domain matches the allowed list."""
        for allowed in self.allowed_domains:
            allowed = allowed.rstrip(".").lower()
            if allowed.startswith("*."):
                suffix = allowed[2:]
                # Match exactly the suffix or subdomains
                if domain == suffix or domain.endswith("." + suffix):
                    return True
            elif domain == allowed:
                return True
        return False


class PermissionChecker:
    """Enforce capability-based access control."""

    def __init__(self, user_capabilities: list[ToolCapability]) -> None:
        """
        Initialize permission checker.

        Args:
            user_capabilities: List of capabilities the user has
        """
        self.allowed = set(user_capabilities)

    def can_use(self, tool: ToolDefinition) -> tuple[bool, str | None]:
        """
        Check if user can use the given tool.

        Args:
            tool: Tool to check permissions for

        Returns:
            Tuple of (can_use, error_message)
        """
        required = set(tool.capabilities)
        missing = required - self.allowed
        if missing:
            return False, f"Missing capabilities: {', '.join(c.value for c in missing)}"
        return True, None

    def filter_tools(self, tools: list[ToolDefinition]) -> list[ToolDefinition]:
        """
        Filter tools based on user capabilities.

        Args:
            tools: List of tools to filter

        Returns:
            List of tools the user can access
        """
        return [t for t in tools if self.can_use(t)[0]]


def validate_description(desc: str) -> tuple[bool, str | None]:
    """
    Validate tool description for suspicious patterns.

    Args:
        desc: Description to validate

    Returns:
        Tuple of (is_valid, error_message)
    """
    suspicious_patterns = [
        r"\{\{.*\}\}",
        r"<script",
        r"javascript:",
    ]
    for pattern in suspicious_patterns:
        if re.search(pattern, desc, re.IGNORECASE | re.DOTALL):
            return False, "Description contains suspicious pattern"
    return True, None
