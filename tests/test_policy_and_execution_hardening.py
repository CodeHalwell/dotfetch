"""Regression tests: SecurityPolicy, execution controls and schema validation."""

from __future__ import annotations

import asyncio
import random
import re
import sys
import threading
import time
import warnings
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import dotfetch
from dotfetch import DotFetch, ToolCall, ToolCapability, ToolInputError
from dotfetch.core.rate_limiter import RateLimiter
from dotfetch.core.security import PermissionDeniedError, SecurityPolicy
from dotfetch.schema import patterns
from dotfetch.schema.config import DotFetchConfig, ExecutionConfig, RateLimitConfig
from dotfetch.schema.execution import ExecutionStatus
from dotfetch.schema.patterns import UnsafePatternError, compile_schema_pattern
from dotfetch.schema.query import ConversationContext, ToolQuery


def _verdict(policy: SecurityPolicy, value: Any) -> str:
    try:
        policy.check_permission("tool", {"value": value})
    except PermissionDeniedError:
        return "deny"
    return "allow"


@pytest.fixture
def policy() -> SecurityPolicy:
    return SecurityPolicy(allowed_domains=["ok.example"], max_requests_per_minute=0)


class TestAllowedDomains:
    @pytest.mark.parametrize(
        "url",
        [
            'http://ok.example"@evil.com/',
            "http://ok.example'@127.0.0.1/",
            "http://ok.example>@[::1]/",
            "http://ok.example @evil.com/",
            "http://ok.example\\@evil.com/",
            'http://ok.example"x.evil.com/',
            "http://ok.example\t.evil.com/",
            "ht\ttp://evil.com/",
            "\x01http://evil.com/",
            "http:/evil.com/",
            "http:\\\\evil.com/",
            "//evil.technology/",
            "ws://[::1]:8080/",
            "redis://localhost:6379",
            "file:///etc/passwd",
            "data:text/html;base64,AAA",
            'see http://ok.example"@evil/ now',
        ],
    )
    def test_a_url_a_client_would_send_elsewhere_is_refused(
        self, policy: SecurityPolicy, url: str
    ) -> None:
        assert _verdict(policy, url) == "deny"

    @pytest.mark.parametrize(
        "text",
        [
            "https://ok.example/a?b=c#d",
            "https://ok.example:8443/x",
            "https://ok.example is down, see https://ok.example/status.",
            '{"url":"http://ok.example","v":"1.2/x"}',
            '<a href="http://ok.example/x">mail bob@corp.example</a>',
            "https://ok.example/u?email=bob@corp.example",
            "data: revenue rose, costs fell",
            "metadata: none",
            "//TODO",
            "x = 1 // e.g. this",
            "C:\\temp\\x",
            "https://ok.example\n\nIs the site we use.",
        ],
    )
    def test_ordinary_text_and_allowed_urls_pass(self, policy: SecurityPolicy, text: str) -> None:
        assert _verdict(policy, text) == "allow"

    def test_no_client_reads_another_domain_in_an_allowed_url(
        self, policy: SecurityPolicy
    ) -> None:
        """Compared with how httpx and urllib3 parse the same random strings."""
        urllib3_url = pytest.importorskip("urllib3.util.url")
        rng = random.Random(20261224)
        pieces = [*"@:/\\?#%\"'<> \t\n,;[]()|^`{}", "ok.example", "evil.com", "a", ".", "%40", "//"]
        reached = 0
        for _ in range(20_000):
            url = rng.choice(["http://", "https://", "HTTP:", "http:/"]) + "".join(
                rng.choice(pieces) for _ in range(rng.randint(1, 6))
            )
            if _verdict(policy, url) == "deny":
                continue
            for parse in (lambda u: httpx.URL(u).host, lambda u: urllib3_url.parse_url(u).host):
                try:
                    host = (parse(url) or "").lower().rstrip(".")
                except Exception:  # noqa: BLE001 - the client refuses it, so nothing is sent
                    continue
                reached += host == "ok.example"
                # The only ``.com`` any of these pieces can spell is the bad one.
                assert host.rpartition(".")[2] != "com", url
        assert reached > 20  # the check above saw real URLs

    def test_long_input_is_judged_quickly(self, policy: SecurityPolicy) -> None:
        for text in ("http://" * 30_000, 'http://ok.example"' * 8_000, "data:" * 40_000):
            started = time.perf_counter()
            _verdict(policy, text)
            assert time.perf_counter() - started < 5

    def test_deeply_nested_arguments_are_scanned_not_raised_on(
        self, policy: SecurityPolicy
    ) -> None:
        value: Any = "http://evil.com/"
        for _ in range(5_000):
            value = [value]
        assert _verdict(policy, value) == "deny"


class TestConfirmationAndCapabilities:
    def test_an_empty_list_means_no_patterns(self) -> None:
        SecurityPolicy(require_confirmation=[]).check_permission("delete_everything", {})
        assert SecurityPolicy().require_confirmation  # unset still has the defaults

    @pytest.mark.asyncio
    async def test_undeclared_capabilities_can_be_refused_and_hidden(self) -> None:
        fetcher = DotFetch(
            security_policy=SecurityPolicy(
                allowed_capabilities=[ToolCapability.READ_DATA], deny_undeclared_capabilities=True
            )
        )

        @fetcher.register(capabilities=[ToolCapability.READ_DATA])
        def read_ledger() -> str:
            """Read the ledger of customer accounts."""
            return "ledger"

        @fetcher.register
        def audit_ledger() -> str:
            """Audit the ledger of customer accounts."""
            return "audited"

        found = await fetcher.retrieve(
            ToolQuery(context=ConversationContext(query="ledger"), limit=5, score_threshold=0.0)
        )
        assert [scored.tool.name for scored in found.tools] == ["read_ledger"]
        allowed = await fetcher.execute(ToolCall(tool_name="read_ledger", arguments={}))
        refused = await fetcher.execute(ToolCall(tool_name="audit_ledger", arguments={}))
        assert allowed.status is ExecutionStatus.SUCCESS
        assert refused.status is not ExecutionStatus.SUCCESS
        assert "capabilit" in (refused.error or "")


def _fetcher(**execution: Any) -> DotFetch:
    return DotFetch(config=DotFetchConfig(execution=ExecutionConfig(**execution)))


class TestExecution:
    def test_tool_input_error_is_public(self) -> None:
        assert dotfetch.ToolInputError is ToolInputError
        assert "ToolInputError" in dotfetch.__all__

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("idempotent", "runs"), [(False, 1), (True, 3)])
    async def test_a_timed_out_call_is_repeated_only_if_idempotent(
        self, idempotent: bool, runs: int
    ) -> None:
        """The first attempt may still be running, or have done its work."""
        fetcher = _fetcher(default_timeout_ms=40, max_retries=2)
        started: list[int] = []

        @fetcher.register(idempotent=idempotent)
        def charge_card(amount: int) -> str:
            """Charge the customer's card once."""
            started.append(amount)
            time.sleep(0.12)
            return "charged"

        result = await fetcher.execute(ToolCall(tool_name="charge_card", arguments={"amount": 5}))
        assert result.status is ExecutionStatus.TIMEOUT
        assert len(started) == runs

    @pytest.mark.asyncio
    async def test_tool_input_error_is_not_retried_and_spares_the_breaker(self) -> None:
        fetcher = _fetcher(max_retries=3, circuit_breaker_threshold=2)
        calls: list[str] = []

        @fetcher.register
        def look_up(code: str) -> str:
            """Look up a product by its code."""
            calls.append(code)
            if code == "bad":
                raise ToolInputError("no such code")
            return "found"

        for _ in range(4):
            bad = await fetcher.execute(ToolCall(tool_name="look_up", arguments={"code": "bad"}))
            assert bad.error_type == "ToolInputError"
        assert calls == ["bad"] * 4
        good = await fetcher.execute(ToolCall(tool_name="look_up", arguments={"code": "x"}))
        assert good.status is ExecutionStatus.SUCCESS

    @pytest.mark.asyncio
    async def test_a_half_open_breaker_lets_one_probe_through(self) -> None:
        fetcher = _fetcher(max_retries=0, circuit_breaker_threshold=1, circuit_breaker_timeout_s=0)
        started = 0

        @fetcher.register
        async def flaky() -> str:
            """Call an upstream service that is down."""
            nonlocal started
            started += 1
            await asyncio.sleep(0.05)
            raise RuntimeError("down")

        call = ToolCall(tool_name="flaky", arguments={})
        await fetcher.execute(call)  # opens the breaker
        started = 0
        results = await asyncio.gather(*(fetcher.execute(call) for _ in range(10)))
        assert started == 1
        statuses = [result.status for result in results]
        assert statuses.count(ExecutionStatus.CIRCUIT_OPEN) == 9

    def test_sandbox_settings_are_refused_not_ignored(self) -> None:
        for options in ({"enable_sandbox": True}, {"sandbox_type": "docker"}):
            with pytest.raises(ValueError, match="no sandbox"):
                ExecutionConfig(**options)
        ExecutionConfig(enable_sandbox=False, sandbox_type="none")  # said nothing: accepted


class TestSchemaValidation:
    @staticmethod
    async def _status(schema: dict[str, Any], arguments: dict[str, Any]) -> ExecutionStatus:
        fetcher = DotFetch()
        fetcher._registry.register_tool(
            dotfetch.ToolDefinition(
                name="ship_order",
                description="Ship an order to an address.",
                parameters_schema=schema,
            ),
            lambda **kwargs: "shipped",
        )
        result = await fetcher.execute(ToolCall(tool_name="ship_order", arguments=arguments))
        return result.status

    @pytest.mark.asyncio
    async def test_local_refs_are_validated(self) -> None:
        schema = {
            "type": "object",
            "properties": {"address": {"$ref": "#/$defs/Address"}},
            "required": ["address"],
            "$defs": {
                "Address": {
                    "type": "object",
                    "properties": {"postcode": {"type": "string", "maxLength": 8}},
                    "required": ["postcode"],
                }
            },
        }
        good = await self._status(schema, {"address": {"postcode": "LS1 4AP"}})
        missing = await self._status(schema, {"address": {}})
        wrong = await self._status(schema, {"address": {"postcode": "x" * 9}})
        assert good is ExecutionStatus.SUCCESS
        assert missing is ExecutionStatus.FAILURE
        assert wrong is ExecutionStatus.FAILURE

    @pytest.mark.asyncio
    async def test_recursive_refs_terminate(self) -> None:
        schema = {
            "type": "object",
            "properties": {"node": {"$ref": "#/$defs/Node"}},
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {"value": {"type": "integer"}, "next": {"$ref": "#/$defs/Node"}},
                }
            },
        }
        good = await self._status(schema, {"node": {"value": 1, "next": {"value": 2}}})
        bad = await self._status(schema, {"node": {"value": "x"}})
        assert good is ExecutionStatus.SUCCESS
        assert bad is ExecutionStatus.FAILURE

    def test_a_schema_nested_past_reason_is_rejected_up_front(self) -> None:
        schema: dict[str, Any] = {"type": "string"}
        for _ in range(3_000):
            schema = {"type": "object", "properties": {"a": schema}}
        with pytest.raises(ValueError, match="nested"):
            dotfetch.ToolDefinition(
                name="deep_tool", description="A tool with a deep schema.", parameters_schema=schema
            )

    @pytest.mark.asyncio
    async def test_arguments_nested_past_the_recursion_limit_fail_cleanly(self) -> None:
        value: Any = "x"
        for _ in range(5_000):
            value = [value]
        status = await self._status(
            {"type": "object", "properties": {"items": {"type": "array"}}}, {"items": value}
        )
        assert status in (ExecutionStatus.SUCCESS, ExecutionStatus.FAILURE)


class TestRateLimiter:
    def test_it_can_be_built_without_a_config(self) -> None:
        assert RateLimiter()._config == RateLimitConfig()

    def test_limits_hold_across_threads_and_loops(self) -> None:
        limiter = RateLimiter(
            RateLimitConfig(max_calls_per_minute=50, max_calls_per_hour=1000, max_concurrent=1000)
        )
        admitted = 0
        count = threading.Lock()

        async def burst() -> None:
            nonlocal admitted
            for _ in range(40):
                try:
                    await limiter.acquire("tool")
                except Exception:  # noqa: BLE001 - refused, as most should be
                    continue
                with count:
                    admitted += 1

        threads = [threading.Thread(target=lambda: asyncio.run(burst())) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert admitted == 50

    @pytest.mark.asyncio
    async def test_setting_the_clock_back_does_not_block_calls(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        limiter = RateLimiter(RateLimitConfig(max_calls_per_minute=1, strategy="fixed_window"))
        await limiter.acquire("tool")
        await limiter.release("tool")
        monkeypatch.setattr(time, "time", lambda: 0.0)
        now = time.monotonic()
        monkeypatch.setattr(time, "monotonic", lambda: now + 61)
        await limiter.acquire("tool")


#: One pattern for each kind of node the analysis of a pattern looks at.
_EVERY_NODE = [
    "a", "[^a]", "[a-z]", ".", "(?s:.)", "^a$", r"\Aa\Z", r"\bword\B", r"(a)\1",
    "a*", "a*?", "a{2,5}", "(?:a|b)", "(?i:ab)", "(?=a)", "(?!a)", "(?<=a)b", "(?!)", "(a)?(?(1)b|c)",
]  # fmt: skip


class TestPatternAnalysis:
    """The analysis reads CPython's private parse tree, which may change."""

    @pytest.fixture(autouse=True)
    def _fresh_cache(self) -> Any:
        compile_schema_pattern.cache_clear()
        yield
        compile_schema_pattern.cache_clear()

    def test_this_python_parses_patterns_the_way_the_analysis_expects(self) -> None:
        """Fails on a Python whose parser changed, before anything is judged by it."""
        newer = ["a*+", "(?>a+)"] if sys.version_info >= (3, 11) else []
        for pattern in [*_EVERY_NODE, *newer]:
            assert patterns._parse(pattern) is not None, pattern

    @pytest.mark.parametrize("exponential", ["(a+)+$"])
    @pytest.mark.parametrize("change", ["renamed", "reshaped", "reordered"])
    def test_a_parser_it_does_not_recognise_fails_closed(
        self, monkeypatch: pytest.MonkeyPatch, change: str, exponential: str
    ) -> None:
        parse = patterns._sre_parser.parse

        def changed(pattern: str) -> Any:
            tree = parse(pattern)
            for index, (op, arg) in enumerate(list(tree)):
                if str(op) == "MAX_REPEAT":
                    tree[index] = {
                        "renamed": ("GREEDY_REPEAT", arg),
                        "reshaped": (op, (arg,)),
                        "reordered": (op, (arg[2], arg[0], arg[1])),
                    }[change]
            return tree

        # The module's reference only: ``re`` itself still needs the real one.
        monkeypatch.setattr(patterns, "_sre_parser", SimpleNamespace(parse=changed))
        with pytest.raises(UnsafePatternError):  # what callers know how to handle
            compile_schema_pattern("(?=a)" + exponential)
        plain = compile_schema_pattern("^a+$")  # needs no analysis to be safe
        assert plain.linear and plain.search("aaa") and not plain.search("ab")

    def test_both_engines_read_ordinary_patterns_alike(self) -> None:
        ordinary = [
            r"^[a-z0-9]+(?:-[a-z0-9]+)*$", r"^\d{4}-\d{2}-\d{2}$", r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$",
            r"^(?:https?|ftp)://", r"^[A-Z]{2}\d{6}$", r"^#?[0-9a-fA-F]{6}$", r"\S", r"^\w+$",
            r"^(\+\d{1,3})?\d{7,}$", r"(?i)^(yes|no)$", r"^v?\d+(\.\d+){0,2}$", r"\bcat\b",
            r"^[\w.\-]{1,20}\Z", r"^$", r"^[^/]+$", r"^\s*$", r"é+",
        ]  # fmt: skip
        values = [
            "", " ", "a", "ab-c1", "ab--c", "2026-12-24", "2026-1-1", "a@b.co", "a b@c.de", "https://x",
            "GB123456", "gb123456", "#a0B1c2", "+441234567", "YES", "nope", "v1.2.3", "1.2.3.4",
            "a cat sat", "concat", "café", "x/y", "\t\n", "a_b.c-d", "٣", "x" * 21,
        ]  # fmt: skip
        for pattern in ordinary:
            compiled = compile_schema_pattern(pattern)
            assert compiled.linear, pattern
            for value in values:
                assert compiled.search(value) == bool(re.search(pattern, value)), (pattern, value)

    @pytest.mark.parametrize(
        ("pattern", "value"),
        [("^[][:alpha:]]+$", "b"), ("^[]-|]$", "^"), ("^[^][:alpha:]]$", "b"), ("^[a&&b]$", "&")],
    )
    def test_a_class_the_engines_read_differently_runs_on_re(
        self, pattern: str, value: str
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # ``re`` finds them odd as well
            compiled = compile_schema_pattern(pattern)
            assert compiled.search(value) == bool(re.search(pattern, value))
        assert not compiled.linear
        # An escape at the start of a class is no reason to give up the fast engine.
        assert compile_schema_pattern(r"^[\]a]+$").linear
        assert compile_schema_pattern(r"^[\w]+$").linear

    def test_dollar_means_the_end_as_it_does_in_json_schema(self) -> None:
        """The one everyday difference, and the stricter reading of the two."""
        assert re.search("^a$", "a\n")
        assert not compile_schema_pattern("^a$").search("a\n")
