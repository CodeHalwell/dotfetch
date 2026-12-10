"""Shared building blocks for dotfetch schema models.

Houses the small pieces that several schema models would otherwise duplicate:
the identifier newline-rejection validator (a security invariant) and the
health-metric fields common to tools and MCP servers.
"""

from __future__ import annotations

import functools
import logging
import re
import uuid
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

try:  # Python 3.11+
    from re import _constants as _sre_constants
    from re import _parser as _sre_parser
except ImportError:  # pragma: no cover - Python 3.10
    import sre_constants as _sre_constants  # type: ignore[no-redef]
    import sre_parse as _sre_parser  # type: ignore[no-redef]

#: Longest string a schema ``pattern`` is run against. Past it the value is
#: refused rather than matched: even a well-behaved pattern costs time in
#: proportion to its input, and nothing a tool call legitimately carries in a
#: pattern-constrained field is this long.
PATTERN_INPUT_MAX = 10_000

#: Backtracking steps a single pattern check may cost in the worst case. A
#: pattern that is not exponential can still be polynomial: ``^\w*\w*\w*x$``
#: is cubic, and at the 10,000-character cap that is hours, not milliseconds.
#: The input a pattern is run against is therefore capped at the length where
#: ``length ** degree`` reaches this budget -- about a tenth of a second.
_PATTERN_STEP_BUDGET = 100_000_000

#: Characters the degree estimate tries, alongside every literal the pattern
#: itself names: one from each class a real pattern is likely to repeat.
_PROBE_CHARACTERS = "aZ0 \n\t-_./@:,;=+#\"'\\é\x00"

#: A repeat this large or larger is treated as unbounded when judging a
#: pattern: ``(a{1,99}){1,99}`` backtracks like ``(a+)+`` for any input that
#: matters.
_UNBOUNDED_REPEAT = 16


class UnsafePatternError(re.error):
    """A schema ``pattern`` that can take exponential time to evaluate.

    A subclass of :class:`re.error` on purpose: every caller already treats a
    pattern Python cannot compile as "not enforced, and say so", and a
    pattern that is unsafe to run belongs in exactly that bucket.
    """


def _is_unbounded(max_repeat: Any) -> bool:
    return max_repeat is _sre_constants.MAXREPEAT or (
        isinstance(max_repeat, int) and max_repeat >= _UNBOUNDED_REPEAT
    )


def _fixed_width(body: Any) -> bool:
    """Whether every match of ``body`` has the same length."""
    try:
        low, high = body.getwidth()
    except Exception:
        return False
    return bool(low == high)


def _varies(min_repeat: Any, max_repeat: Any, body: Any) -> bool:
    """Whether a repeat can split its input more than one way.

    An unbounded or large repeat can -- unless it is an exact count of a
    fixed-width body, such as ``[0-9a-f]{32}``, which always consumes the same
    characters and so offers nothing to backtrack over.
    """
    if not _is_unbounded(max_repeat):
        return False
    return not (min_repeat == max_repeat and _fixed_width(body))


def _first_literal(alternative: Any) -> Any:
    """The literal an alternative must start with, or ``None`` if it has none."""
    for op, arg in alternative:
        if op is _sre_constants.LITERAL:
            return arg
        if op is _sre_constants.SUBPATTERN:
            return _first_literal(arg[-1])
        return None
    return None


def _may_match(item: Any, code: int) -> bool:
    """Whether a single parsed item could match the character ``code``.

    Errs towards ``True``: an item this does not understand is assumed to
    match, which keeps the pattern classed as unsafe.
    """
    op, arg = item
    name = str(op)
    if name == "LITERAL":
        return bool(arg == code)
    if name == "NOT_LITERAL":
        return bool(arg != code)
    if name != "IN":
        return True
    char = chr(code)
    negate = False
    hit = False
    for member_op, member_arg in arg:
        member = str(member_op)
        if member == "NEGATE":
            negate = True
        elif member == "LITERAL":
            hit = hit or member_arg == code
        elif member == "RANGE":
            hit = hit or member_arg[0] <= code <= member_arg[1]
        elif member == "CATEGORY":
            category = str(member_arg)
            if category.endswith("NOT_DIGIT"):
                hit = hit or not char.isdigit()
            elif category.endswith("DIGIT"):
                hit = hit or char.isdigit()
            elif category.endswith("NOT_SPACE"):
                hit = hit or not char.isspace()
            elif category.endswith("SPACE"):
                hit = hit or char.isspace()
            elif category.endswith("NOT_WORD"):
                hit = hit or not (char.isalnum() or char == "_")
            elif category.endswith("WORD"):
                hit = hit or char.isalnum() or char == "_"
            else:
                return True
        else:
            return True
    return hit != negate


def _delimiter_codes(item: Any) -> list[int] | None:
    """The characters a mandatory single-character item can match, if few.

    A literal, or a class made only of literals and ranges (``[;,:]``,
    ``[a-f]``). ``None`` for anything else -- a negated class, a category
    like ``\\s`` -- whose members cannot be listed.
    """
    op, arg = item
    name = str(op)
    if name == "LITERAL":
        return [arg]
    if name != "IN":
        return None
    codes: list[int] = []
    for member_op, member_arg in arg:
        member = str(member_op)
        if member == "LITERAL":
            codes.append(member_arg)
        elif member == "RANGE":
            low, high = member_arg
            if high - low > 255:
                return None
            codes.extend(range(low, high + 1))
        else:
            return None
        if len(codes) > 512:
            return None
    return codes or None


def _delimited(body: Any) -> bool:
    """Whether every repeat in ``body`` is fenced off by a mandatory delimiter.

    ``([a-z0-9]+-)*`` nests a repeat in a repeat, yet cannot backtrack
    exponentially: each pass must consume a ``-``, which the inner repeat
    cannot, so there is only one way to split the input. That shape -- slugs,
    dotted versions, comma lists -- is far too common in real schemas to
    refuse. It holds when the body is a plain sequence with a required
    literal, or small character class such as ``[;,:]``, none of whose
    characters its single-item repeats can match.
    """
    delimiters = [codes for item in body if (codes := _delimiter_codes(item)) is not None]
    if not delimiters:
        return False
    for op, arg in body:
        name = str(op)
        if name == "LITERAL":
            continue
        if name in ("MAX_REPEAT", "MIN_REPEAT"):
            inner = arg[2]
            if len(inner) != 1 or str(inner[0][0]) not in ("LITERAL", "NOT_LITERAL", "IN"):
                return False
            if not any(
                not any(_may_match(inner[0], code) for code in codes) for codes in delimiters
            ):
                return False
            continue
        if name in ("IN", "NOT_LITERAL", "AT"):
            continue
        return False
    return True


def _backtracks_exponentially(parsed: Any, inside_repeat: bool = False, depth: int = 0) -> bool:
    """Whether a parsed pattern has a construct that backtracks exponentially.

    Two shapes do: a repeat inside a repeat (``(a+)+``), and a repeated
    alternation whose branches can begin the same way (``(a|aa)+``). An
    alternation whose branches each start with a different literal
    (``(foo|bar)+``) is deterministic and left alone. Possessive repeats and
    atomic groups never backtrack into their body, so they end the search.
    """
    if depth > 64:
        return True
    for op, arg in parsed:
        name = str(op)
        if name in ("MAX_REPEAT", "MIN_REPEAT"):
            min_repeat, max_repeat, body = arg
            unbounded = _varies(min_repeat, max_repeat, body)
            if unbounded and inside_repeat:
                return True
            target = body
            # See through one capturing or non-capturing group: ``(x+-)*``.
            if len(body) == 1 and str(body[0][0]) == "SUBPATTERN":
                target = body[0][1][-1]
            if unbounded and _delimited(target):
                continue
            # An exact count still repeats its body many times, so an
            # ambiguous alternation inside it (``(a|a){32}``) is still judged
            # as being inside a repeat.
            repeated = inside_repeat or _is_unbounded(max_repeat)
            if _backtracks_exponentially(body, repeated, depth + 1):
                return True
        elif name in ("POSSESSIVE_REPEAT", "ATOMIC_GROUP"):
            continue
        elif name == "BRANCH":
            alternatives = arg[1]
            if inside_repeat:
                firsts = [_first_literal(alternative) for alternative in alternatives]
                if None in firsts or len(set(firsts)) != len(firsts):
                    return True
            if any(
                _backtracks_exponentially(alternative, inside_repeat, depth + 1)
                for alternative in alternatives
            ):
                return True
        elif name == "SUBPATTERN":
            if _backtracks_exponentially(arg[-1], inside_repeat, depth + 1):
                return True
        elif name in ("ASSERT", "ASSERT_NOT"):
            if _backtracks_exponentially(arg[1], inside_repeat, depth + 1):
                return True
        elif name == "GROUPREF_EXISTS":
            for branch in arg[1:]:
                if branch is not None and _backtracks_exponentially(
                    branch, inside_repeat, depth + 1
                ):
                    return True
    return False


def _collect_repeats(parsed: Any, repeats: list[Any], literals: set[int], depth: int = 0) -> None:
    """Gather the bodies of unbounded, backtracking repeats and every literal."""
    if depth > 64:
        return
    for op, arg in parsed:
        name = str(op)
        if name == "LITERAL":
            literals.add(arg)
        elif name in ("MAX_REPEAT", "MIN_REPEAT"):
            if _varies(arg[0], arg[1], arg[2]):
                repeats.append(arg[2])
            _collect_repeats(arg[2], repeats, literals, depth + 1)
        elif name == "POSSESSIVE_REPEAT":
            _collect_repeats(arg[2], [], literals, depth + 1)
        elif name == "ATOMIC_GROUP":
            _collect_repeats(arg, [], literals, depth + 1)
        elif name == "BRANCH":
            for alternative in arg[1]:
                _collect_repeats(alternative, repeats, literals, depth + 1)
        elif name == "SUBPATTERN":
            _collect_repeats(arg[-1], repeats, literals, depth + 1)
        elif name in ("ASSERT", "ASSERT_NOT"):
            _collect_repeats(arg[1], repeats, literals, depth + 1)
        elif name == "GROUPREF_EXISTS":
            for branch in arg[1:]:
                if branch is not None:
                    _collect_repeats(branch, repeats, literals, depth + 1)


def _body_may_match(body: Any, code: int) -> bool:
    """Whether a repeat's body could consume the character ``code``."""
    for item in body:
        name = str(item[0])
        if name == "AT":
            continue
        if name in ("LITERAL", "NOT_LITERAL", "IN"):
            if _may_match(item, code):
                return True
        else:
            return True
    return False


@functools.lru_cache(maxsize=1024)
def pattern_input_limit(pattern: str) -> int:
    """The longest value ``pattern`` may be run against.

    :data:`PATTERN_INPUT_MAX` for a pattern that scans its input once. Lower
    for one whose repeats can hand the same characters back and forth: each
    unbounded repeat able to match one character multiplies the work by the
    input length, as does searching from every start position when the pattern
    is not anchored. The estimate counts, for the character most repeats can
    match, how many can -- so ``^\\d+-\\d+$`` stays linear in practice but is
    counted as quadratic, which costs it nothing below 10,000 characters,
    while ``^\\w*\\w*\\w*x$`` is held to a few hundred.

    A pattern that cannot be parsed gets the full cap; it is never run.
    """
    try:
        parsed = _sre_parser.parse(pattern)
    except Exception:
        return PATTERN_INPUT_MAX
    repeats: list[Any] = []
    literals: set[int] = set()
    _collect_repeats(parsed, repeats, literals)
    if not repeats:
        return PATTERN_INPUT_MAX
    first = parsed[0] if len(parsed) else None
    anchored = (
        first is not None
        and str(first[0]) == "AT"
        and str(first[1]) in ("AT_BEGINNING", "AT_BEGINNING_STRING")
    )
    probes = {ord(char) for char in _PROBE_CHARACTERS} | literals
    degree = max(sum(_body_may_match(body, code) for body in repeats) for code in probes)
    if not anchored:
        degree += 1
    if degree <= 1:
        return PATTERN_INPUT_MAX
    return max(1, min(PATTERN_INPUT_MAX, int(_PATTERN_STEP_BUDGET ** (1 / degree))))


def unusable_pattern_reason(exc: re.error) -> str:
    """Why a pattern is not being enforced, for the warning that says so."""
    if isinstance(exc, UnsafePatternError):
        return "is unsafe to run on untrusted input"
    return "Python's re cannot compile"


@functools.lru_cache(maxsize=1024)
def compile_schema_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a JSON Schema ``pattern`` for use on caller-supplied values.

    Schemas imported from an MCP server or an agent card are stored as given,
    and their patterns are then run over arguments a model or a remote client
    chose. Python's ``re`` backtracks, so ``^(a+)+$`` against thirty
    characters stalls the event loop for seconds and doubles with each
    further character -- outside any per-call timeout, because validation
    happens before the handler is dispatched.

    Raises:
        UnsafePatternError: The pattern nests repeats in a way that can
            backtrack exponentially. Callers treat it like any other
            :class:`re.error`: the constraint is reported and not enforced.
        re.error: Python's ``re`` cannot compile the pattern.
    """
    compiled = re.compile(pattern)
    try:
        parsed = _sre_parser.parse(pattern)
    except Exception:  # pragma: no cover - compiled above, so it parses
        return compiled
    if _backtracks_exponentially(parsed):
        raise UnsafePatternError(
            "nested or ambiguous repetition can take exponential time; "
            "rewrite it without a repeat inside a repeat"
        )
    return compiled

__all__ = [
    "HealthMetrics",
    "MCPTransport",
    "check_json_constraints",
    "check_mcp_endpoint",
    "describe_path",
    "is_http_url",
    "json_identity_key",
    "reject_newlines",
    "resolve_mcp_transport",
    "resolve_numeric_bounds",
    "schema_declares_null",
]


def describe_path(path: str) -> str:
    """Name the thing a validation message is about.

    Every path here is a parameter's, save one: the executor validates the
    argument object *itself* against its root schema's assertions, and that
    path is empty. ``Parameter ''`` names nothing a caller can act on.
    """
    return f"Parameter '{path}'" if path else "The arguments object"


#: The string ``format``s dotfetch emits itself, mapped to the Python type each
#: one is reconstructed into. Deliberately not every format the spec names:
#: ``format`` is an *annotation* by default in JSON Schema, and enforcing
#: ``email``/``uri``/``hostname`` on an imported schema that uses them loosely
#: would reject calls that work. These four are different — dotfetch emits them
#: precisely because the handler's annotation demands them, so a string that
#: doesn't parse is a call the handler cannot serve.
RECONSTRUCTED_STRING_FORMATS: dict[str, Any] = {
    "date-time": datetime,
    "date": date,
    "time": time,
    "uuid": uuid.UUID,
}

_FORMAT_ADAPTERS: dict[str, Any] = {}


def _format_adapter(fmt: str) -> Any:
    """A memoized ``TypeAdapter`` for one reconstructed string format.

    The *same* parser reconstruction uses, so validation and reconstruction
    agree by construction: previously a malformed ``date-time`` passed
    validation (which read only the JSON type), failed to reconstruct, and the
    fallback handed a `str` to a handler annotated ``datetime`` — reported as
    a success.
    """
    if fmt in _FORMAT_ADAPTERS:
        return _FORMAT_ADAPTERS[fmt]
    python_type = RECONSTRUCTED_STRING_FORMATS.get(fmt)
    if python_type is None:
        return None
    try:
        from pydantic import TypeAdapter

        adapter = TypeAdapter(python_type)
    except Exception:  # noqa: BLE001 - never let this break validation
        adapter = None
    _FORMAT_ADAPTERS[fmt] = adapter
    return adapter


def check_json_constraints(value: Any, schema: dict[str, Any], path: str) -> str | None:
    """Enforce the JSON-Schema constraint keywords, or ``None`` if all hold.

    Covers what Pydantic actually emits for constrained fields and what
    dotfetch's own introspection emits: numeric bounds, string length and
    pattern, and array/object length and uniqueness. Keywords whose value is
    the wrong shape are ignored rather than raising — a malformed schema
    should not turn every call into a validation error.

    Each family applies only to values of its own JSON type, as the spec
    requires: ``{"minimum": 5}`` constrains numbers and says nothing about a
    string. That is why this lives here rather than being re-expressed as
    Pydantic metadata in the framework bridge — ``Annotated[Any, Ge(5)]``
    rejects ``"x"``, which the schema permits, so the bridge shares this
    implementation instead of approximating it.
    """
    if isinstance(value, bool):
        return None  # bool is an int subclass; numeric bounds don't apply

    if isinstance(value, (int, float)):
        lower, upper, excl_lower, excl_upper = resolve_numeric_bounds(schema)
        for bound, ok, describe in (
            (lower, lambda v, b: v >= b, "at least"),
            (upper, lambda v, b: v <= b, "at most"),
            (excl_lower, lambda v, b: v > b, "greater than"),
            (excl_upper, lambda v, b: v < b, "less than"),
        ):
            if bound is not None and not ok(value, bound):
                return f"{describe_path(path)} must be {describe} {bound}"
        multiple = schema.get("multipleOf")
        if isinstance(multiple, (int, float)) and not isinstance(multiple, bool) and multiple > 0:
            # Decimal, not ``%``: binary floats make ``0.3 % 0.1`` ≈ 0.1, so a
            # schema-valid JSON number would be rejected. Going through
            # ``str`` gives the decimal the value was written as.
            try:
                divisible = Decimal(str(value)) % Decimal(str(multiple)) == 0
            except (ArithmeticError, ValueError):  # inf/nan and friends
                divisible = True
            if not divisible:
                return f"{describe_path(path)} must be a multiple of {multiple}"

    if isinstance(value, str):
        min_length = schema.get("minLength")
        if isinstance(min_length, int) and not isinstance(min_length, bool):
            if len(value) < min_length:
                return f"{describe_path(path)} must be at least {min_length} characters"
        max_length = schema.get("maxLength")
        if isinstance(max_length, int) and not isinstance(max_length, bool):
            if len(value) > max_length:
                return f"{describe_path(path)} must be at most {max_length} characters"
        pattern = schema.get("pattern")
        if isinstance(pattern, str) and pattern:
            limit = pattern_input_limit(pattern)
            if len(value) > limit:
                # Refused, not skipped: an unchecked value would be let
                # through, and matching one this long is the cost the cap
                # exists to avoid.
                return (
                    f"{describe_path(path)} is too long to check against its pattern "
                    f"(more than {limit} characters)"
                )
            try:
                matches = compile_schema_pattern(pattern).search(value) is not None
            except re.error as exc:
                # Fail open: a pattern Python's ``re`` can't compile is often
                # a valid ECMA-262 one (``\p{L}``), and rejecting every value
                # would break a tool whose schema is fine everywhere else.
                # Logged because the constraint is then silently unenforced —
                # without this the schema's author gets no signal at all.
                logger.warning(
                    "Parameter '%s' declares a pattern %r that %s (%s); "
                    "the constraint is not enforced.",
                    path,
                    pattern,
                    unusable_pattern_reason(exc),
                    exc,
                )
                matches = True
            if not matches:
                return f"{describe_path(path)} must match pattern {pattern!r}"
        fmt = schema.get("format")
        if isinstance(fmt, str) and fmt in RECONSTRUCTED_STRING_FORMATS:
            adapter = _format_adapter(fmt)
            if adapter is not None:
                try:
                    adapter.validate_python(value)
                except Exception:  # noqa: BLE001 - any parse failure is a reject
                    return f"{describe_path(path)} must be a valid {fmt} string"

    if isinstance(value, list):
        min_items = schema.get("minItems")
        if isinstance(min_items, int) and not isinstance(min_items, bool):
            if len(value) < min_items:
                return f"{describe_path(path)} must have at least {min_items} items"
        max_items = schema.get("maxItems")
        if isinstance(max_items, int) and not isinstance(max_items, bool):
            if len(value) > max_items:
                return f"{describe_path(path)} must have at most {max_items} items"
        if schema.get("uniqueItems") is True:
            # Keyed by JSON identity, not Python equality: ``True == 1`` in
            # Python, but JSON Schema compares types before values, so
            # ``[1, true]`` is two distinct items rather than a duplicate.
            # The keys are hashable, so this is a set rather than a scan.
            seen: set[Any] = set()
            unhashable: list[Any] = []
            for item in value:
                key = json_identity_key(item)
                try:
                    if key in seen:
                        return f"{describe_path(path)} must not contain duplicate items"
                    seen.add(key)
                except TypeError:  # a non-JSON value that isn't hashable
                    if key in unhashable:
                        return f"{describe_path(path)} must not contain duplicate items"
                    unhashable.append(key)

    if isinstance(value, dict):
        # A Pydantic ``dict`` field constrained with ``Field(min_length=1)``
        # emits these, so they arrive inside the inlined mapping schemas —
        # and checking only numbers, strings and arrays let an empty or
        # oversized mapping through to the handler.
        min_properties = schema.get("minProperties")
        if isinstance(min_properties, int) and not isinstance(min_properties, bool):
            if len(value) < min_properties:
                return f"{describe_path(path)} must have at least {min_properties} properties"
        max_properties = schema.get("maxProperties")
        if isinstance(max_properties, int) and not isinstance(max_properties, bool):
            if len(value) > max_properties:
                return f"{describe_path(path)} must have at most {max_properties} properties"

    return None


def null_validates_against(schema: Any) -> bool:
    """Whether ``null`` satisfies ``schema`` — a matching question, not a
    declaring one.

    Distinct from :func:`schema_declares_null`, which asks whether an author
    gave ``null`` a meaning worth preserving. Here a schema that simply never
    forbids null admits it: ``{}`` validates everything, and a constraint-only
    ``{"minimum": 5}`` names no type at all — numeric keywords apply only to
    numbers, so they assert nothing about ``null``.

    Used to count ``oneOf`` branches, where the spec's "exactly one" is
    decided by what matches rather than by what is declared.
    """
    if schema is True:
        return True
    if not isinstance(schema, dict):
        # ``False`` (validates nothing) and any non-schema value.
        return False
    if not schema:
        return True
    # ``const``/``enum`` pin the value outright, whatever the type says.
    if "const" in schema:
        return schema["const"] is None
    enum_values = schema.get("enum")
    if isinstance(enum_values, list) and enum_values:
        return None in enum_values
    declared = schema.get("type")
    if isinstance(declared, str):
        if declared != "null":
            return False
    elif isinstance(declared, list) and "null" not in declared:
        return False
    # Either no ``type`` or one naming null. Every remaining keyword family
    # is typed — numeric bounds, string lengths, array and object shape — so
    # none of them can reject a null. Combinators still can.
    any_of = schema.get("anyOf")
    if isinstance(any_of, list) and any_of:
        if not any(null_validates_against(branch) for branch in any_of):
            return False
    one_of = schema.get("oneOf")
    if isinstance(one_of, list) and one_of:
        if sum(1 for branch in one_of if null_validates_against(branch)) != 1:
            return False
    all_of = schema.get("allOf")
    if isinstance(all_of, list) and all_of:
        if not all(null_validates_against(branch) for branch in all_of):
            return False
    return True


def schema_declares_null(prop: Any) -> bool:
    """Whether an explicit ``null`` for this property is a value to keep.

    Callers — the executor's argument normalization and the framework
    ``ToolSpec`` path — are deciding between passing a caller-supplied
    ``None`` through and dropping it as strict mode's "not provided"
    placeholder so the handler's own default applies. The right rule turns
    out to be exactly one question: **keep it iff the executor would accept
    it**, which is :func:`null_validates_against`. Keep a null the schema
    admits and the call is the one the caller asked for; drop one it forbids
    and the default applies instead of a validation error.

    This began as a separate, narrower reading — "did the author *declare*
    null meaningful", where a schema that merely failed to forbid null didn't
    count. That distinction cost more than it bought. It needed a fresh patch
    for each new spelling and still got dotfetch's own emission wrong: an
    optional ``Literal["a", None]`` emits ``{"enum": ["a", null]}`` with no
    ``type`` at all, and the declaring reading dropped an explicitly supplied
    ``None``, handing the handler its default instead. It also read a nullable
    ``anyOf`` as nullable while a sibling ``allOf`` forbade null. The matching
    question answers both structurally, because it composes instead of
    laddering. Kept as a distinct name because it is what the *callers* are
    asking (PR #381 review).
    """
    return null_validates_against(prop)


def _numeric(value: Any) -> float | int | None:
    """``value`` when it is a JSON number, else ``None`` (booleans excluded)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return None


def resolve_numeric_bounds(schema: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
    """A schema's bounds as ``(min, max, exclusiveMin, exclusiveMax)``.

    Two JSON Schema dialects spell exclusivity differently and both reach this
    library. Modern drafts give ``exclusiveMinimum`` a *number*; draft-04 —
    which is what OpenAPI 3.0 emits, and OpenAPI/MCP import is a supported way
    to register a tool — gives it a *boolean* that promotes ``minimum`` to an
    exclusive bound. Reading only the modern form left the boolean ignored and
    the bound applied inclusively, so ``{"minimum": 5, "exclusiveMinimum":
    true}`` accepted ``5``.

    Lives here, beside :func:`json_identity_key`, for the same reason: the
    executor's validator and the framework args-model bridge must read a bound
    identically, or a framework accepts what the engine rejects.
    """
    lower = _numeric(schema.get("minimum"))
    upper = _numeric(schema.get("maximum"))
    excl_lower = schema.get("exclusiveMinimum")
    excl_upper = schema.get("exclusiveMaximum")

    if isinstance(excl_lower, bool):
        excl_lower, lower = (lower, None) if excl_lower else (None, lower)
    else:
        excl_lower = _numeric(excl_lower)
    if isinstance(excl_upper, bool):
        excl_upper, upper = (upper, None) if excl_upper else (None, upper)
    else:
        excl_upper = _numeric(excl_upper)

    return lower, upper, excl_lower, excl_upper


def json_identity_key(value: Any) -> Any:
    """A hashable key equal for exactly the values JSON Schema calls equal.

    Used to enforce ``uniqueItems``. Plain Python equality gets this wrong in
    one specific, reachable way: ``True == 1``, so ``[1, true]`` — two
    distinct instance values in JSON Schema, which compares types before
    values — looked like a duplicate and was rejected. Tagging each value with
    its JSON type separates the two while leaving ``1`` and ``1.0`` equal, as
    JSON Schema requires of numbers.

    Containers are keyed recursively so the same distinction holds inside them
    (``[[1]]`` and ``[[true]]`` are different), and the result is hashable, so
    callers can use a ``set`` rather than a quadratic scan.

    Lives here rather than beside either caller because the executor's
    validator and the framework args-model bridge must agree on it: a
    disagreement means a framework accepts a payload the engine then rejects.
    """
    if isinstance(value, bool):
        # Checked before int — ``bool`` subclasses it.
        return ("boolean", value)
    if isinstance(value, (int, float)):
        return ("number", value)
    if isinstance(value, str):
        return ("string", value)
    if value is None:
        return ("null", None)
    if isinstance(value, (list, tuple)):
        return ("array", tuple(json_identity_key(item) for item in value))
    if isinstance(value, dict):
        return (
            "object",
            tuple(sorted(((k, json_identity_key(v)) for k, v in value.items()), key=lambda kv: kv[0])),
        )
    # Not a JSON value at all (a handler default, say). Fall back to the value
    # itself; an unhashable one makes the caller drop to an equality scan.
    return ("other", value)


def reject_newlines(value: str | None) -> str | None:
    """Reject newline characters in identifier fields.

    Pydantic v2's Rust regex engine treats ``$`` as end-of-line rather than
    end-of-string, so a ``pattern=r"^...$"`` would accept ``"valid_name\\n"``.
    Attaching this as a reusable ``field_validator`` to every identifier field
    closes that bypass with a single, shared definition.
    """
    if isinstance(value, str) and ("\n" in value or "\r" in value):
        raise ValueError("Value cannot contain newline characters")
    return value


#: Transports an MCP server config can name: ``stdio`` spawns a local
#: subprocess; ``streamable_http`` (current spec) and ``sse`` (legacy) connect
#: to a remote server by URL.
MCPTransport = Literal["stdio", "streamable_http", "sse"]


def is_http_url(url: str) -> bool:
    """Whether ``url`` has an ``http`` or ``https`` scheme."""
    scheme = url.split("://", 1)[0].lower() if "://" in url else ""
    return scheme in ("http", "https")


def check_mcp_endpoint(
    name: str, command: list[str], url: str | None, transport: str | None
) -> None:
    """Raise ``ValueError`` unless exactly one endpoint is set and ``transport`` fits it."""
    has_command, has_url = bool(command), bool(url)
    if has_command == has_url:
        raise ValueError(
            f"MCP server '{name}': give exactly one of 'command' (local stdio "
            "server) or 'url' (remote HTTP server)."
        )
    if transport == "stdio" and not has_command:
        raise ValueError(f"MCP server '{name}': transport 'stdio' requires 'command'.")
    if transport in ("streamable_http", "sse") and not has_url:
        raise ValueError(f"MCP server '{name}': transport '{transport}' requires 'url'.")
    if has_url and not is_http_url(url or ""):
        raise ValueError(f"MCP server '{name}': 'url' must be an http(s) URL, got {url!r}.")


def resolve_mcp_transport(command: list[str], transport: MCPTransport | None) -> MCPTransport:
    """The transport an MCP server uses, inferred from its endpoint when unset."""
    if transport is not None:
        return transport
    return "stdio" if command else "streamable_http"


class HealthMetrics(BaseModel):
    """Runtime health fields shared by tools and MCP servers.

    Subclasses add the metrics specific to what they track (per-call latency
    and circuit-breaker state for tools; connection counts and availability for
    MCP servers).
    """

    success_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    consecutive_failures: int = Field(default=0)
    last_success: datetime | None = None
    last_failure: datetime | None = None
