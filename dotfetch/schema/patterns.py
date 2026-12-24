"""Running a schema's ``pattern`` on input nobody has vetted.

Schemas imported from an MCP server or an agent card are stored as given, and
their patterns are then matched against arguments a model or a remote client
chose, on the event loop and before any per-call timeout applies. Python's
``re`` backtracks, so there ``^(a+)+$`` against thirty characters takes seconds
and doubles with each further one.

Pydantic already ships a regex engine that does not backtrack (Rust's ``regex``
crate), so that is what runs a pattern whenever it can. It has no lookaround
or backreferences; patterns using those fall back to ``re``, and only if a
static analysis finds nothing exponential in them.

Either way the input length is capped at what the pattern can afford, by
:func:`pattern_input_limit`.

The two engines agree on everyday patterns. Where they do not, ``$`` matches
only at the very end, as JSON Schema has it, where ``re`` also allows a newline
after it; and a few characters are classed differently (``re`` counts ``²`` as
``\\w``, Rust the zero-width joiner).

The analysis reads the parse tree of CPython's private ``re._parser``. A tree
with anything in it this module does not recognise is treated as no tree at
all: the linear engine still runs the pattern, and ``re`` is not trusted to.
"""

from __future__ import annotations

import functools
import math
import re
from typing import Any

from pydantic_core import SchemaError, SchemaValidator, ValidationError, core_schema

try:  # Python 3.11+
    from re import _constants as _sre_constants  # ty: ignore[missing-module-member]
    from re import _parser as _sre_parser  # ty: ignore[missing-module-member]
except ImportError:  # pragma: no cover - Python 3.10
    import sre_constants as _sre_constants  # type: ignore[no-redef]
    import sre_parse as _sre_parser  # type: ignore[no-redef]

#: Longest string a schema ``pattern`` is run against. Past it the value is
#: refused rather than matched: even a well-behaved pattern costs time in
#: proportion to its input, and nothing a tool call legitimately carries in a
#: pattern-constrained field is this long.
PATTERN_INPUT_MAX = 10_000

#: Longest pattern worth compiling. Compiling costs time and memory in
#: proportion to it, and the pattern may come from a remote server.
PATTERN_SOURCE_MAX = 20_000

#: Steps one check may cost in the worst case, for each engine: about a tenth
#: of a second.
_LINEAR_STEP_BUDGET = 5_000_000
_BACKTRACKING_STEP_BUDGET = 10_000_000

#: Ways a pattern's bounded choices may combine before it counts as
#: exponential, as a power of two: ``(a?){30}`` has thirty.
_MAX_CHOICE_BITS = 20.0

#: A repeat this large or larger is treated as unbounded when judging a
#: pattern: ``(a{1,99}){1,99}`` backtracks like ``(a+)+`` for any input that
#: matters.
_UNBOUNDED_REPEAT = 16

#: Every kind of node the analysis knows, other than the repeats and groups it
#: looks inside.
_LEAVES = frozenset(
    {"LITERAL", "NOT_LITERAL", "IN", "ANY", "ANY_ALL", "AT", "GROUPREF", "FAILURE"}
)
_REPEATS = frozenset({"MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"})
_GROUPS = frozenset(
    {"SUBPATTERN", "ATOMIC_GROUP", "BRANCH", "ASSERT", "ASSERT_NOT", "GROUPREF_EXISTS"}
)

#: Characters the degree estimate tries, alongside every literal the pattern
#: itself names: one from each class a real pattern is likely to repeat.
_PROBE_CHARACTERS = "aZ0 \n\t-_./@:,;=+#\"'\\é\x00"

#: Spellings that mean one thing to ``re`` and another to Rust: set operations
#: and nested classes inside ``[...]``, a class that opens with a literal ``]``,
#: and ``\\<``/``\\>`` (word boundaries). Matched with every escape replaced by
#: a plain character.
_AMBIGUOUS_SYNTAX = re.compile(r"&&|--|~~|\[[^\]]*\[|\[\^?\]")


class UnsafePatternError(re.error):
    """A schema ``pattern`` that can take exponential time to evaluate.

    A subclass of :class:`re.error` on purpose: every caller already treats a
    pattern that cannot be compiled as "not enforced, and say so", and a
    pattern that is unsafe to run belongs in exactly that bucket.
    """


class SchemaPattern:
    """A schema pattern compiled for untrusted input."""

    __slots__ = ("limit", "linear", "pattern", "_match")

    def __init__(self, pattern: str, match: Any, *, linear: bool, limit: int) -> None:
        self.pattern = pattern
        #: Whether the engine running it is free of backtracking.
        self.linear = linear
        #: The longest value it may be run against.
        self.limit = limit
        self._match = match

    def search(self, value: str) -> bool:
        """Whether the pattern matches anywhere in ``value``.

        Callers check :attr:`limit` first, to refuse a value that is too long
        with a message that says so.
        """
        return bool(self._match(value))


def _linear_matcher(pattern: str) -> Any:
    """``pattern`` on the non-backtracking engine, or ``None`` if it cannot run there."""
    unescaped = re.sub(r"\\.", "x", pattern, flags=re.DOTALL)
    if _AMBIGUOUS_SYNTAX.search(unescaped) or re.search(r"(?<!\\)(?:\\\\)*\\[<>]", pattern):
        return None
    # ``\\Z`` is ``\\z`` in every engine but Python's.
    translated = re.sub(
        r"\\(.)", lambda m: r"\z" if m.group(1) == "Z" else m.group(0), pattern, flags=re.DOTALL
    )
    try:
        validator = SchemaValidator(core_schema.str_schema(pattern=translated))
    except SchemaError:
        return None

    def matches(value: str) -> bool:
        try:
            validator.validate_python(value)
        except ValidationError:
            return False
        return True

    return matches


# ---------------------------------------------------------------------------
# Cost on the linear engine
# ---------------------------------------------------------------------------

_SIZE_MAX = 10**9


def _children(item: Any) -> list[Any]:
    """The sub-patterns an item runs as alternatives or in place."""
    op, arg = item
    name = str(op)
    if name == "SUBPATTERN":
        return [arg[-1]]
    if name == "ATOMIC_GROUP":
        return [arg]
    if name == "BRANCH":
        return list(arg[1])
    if name in ("ASSERT", "ASSERT_NOT"):
        return [arg[1]]
    if name == "GROUPREF_EXISTS":
        return [branch for branch in arg[1:] if branch is not None]
    return []


def _copies(min_repeat: Any, max_repeat: Any) -> int:
    """How many copies of its body a repeat is compiled into."""
    if max_repeat is _sre_constants.MAXREPEAT:
        return max(1, int(min_repeat) + 1)
    return max(1, int(max_repeat))


def _size(parsed: Any, depth: int = 0) -> int:
    """How many positions a pattern has once its counted repeats are written out."""
    if depth > 64:
        return _SIZE_MAX
    total = 0
    for op, arg in parsed:
        if str(op) in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"):
            total += _copies(arg[0], arg[1]) * _size(arg[2], depth + 1)
        else:
            total += 1 + sum(_size(child, depth + 1) for child in _children((op, arg)))
        if total >= _SIZE_MAX:
            return _SIZE_MAX
    return total


def _active(parsed: Any, floating: bool, depth: int = 0) -> int:
    """An upper bound on how many positions can be live at one input character.

    The linear engine's cost is that times the input length. A counted repeat
    of a fixed-width body is at one count at a time -- as long as where it
    began is known, which it is not after a variable-width item or in a
    pattern that may start anywhere (``floating``).
    """
    if depth > 64:
        return _SIZE_MAX
    total = 1
    for item in parsed:
        op, arg = item
        name = str(op)
        if name in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"):
            if floating or not _fixed_width(arg[2]):
                total += _copies(arg[0], arg[1]) * _size(arg[2], depth + 1)
            else:
                total += _active(arg[2], False, depth + 1)
            floating = floating or arg[0] != arg[1] or not _fixed_width(arg[2])
        else:
            children = _children(item)
            total += 1 + sum(_active(child, floating, depth + 1) for child in children)
            floating = floating or any(not _fixed_width(child) for child in children)
            if name == "BRANCH" and len({_width(child) for child in children}) > 1:
                floating = True
        if total >= _SIZE_MAX:
            return _SIZE_MAX
    return total


def _width(body: Any) -> Any:
    try:
        return body.getwidth()
    except Exception:
        return None


def _anchored(parsed: Any) -> bool:
    first = parsed[0] if len(parsed) else None
    return (
        first is not None
        and str(first[0]) == "AT"
        and str(first[1]) in ("AT_BEGINNING", "AT_BEGINNING_STRING")
    )


def _linear_limit(pattern: str, parsed: Any) -> int:
    """The input length ``_LINEAR_STEP_BUDGET`` pays for on the linear engine."""
    if parsed is not None:
        cost = _active(parsed, floating=not _anchored(parsed))
    else:
        # Only Rust can read it (``\\p{L}``), so there is no parse tree to
        # measure: assume every counted repeat is nested in the others.
        cost = 1
        for count in re.findall(r"\{(?:[0-9]*,)?([0-9]+)\}", pattern):
            cost = min(_SIZE_MAX, cost * max(1, int(count[:9])))
    return max(1, min(PATTERN_INPUT_MAX, _LINEAR_STEP_BUDGET // cost))


# ---------------------------------------------------------------------------
# Analysis for the backtracking engine
# ---------------------------------------------------------------------------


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
    """Whether a large repeat can split its input more than one way.

    It can -- unless it is an exact count of a fixed-width body, such as
    ``[0-9a-f]{32}``, which always consumes the same characters and so offers
    nothing to backtrack over.
    """
    if not _is_unbounded(max_repeat):
        return False
    return not (min_repeat == max_repeat and _fixed_width(body))


def _first_literal(alternative: Any, ignore_case: bool) -> Any:
    """The literal an alternative must start with, or ``None`` if it has none."""
    for op, arg in alternative:
        if op is _sre_constants.LITERAL:
            return chr(arg).casefold() if ignore_case else chr(arg)
        if op is _sre_constants.SUBPATTERN:
            return _first_literal(arg[-1], ignore_case or bool(arg[1] & re.IGNORECASE))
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


def _delimited(body: Any, ignore_case: bool) -> bool:
    """Whether a repeated ``body`` can only be split one way.

    ``([a-z0-9]+-)*`` nests a repeat in a repeat, yet cannot backtrack
    exponentially: each pass must consume a ``-``, which the inner repeat
    cannot, so there is only one way to divide the input. That shape -- slugs,
    dotted versions, comma lists -- is common in real schemas.

    It holds when the body is a plain sequence of single-character items in
    which some required ones -- the delimiters -- can be matched by none of the
    repeats, and at most one repeat lies between one delimiter and the next.
    Both halves matter, and "next" goes round the end of the body into the
    following pass: ``(a*-a*)*`` has a delimiter no repeat can match, but two
    repeats meet between passes and can share the characters out between them
    in as many ways as there are characters.
    """
    if ignore_case:
        return False
    repeats: list[Any] = []
    for op, arg in body:
        name = str(op)
        if name in ("MAX_REPEAT", "MIN_REPEAT"):
            inner = arg[2]
            if len(inner) != 1 or str(inner[0][0]) not in ("LITERAL", "NOT_LITERAL", "IN"):
                return False
            repeats.append(inner[0])
        elif name not in ("LITERAL", "IN", "NOT_LITERAL", "AT"):
            return False

    layout = ""
    for item in body:
        if str(item[0]) in ("MAX_REPEAT", "MIN_REPEAT"):
            layout += "r"
        elif (codes := _delimiter_codes(item)) is not None and not any(
            _may_match(repeat, code) for repeat in repeats for code in codes
        ):
            layout += "|"
    if "|" not in layout:
        return False
    first = layout.index("|")
    around = layout[first:] + layout[:first]
    return all(segment.count("r") <= 1 for segment in around.split("|"))


def _choice_bits(parsed: Any, ignore_case: bool, depth: int = 0) -> float:
    """How many ways a failing match can be retried, as a power of two.

    Infinite for the shapes that grow with the input: a repeat inside a large
    repeat (``(a+)+``), and a repeated alternation whose branches can begin the
    same way (``(a|aa)+``). Finite for a fixed number of optional pieces, which
    still multiply: ``(a?){30}`` has 2**30 ways. A possessive repeat or atomic
    group is not re-entered once it has matched, so its choices count once.
    """
    if depth > 64:
        return math.inf
    bits = 0.0
    for op, arg in parsed:
        name = str(op)
        if name in ("MAX_REPEAT", "MIN_REPEAT"):
            low, high, body = arg
            target = body
            fold = ignore_case
            # See through one capturing or non-capturing group: ``(x+-)*``.
            if len(body) == 1 and str(body[0][0]) == "SUBPATTERN":
                target = body[0][1][-1]
                fold = fold or bool(body[0][1][1] & re.IGNORECASE)
            inner = _choice_bits(body, ignore_case, depth + 1)
            if not _fixed_width(body):
                inner = max(inner, 1.0)
            if _is_unbounded(high):
                if inner and not _delimited(target, fold):
                    return math.inf
                if low == high and not _fixed_width(body) and not _delimited(target, fold):
                    return math.inf
            else:
                bits += math.log2(high - low + 1) + high * inner
        elif name == "BRANCH":
            firsts = [_first_literal(alternative, ignore_case) for alternative in arg[1]]
            if None in firsts or len(set(firsts)) != len(firsts):
                bits += math.log2(max(2, len(firsts)))
            bits += max(_choice_bits(a, ignore_case, depth + 1) for a in arg[1])
        elif name == "SUBPATTERN":
            fold = ignore_case or bool(arg[1] & re.IGNORECASE)
            bits += _choice_bits(arg[-1], fold, depth + 1)
        elif name == "POSSESSIVE_REPEAT":
            bits += _choice_bits(arg[2], ignore_case, depth + 1)
        elif name in ("ASSERT", "ASSERT_NOT", "ATOMIC_GROUP", "GROUPREF_EXISTS"):
            bits += sum(_choice_bits(c, ignore_case, depth + 1) for c in _children((op, arg)))
        if bits > _MAX_CHOICE_BITS:
            return math.inf
    return bits


def _collect_repeats(
    parsed: Any, repeats: list[Any], literals: set[int], times: int = 1, depth: int = 0
) -> None:
    """Gather the bodies of large, backtracking repeats and every literal.

    A repeat inside ``(...){1,5}`` counts five times. A backreference costs a
    scan of what it refers to, so it counts as a repeat of anything, and a
    possessive repeat is still scanned from every start position.
    """
    if depth > 64:
        return
    for op, arg in parsed:
        name = str(op)
        if name == "LITERAL":
            literals.add(arg)
        elif name == "GROUPREF":
            repeats.append([(_sre_constants.ANY_ALL, None)])
        elif name in ("MAX_REPEAT", "MIN_REPEAT"):
            if _varies(arg[0], arg[1], arg[2]):
                repeats.extend([arg[2]] * times)
            within = 1 if _is_unbounded(arg[1]) else max(1, min(_UNBOUNDED_REPEAT, int(arg[1])))
            _collect_repeats(
                arg[2], repeats, literals, min(_UNBOUNDED_REPEAT, times * within), depth + 1
            )
        elif name == "POSSESSIVE_REPEAT":
            repeats.append(arg[2])
            _collect_repeats(arg[2], repeats, literals, times, depth + 1)
        else:
            for child in _children((op, arg)):
                _collect_repeats(child, repeats, literals, times, depth + 1)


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


def _backtracking_limit(parsed: Any) -> int:
    """The input length ``_BACKTRACKING_STEP_BUDGET`` pays for on ``re``.

    A pattern that is not exponential can still be polynomial:
    ``(?=x)\\w*\\w*\\w*y`` is cubic. Each large repeat able to match one
    character multiplies the work by the input length, as does searching from
    every start position when the pattern is not anchored. The estimate counts,
    for the character most repeats can match, how many can.
    """
    repeats: list[Any] = []
    literals: set[int] = set()
    _collect_repeats(parsed, repeats, literals)
    probes = {ord(char) for char in _PROBE_CHARACTERS} | literals
    degree = max(sum(_body_may_match(body, code) for body in repeats) for code in probes)
    if not _anchored(parsed):
        degree += 1
    # The ways its bounded choices combine multiply every one of those steps.
    budget = _BACKTRACKING_STEP_BUDGET / 2 ** _choice_bits(parsed, bool(_flags(parsed)))
    return max(1, min(PATTERN_INPUT_MAX, int(max(1.0, budget) ** (1 / max(1, degree)))))


def _flags(parsed: Any) -> int:
    """The pattern's global ``IGNORECASE`` flag, set by an inline ``(?i)``."""
    return int(parsed.state.flags & re.IGNORECASE)


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def _understood(parsed: Any, depth: int = 0) -> bool:
    """Whether every node of a parse tree is of a kind and shape known here.

    An unknown node would otherwise add nothing to the estimates, and so make
    a dangerous pattern look safe.
    """
    if depth > 64:
        return True  # past what the analysis reads; it assumes the worst there
    for item in parsed:
        op, arg = item
        name = str(op)
        if name in _REPEATS:
            low, high, body = arg
            if not (isinstance(low, int) and isinstance(high, int)):
                return False
            if not _understood(body, depth + 1):
                return False
        elif name in _GROUPS:
            if name == "SUBPATTERN" and not isinstance(arg[1], int):
                return False
            if not all(_understood(child, depth + 1) for child in _children(item)):
                return False
        elif name not in _LEAVES:
            return False
    return True


def _parse(pattern: str) -> Any:
    """The parse tree of ``pattern``, or ``None`` if there is none to rely on."""
    try:
        parsed = _sre_parser.parse(pattern)
        return parsed if _understood(parsed) else None
    except (re.error, RecursionError, OverflowError, ValueError):
        return None
    except (AttributeError, IndexError, TypeError):  # a shape this does not know
        return None


@functools.lru_cache(maxsize=128)
def compile_schema_pattern(pattern: str) -> SchemaPattern:
    """Compile a JSON Schema ``pattern`` for use on caller-supplied values.

    Raises:
        UnsafePatternError: The pattern needs Python's backtracking engine and
            can take exponential time there, or is too long to compile.
            Callers treat it like any other :class:`re.error`: the constraint
            is reported and not enforced.
        re.error: Neither engine can compile the pattern.
    """
    if len(pattern) > PATTERN_SOURCE_MAX:
        raise UnsafePatternError(f"the pattern is longer than {PATTERN_SOURCE_MAX} characters")
    parsed = _parse(pattern)
    # A possessive repeat or atomic group is accepted by Rust as something else.
    if parsed is None or not re.search(r"[*+?}]\+|\(\?>", pattern):
        matcher = _linear_matcher(pattern)
        if matcher is not None:
            return SchemaPattern(
                pattern, matcher, linear=True, limit=_linear_limit(pattern, parsed)
            )
    compiled = re.compile(pattern)
    if parsed is None:
        raise UnsafePatternError("its worst case cannot be worked out on this Python")
    if _choice_bits(parsed, bool(_flags(parsed))) == math.inf:
        raise UnsafePatternError(
            "nested or ambiguous repetition can take exponential time; "
            "rewrite it without a repeat inside a repeat"
        )
    return SchemaPattern(
        pattern, compiled.search, linear=False, limit=_backtracking_limit(parsed)
    )


def pattern_input_limit(pattern: str) -> int:
    """The longest value ``pattern`` may be run against.

    :data:`PATTERN_INPUT_MAX` for an ordinary pattern, less for one whose
    worst case costs more per character. A pattern that cannot be compiled
    gets the full cap; it is never run.
    """
    try:
        return compile_schema_pattern(pattern).limit
    except re.error:
        return PATTERN_INPUT_MAX


def unusable_pattern_reason(exc: re.error) -> str:
    """Why a pattern is not being enforced, for the warning that says so."""
    if isinstance(exc, UnsafePatternError):
        return "is unsafe to run on untrusted input"
    return "Python cannot compile"
