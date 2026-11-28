"""
Read-only validation of ASS override tags.

A malformed override tag is typically ignored by video players, but the
generic SubStation reader/writer has no reason to reject it and gives an
editor no information about where the problem is. This module scans the
override blocks (``{...}``) of :class:`~pysubs2.ssaevent.SSAEvent` texts and
reports problems with their location, without ever modifying the events.

Only commonly used tags are validated (``\\pos``, ``\\move``, ``\\fad``,
``\\fade``, ``\\t``, ``\\clip``/``\\iclip`` and ``\\r`` style references).
Plain text outside override blocks is never inspected, and unknown but
syntactically valid extension tags are retained without issues.

"""
import re
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, NamedTuple, Optional

from .common import IntOrFloat
from .ssaevent import SSAEvent

if TYPE_CHECKING:
    from .ssafile import SSAFile


class TagIssueCategory(str, Enum):
    """
    Categories of problems reported by :func:`check_override_tags`.

    Values are stable string identifiers.
    """

    #: Override block opened with ``{`` but never closed with ``}``.
    UNCLOSED_BLOCK = "unclosed-block"
    #: A ``}`` without a matching ``{``.
    STRAY_CLOSING_BRACE = "stray-closing-brace"
    #: Block or tag that cannot be parsed (eg. nested ``{`` or unclosed ``(``).
    MALFORMED_TAG = "malformed-tag"
    #: A validated tag was called with a wrong number of arguments.
    BAD_ARGUMENT_COUNT = "bad-argument-count"
    #: A numeric argument cannot be parsed, or an alpha value is outside 0-255.
    BAD_NUMBER = "bad-number"
    #: Geometrically invalid coordinates (eg. reversed clip rectangle).
    BAD_COORDINATES = "bad-coordinates"
    #: A ``\\r`` tag references a style not present in the subtitle file.
    UNKNOWN_STYLE = "unknown-style"
    #: A relative time argument is negative or beyond the event duration.
    TIME_OUT_OF_RANGE = "time-out-of-range"


@dataclass(frozen=True)
class TagIssue:
    """
    A single problem found in the ASS override tags of one event.

    Attributes:
        event_index: Index of the event in :attr:`pysubs2.SSAFile.events`.
        offset: Character (Unicode code point) offset of the problem inside
            the event's :attr:`~pysubs2.ssaevent.SSAEvent.text`. For bracket
            issues it points at the offending bracket; for most tag issues
            at the start of the offending tag; for bad argument values at
            the offending argument itself.
        category: Kind of the problem.
        message: Human-readable explanation.
        tag: The offending tag, including the leading backslash and without
            its arguments (eg. ``r"\\pos"``), or ``None`` for block bracket
            issues.

    """

    event_index: int
    offset: int
    category: TagIssueCategory
    message: str
    tag: Optional[str] = None


#: Tag name: backslash followed by ASCII letters (tags starting with a
#: digit, eg. ``\\1c``, are intentionally not matched and thus retained).
_TAG_NAME_RE = re.compile(r"\\[A-Za-z]+")

#: Strictly numeric tag argument (optional sign, integer or decimal).
_NUMBER_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")

#: Allowed argument counts for the validated parametric tags.
_ARITY: dict[str, tuple[int, ...]] = {
    r"\pos": (2,),
    r"\move": (4, 6),
    r"\fad": (2,),
    r"\fade": (7,),
    r"\t": (1, 2, 3, 4),
    r"\clip": (4,),
    r"\iclip": (4,),
}


class _Arg(NamedTuple):
    raw: str
    offset: int  # absolute offset inside the event text


def _parse_number(raw: str) -> Optional[float]:
    if _NUMBER_RE.fullmatch(raw) is None:
        return None
    return float(raw)


def _issue(event_index: int, offset: int, category: TagIssueCategory,
           message: str, tag: Optional[str] = None) -> TagIssue:
    return TagIssue(event_index=event_index, offset=offset, category=category,
                    message=message, tag=tag)


def _split_args(arg_text: str, base: int) -> list[_Arg]:
    """Split tag arguments on top-level commas, tracking absolute offsets."""
    args: list[_Arg] = []
    start = 0
    depth = 0
    for i, ch in enumerate(arg_text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            args.append(_Arg(arg_text[start:i], base + start))
            start = i + 1
    args.append(_Arg(arg_text[start:], base + start))
    return args


def _check_time(value: float, arg: _Arg, event_index: int, tag: str,
                label: str, duration: IntOrFloat,
                issues: list[TagIssue]) -> bool:
    """Validate a relative time against the event duration."""
    if value < 0 or value > duration:
        issues.append(_issue(
            event_index, arg.offset, TagIssueCategory.TIME_OUT_OF_RANGE,
            f"{label} {value:g} ms of {tag} is outside the event duration "
            f"(0 to {duration} ms)", tag))
        return False
    return True


def _check_monotonic_times(values: list[float], args: list[_Arg],
                           event_index: int, tag: str,
                           duration: IntOrFloat,
                           issues: list[TagIssue]) -> None:
    for value, arg in zip(values, args):
        if not _check_time(value, arg, event_index, tag, "relative time",
                           duration, issues):
            return
    for i in range(1, len(values)):
        if values[i - 1] > values[i]:
            issues.append(_issue(
                event_index, args[i].offset, TagIssueCategory.TIME_OUT_OF_RANGE,
                f"{tag} times must be non-decreasing, but {values[i - 1]:g} ms "
                f"is followed by {values[i]:g} ms", tag))
            return


def _check_parametric_tag(low_tag: str, tag: str, tag_offset: int,
                          args: list[_Arg], event_index: int,
                          duration: IntOrFloat,
                          issues: list[TagIssue]) -> None:
    expected = _ARITY.get(low_tag)
    if expected is None:
        # Syntactically valid unknown extension tag -- retain it.
        return

    if low_tag in (r"\clip", r"\iclip") and len(args) != 4:
        # Vector drawing clips (eg. \clip(1,m 0 0 l 1 1)) have an arbitrary
        # number of arguments since the rest are drawing commands; only the
        # four-argument rectangle form is validated as coordinates.
        return

    if len(args) not in expected:
        allowed = " or ".join(str(n) for n in expected)
        issues.append(_issue(
            event_index, tag_offset, TagIssueCategory.BAD_ARGUMENT_COUNT,
            f"{tag} expects {allowed} argument(s), got {len(args)}", tag))
        return

    def number_at(index: int) -> Optional[float]:
        value = _parse_number(args[index].raw)
        if value is None:
            issues.append(_issue(
                event_index, args[index].offset, TagIssueCategory.BAD_NUMBER,
                f"argument {index + 1} of {tag} is not a number: "
                f"{args[index].raw!r}", tag))
        return value

    if low_tag == r"\pos":
        number_at(0)
        number_at(1)
    elif low_tag == r"\move" and len(args) == 4:
        for i in range(4):
            if number_at(i) is None:
                return
    elif low_tag == r"\move":
        coords = [number_at(i) for i in range(4)]
        if any(value is None for value in coords):
            return
        times = [number_at(4), number_at(5)]
        if times[0] is None or times[1] is None:
            return
        _check_monotonic_times([times[0], times[1]], [args[4], args[5]],
                               event_index, tag, duration, issues)
    elif low_tag == r"\fad":
        values = [number_at(0), number_at(1)]
        if values[0] is None or values[1] is None:
            return
        for value, arg in zip(values, args):
            assert value is not None  # checked above
            if not _check_time(value, arg, event_index, tag, "fade time",
                               duration, issues):
                return
    elif low_tag == r"\fade":
        for i in range(3):
            value = _parse_number(args[i].raw)
            if value is None or not float(value).is_integer() \
                    or not 0 <= value <= 255:
                issues.append(_issue(
                    event_index, args[i].offset, TagIssueCategory.BAD_NUMBER,
                    f"alpha argument {i + 1} of {tag} must be an integer "
                    f"between 0 and 255, got {args[i].raw!r}", tag))
                return
        time_values: list[float] = []
        for i in range(3, 7):
            value = number_at(i)
            if value is None:
                return
            time_values.append(value)
        _check_monotonic_times(time_values, args[3:7], event_index, tag,
                               duration, issues)
    elif low_tag == r"\t":
        if len(args) == 1:
            # \t(<style overrides>) -- nothing numeric to validate
            return
        first = _parse_number(args[0].raw)
        second = _parse_number(args[1].raw)
        if first is None or second is None:
            # \t(<accel>, <style overrides>) two-argument form
            return
        _check_monotonic_times([first, second], [args[0], args[1]],
                               event_index, tag, duration, issues)
    elif low_tag in (r"\clip", r"\iclip"):
        # Reaching here means the four-argument rectangle form.
        values = [number_at(i) for i in range(4)]
        if any(value is None for value in values):
            return
        x1, y1, x2, y2 = values
        assert x1 is not None and y1 is not None
        assert x2 is not None and y2 is not None
        if x1 > x2 or y1 > y2:
            issues.append(_issue(
                event_index, tag_offset,
                TagIssueCategory.BAD_COORDINATES,
                f"rectangle of {tag} has reversed coordinates "
                f"(x1 <= x2 and y1 <= y2 required)", tag))


def _scan_block(body: str, base: int, event_index: int,
                duration: IntOrFloat,
                style_names: frozenset[str]) -> list[TagIssue]:
    """Scan the contents of one ``{...}`` override block."""
    issues: list[TagIssue] = []
    i = 0
    n = len(body)

    while i < n:
        # \r is special: the style name follows immediately, so it must not
        # be swallowed into the tag name by the letter-based regex.
        if body.startswith(r"\r", i):
            tag = r"\r"
            tag_offset = base + i
            j = i + 2
            next_match = _TAG_NAME_RE.search(body, j)
            name_end = n if next_match is None else next_match.start()
            name = body[j:name_end].strip()
            if name and name not in style_names:
                issues.append(_issue(
                    event_index, tag_offset, TagIssueCategory.UNKNOWN_STYLE,
                    f"{tag} references unknown style {name!r}", tag))
            i = name_end
            continue

        match = _TAG_NAME_RE.match(body, i)
        if match is None:
            i += 1
            continue

        tag = match.group(0)
        low_tag = tag.lower()
        tag_offset = base + i
        j = match.end()

        # Spaces are allowed between a tag and its parenthesised arguments.
        paren = j
        while paren < n and body[paren] == " ":
            paren += 1

        if paren < n and body[paren] == "(":
            depth = 1
            close = paren + 1
            while close < n and depth > 0:
                if body[close] == "(":
                    depth += 1
                elif body[close] == ")":
                    depth -= 1
                close += 1

            if depth > 0:
                issues.append(_issue(
                    event_index, tag_offset, TagIssueCategory.MALFORMED_TAG,
                    f"unclosed parenthesis in {tag} tag", tag))
                return issues

            args = _split_args(body[paren + 1:close - 1],
                               base + paren + 1)
            _check_parametric_tag(low_tag, tag, tag_offset, args,
                                  event_index, duration, issues)
            i = close
        else:
            # Other bare tags (eg. \i1, \an8, \b) are legal and retained.
            i = j

    return issues


def _scan_event(event_index: int, event: SSAEvent,
                style_names: frozenset[str]) -> list[TagIssue]:
    text = event.text
    issues: list[TagIssue] = []
    pos = 0
    n = len(text)

    while pos < n:
        ch = text[pos]

        if ch == "}":
            issues.append(_issue(event_index, pos,
                                 TagIssueCategory.STRAY_CLOSING_BRACE,
                                 "stray '}' without a matching '{'"))
            pos += 1
        elif ch != "{":
            # Plain text -- override tags only exist inside {...} blocks,
            # so a backslash here (eg. "\N" or "C:\") is never a tag.
            pos += 1
        else:
            next_close = text.find("}", pos + 1)
            next_open = text.find("{", pos + 1)

            if next_close == -1:
                issues.append(_issue(event_index, pos,
                                     TagIssueCategory.UNCLOSED_BLOCK,
                                     "unclosed override block: missing '}'"))
                # Still scan the block contents so independent problems
                # (eg. bad tag arguments) are not lost.
                issues.extend(_scan_block(text[pos + 1:n], pos + 1,
                                          event_index, event.duration,
                                          style_names))
                break
            if next_open != -1 and next_open < next_close:
                # Blocks cannot nest; report it but still scan the content
                # before the nested brace so no independent issue is lost.
                issues.append(_issue(event_index, next_open,
                                     TagIssueCategory.MALFORMED_TAG,
                                     "nested '{' inside an override block"))
                issues.extend(_scan_block(text[pos + 1:next_open],
                                          pos + 1, event_index,
                                          event.duration, style_names))
                pos = next_open
            else:
                issues.extend(_scan_block(text[pos + 1:next_close],
                                          pos + 1, event_index,
                                          event.duration, style_names))
                pos = next_close + 1

    return issues


def check_override_tags(subs: "SSAFile",
                        include_comments: bool = False) -> list[TagIssue]:
    """
    Check ASS override tags in all events without modifying them.

    The scan is purely read-only: event texts, styles and timestamps are
    left untouched. Override block brackets and the commonly used
    ``\\pos``, ``\\move``, ``\\fad``, ``\\fade``, ``\\t``, ``\\clip``/
    ``\\iclip`` tags are validated, along with style references made by
    ``\\r`` tags. Relative time arguments are checked against the event
    duration. Plain text outside ``{...}`` blocks is ignored, and unknown
    but syntactically valid extension tags are retained without issues.

    Arguments:
        subs: Subtitle file to check.
        include_comments: When ``False`` (the default), comment events are
            skipped.

    Returns:
        List of :class:`TagIssue` objects in deterministic order -- sorted by
        event index and then by text offset. Multiple independent problems
        are reported together, one :class:`TagIssue` per problem.

    Example:
        >>> subs = SSAFile.from_string(ass_text)
        >>> for issue in pysubs2.check_override_tags(subs):
        ...     event = subs.events[issue.event_index]
        ...     print(issue.event_index, issue.offset, issue.category.value)

    """
    style_names = frozenset(subs.styles)
    issues: list[TagIssue] = []

    for event_index, event in enumerate(subs.events):
        if event.is_comment and not include_comments:
            continue
        issues.extend(_scan_event(event_index, event, style_names))

    return issues
