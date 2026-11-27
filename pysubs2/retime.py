"""
Piecewise-linear retiming of subtitles using time anchors.

This module implements the machinery behind :meth:`pysubs2.SSAFile.retime()`:
validation of anchor points, the piecewise-linear time mapping itself,
and rescaling of time-related ASS override tags (``\\move``, ``\\fad``,
``\\fade``, ``\\t`` and karaoke tags).
"""

import re
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from itertools import pairwise

from .common import IntOrFloat
from .ssaevent import SSAEvent

__all__ = [
    "AnchorTimeMap",
    "has_timed_override_tags",
    "scale_timed_override_tags",
    "validate_anchors",
]

#: ``\move(x1,y1,x2,y2)`` or ``\move(x1,y1,x2,y2,t1,t2)``; t1, t2 are ms relative to event start.
_MOVE_RE = re.compile(r"\\move\(([^)]*)\)")

#: ``\fad(a1,a2,a3,t1,t2,t3)``; t1, t2, t3 are ms relative to event start.
_FAD_RE = re.compile(r"\\fad\(([^)]*)\)")

#: ``\fade(a1,a2)`` or ``\fade(a1,a2,a3,t1,t2,t3,t4)``; t1..t4 are ms relative to event start.
_FADE_RE = re.compile(r"\\fade\(([^)]*)\)")

#: ``\t([t1,t2,[accel,]]style_tags)``; t1, t2 are ms relative to event start.
_TRANSFORM_RE = re.compile(r"\\t\(([^)]*)\)")

#: Karaoke tags ``\k``, ``\K``, ``\kf``, ``\ko``; value is in centiseconds relative to event start.
_KARAOKE_RE = re.compile(r"\\(?:kf|ko|k|K)(\d+)")


def validate_anchors(anchors: Sequence[tuple[IntOrFloat, IntOrFloat]]) -> list[tuple[int, int]]:
    """
    Validate and normalize retiming anchors.

    Arguments:
        anchors: Sequence of ``(source_ms, target_ms)`` pairs.

    Returns:
        List of ``(source_ms, target_ms)`` pairs rounded to integer milliseconds.

    Raises:
        ValueError: Less than two anchors were given, or source/target times
            are not strictly increasing (ie. duplicate or out-of-order anchors).

    """
    points = [(int(round(s)), int(round(t))) for s, t in anchors]
    if len(points) < 2:
        raise ValueError("At least two anchors are required for retiming")

    for (s0, t0), (s1, t1) in pairwise(points):
        if s1 <= s0:
            raise ValueError(
                f"Anchor source times must be strictly increasing, got {s0} followed by {s1} "
                f"(duplicate or out-of-order anchors are not allowed)")
        if t1 <= t0:
            raise ValueError(
                f"Anchor target times must be strictly increasing, got {t0} followed by {t1} "
                f"(duplicate or out-of-order anchors are not allowed)")

    return points


class AnchorTimeMap:
    """
    Piecewise-linear mapping of timestamps defined by anchor points.

    Anchors are ``(source_ms, target_ms)`` pairs with strictly increasing
    source and target times. Between two anchors, time is mapped linearly;
    outside the outermost anchors, the slope of the nearest segment is
    extrapolated. The resulting function is continuous and strictly
    increasing, so it preserves the order and adjacency of timestamps.

    """

    def __init__(self, anchors: Sequence[tuple[IntOrFloat, IntOrFloat]]) -> None:
        self.points: list[tuple[int, int]] = validate_anchors(anchors)
        self._src = [s for s, _ in self.points]
        self._dst = [t for _, t in self.points]

    def segment_index(self, ms: IntOrFloat) -> int:
        """Index of the mapping segment used for given source timestamp."""
        i = bisect_right(self._src, ms) - 1
        return min(max(i, 0), len(self._src) - 2)

    def slope(self, segment: int) -> float:
        """Time scale (dt_target / dt_source) of given mapping segment."""
        s0, s1 = self._src[segment], self._src[segment + 1]
        d0, d1 = self._dst[segment], self._dst[segment + 1]
        return (d1 - d0) / (s1 - s0)

    def map(self, ms: IntOrFloat) -> float:
        """Map source timestamp (in milliseconds) to target timestamp."""
        i = self.segment_index(ms)
        s0, d0 = self._src[i], self._dst[i]
        return d0 + (ms - s0) * self.slope(i)

    def crossed_anchors(self, start: IntOrFloat, end: IntOrFloat) -> list[int]:
        """Source anchor times lying strictly inside the interval (start, end)."""
        return [s for s in self._src[1:-1] if start < s < end]


def _scaled_args(args: list[str], indexes: Iterable[int], factor: float) -> list[str]:
    args = list(args)
    for i in indexes:
        try:
            value = float(args[i])
        except (ValueError, IndexError):
            continue
        args[i] = str(int(round(value * factor)))
    return args


def _transform_arg_count(args: list[str]) -> int:
    """Number of leading numeric ``\\t()`` arguments (t1, t2 and/or accel)."""
    count = 0
    for arg in args:
        try:
            float(arg)
        except ValueError:
            break
        count += 1
    return count


def _process_timed_tags(text: str, factor: float | None) -> tuple[str, bool]:
    """
    Rewrite (or detect, when ``factor`` is None) time-related override tags in one override block.

    Returns:
        Tuple of (processed text, whether any time-related tag was found).

    """
    found = False

    def fix_move(m: re.Match[str]) -> str:
        nonlocal found
        args = m.group(1).split(",")
        if len(args) < 6:
            return m.group(0)
        found = True
        if factor is None:
            return m.group(0)
        return "\\move(" + ",".join(_scaled_args(args, (4, 5), factor)) + ")"

    def fix_fad(m: re.Match[str]) -> str:
        nonlocal found
        args = m.group(1).split(",")
        if len(args) != 7:
            return m.group(0)
        found = True
        if factor is None:
            return m.group(0)
        return "\\fad(" + ",".join(_scaled_args(args, (4, 5, 6), factor)) + ")"

    def fix_fade(m: re.Match[str]) -> str:
        nonlocal found
        args = m.group(1).split(",")
        if len(args) != 7:
            return m.group(0)
        found = True
        if factor is None:
            return m.group(0)
        return "\\fade(" + ",".join(_scaled_args(args, (3, 4, 5, 6), factor)) + ")"

    def fix_transform(m: re.Match[str]) -> str:
        nonlocal found
        args = m.group(1).split(",")
        if _transform_arg_count(args) < 2:
            return m.group(0)
        found = True
        if factor is None:
            return m.group(0)
        return "\\t(" + ",".join(_scaled_args(args, (0, 1), factor)) + ")"

    def fix_karaoke(m: re.Match[str]) -> str:
        nonlocal found
        found = True
        if factor is None:
            return m.group(0)
        return m.group(0)[:-len(m.group(1))] + str(int(round(int(m.group(1)) * factor)))

    text = _MOVE_RE.sub(fix_move, text)
    text = _FAD_RE.sub(fix_fad, text)
    text = _FADE_RE.sub(fix_fade, text)
    text = _TRANSFORM_RE.sub(fix_transform, text)
    text = _KARAOKE_RE.sub(fix_karaoke, text)
    return text, found


def _process_override_blocks(text: str, factor: float | None) -> tuple[str, bool]:
    """Apply :func:`_process_timed_tags` to every ``{...}`` override block in the text."""
    found = False

    def process_block(m: re.Match[str]) -> str:
        nonlocal found
        block, block_found = _process_timed_tags(m.group(0), factor)
        found = found or block_found
        return block

    return SSAEvent.OVERRIDE_SEQUENCE.sub(process_block, text), found


def has_timed_override_tags(text: str) -> bool:
    """
    Check if the event text contains time-related ASS override tags.

    These are tags whose parameters are times relative to event start:
    ``\\move`` and ``\\t`` with time arguments, seven-argument ``\\fad``
    and ``\\fade``, and karaoke tags (``\\k``, ``\\K``, ``\\kf``, ``\\ko``).
    """
    _, found = _process_override_blocks(text, None)
    return found


def scale_timed_override_tags(text: str, factor: float) -> str:
    """
    Rescale times in time-related ASS override tags by given factor.

    This adjusts ``\\move``/``\\fad``/``\\fade``/``\\t`` time arguments
    (milliseconds) and karaoke tag values (centiseconds) so that animated
    effects stay in sync with an event whose duration was scaled by
    ``factor``. Text outside ``{...}`` override blocks is left untouched.
    """
    new_text, _ = _process_override_blocks(text, factor)
    return new_text
