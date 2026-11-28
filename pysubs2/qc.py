"""
Subtitle readability quality control.

This module provides a deterministic, repeatable quality check of subtitle
timing and reading speed. It never modifies the inspected events.

The check operates on *visible* subtitles only -- SSA comment lines and
drawing commands are skipped, and SubStation override tags (``{...}``) are
stripped before measuring text. See :func:`run_readability_qc`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Literal, Protocol

from .time import ms_to_str

if TYPE_CHECKING:
    from .ssaevent import SSAEvent
    from .ssafile import SSAFile


class _Finding(Protocol):
    @property
    def is_violation(self) -> bool: ...

__all__ = [
    "EventFinding",
    "OverlapFinding",
    "QCReport",
    "QCThresholds",
    "run_readability_qc",
    "visible_text",
]

#: Rules that apply to a single event.
EventRule = Literal[
    "empty_text",
    "zero_duration",
    "short_duration",
    "high_cps",
    "small_gap",
]

#: Classification of a pair of visible events sharing a point in time.
OverlapKind = Literal[
    "touching",
    "cross_layer",
    "unordered",
    "overlap",
]

# Rules that indicate a readability problem (see ``EventFinding.is_violation``).
_EVENT_VIOLATION_RULES: frozenset[str] = frozenset({
    "empty_text",
    "zero_duration",
    "short_duration",
    "high_cps",
    "small_gap",
})

# Pair classifications that indicate a readability problem.
_OVERLAP_VIOLATION_KINDS: frozenset[str] = frozenset({"unordered", "overlap"})


@dataclass(frozen=True)
class QCThresholds:
    """
    Configurable thresholds for the readability quality check.

    All thresholds must be positive, finite real numbers, otherwise
    :class:`ValueError` is raised; non-numeric values (including booleans)
    raise :class:`TypeError`.

    Attributes:
        min_duration_ms: Minimum visible duration of an event in milliseconds.
        max_cps: Maximum visible characters per second.
        min_gap_ms: Minimum gap between two consecutive visible events
            in milliseconds. Events whose intervals merely touch
            (end of one equals start of the next) are reported separately
            as a ``touching`` pair and never trigger this rule.

    """
    min_duration_ms: float = 1000.0
    max_cps: float = 20.0
    min_gap_ms: float = 40.0

    def __post_init__(self) -> None:
        for name in ("min_duration_ms", "max_cps", "min_gap_ms"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{name} must be a real number, got {value!r}")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number, got {value!r}")


@dataclass(frozen=True)
class EventFinding:
    """
    A quality finding concerning a single event.

    Attributes:
        index: Zero-based index of the event in the original
            :class:`pysubs2.SSAFile.events` list (order is preserved,
            the events themselves are not modified).
        rule: Name of the violated rule, one of ``empty_text``,
            ``zero_duration``, ``short_duration``, ``high_cps``,
            ``small_gap``.
        start: Event start time in milliseconds.
        end: Event end time in milliseconds.
        measured: Measured value that violates the rule, semantics depend
            on the rule:

            - ``empty_text``: number of visible characters (``0``)
            - ``zero_duration`` / ``short_duration``: duration in milliseconds
            - ``high_cps``: measured characters per second
            - ``small_gap``: gap to the next visible event in milliseconds
        threshold: Threshold value from the :class:`QCThresholds`
            configuration.
        other_index: For ``small_gap``, the index of the next visible event.
    """
    index: int
    rule: EventRule
    start: int
    end: int
    measured: float
    threshold: float
    other_index: int | None = None

    @property
    def is_violation(self) -> bool:
        """True if the finding indicates a readability problem."""
        return self.rule in _EVENT_VIOLATION_RULES

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation of the finding."""
        return {
            "index": self.index,
            "rule": self.rule,
            "start": self.start,
            "end": self.end,
            "interval": f"{ms_to_str(self.start, fractions=True)} - {ms_to_str(self.end, fractions=True)}",
            "measured": self.measured,
            "threshold": self.threshold,
            "other_index": self.other_index,
        }


@dataclass(frozen=True)
class OverlapFinding:
    """
    A pair of visible events whose time intervals intersect.

    Attributes:
        first_index: Zero-based index of the event that appears first
            in the original event list.
        second_index: Zero-based index of the event that appears second
            in the original event list.
        kind: Classification of the intersection, one of:

            - ``touching``: intervals meet at an endpoint, no shared
              on-screen time (not a violation)
            - ``cross_layer``: events overlap but live on different ASS
              layers, which is typically intentional layering (not a violation)
            - ``unordered``: same layer, and the event appearing later in the
              file starts before the earlier event
            - ``overlap``: same layer with genuinely shared on-screen time
        start: Start of the shared time interval in milliseconds.
        end: End of the shared time interval in milliseconds.
        overlap_ms: Length of the shared interval in milliseconds
            (``0`` for touching events).
        first_layer: ASS layer of the first event.
        second_layer: ASS layer of the second event.
    """
    first_index: int
    second_index: int
    kind: OverlapKind
    start: int
    end: int
    overlap_ms: int
    first_layer: int
    second_layer: int

    @property
    def is_violation(self) -> bool:
        """True for ``overlap`` and ``unordered`` pairs, False otherwise."""
        return self.kind in _OVERLAP_VIOLATION_KINDS

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation of the finding."""
        return {
            "first_index": self.first_index,
            "second_index": self.second_index,
            "kind": self.kind,
            "start": self.start,
            "end": self.end,
            "interval": f"{ms_to_str(self.start, fractions=True)} - {ms_to_str(self.end, fractions=True)}",
            "overlap_ms": self.overlap_ms,
            "first_layer": self.first_layer,
            "second_layer": self.second_layer,
        }


@dataclass(frozen=True)
class QCReport:
    """
    Result of a readability quality check.

    Findings are in stable, deterministic order: per-event findings sorted
    by event index and rule name, pair findings sorted by the two event
    indices. The inspected :class:`pysubs2.SSAFile` is not modified.

    Attributes:
        thresholds: The thresholds used for this check.
        event_findings: Findings concerning individual events.
        overlap_findings: Findings concerning pairs of events.
        visible_event_count: Number of events that were considered
            (excludes comments and drawings).
        skipped_event_count: Number of events skipped because they are
            comments or drawing lines.
    """
    thresholds: QCThresholds
    event_findings: tuple[EventFinding, ...] = ()
    overlap_findings: tuple[OverlapFinding, ...] = ()
    visible_event_count: int = 0
    skipped_event_count: int = 0

    @property
    def violations(self) -> tuple[_Finding, ...]:
        """All findings that indicate a readability problem."""
        findings: tuple[_Finding, ...] = (*self.event_findings, *self.overlap_findings)
        return tuple(finding for finding in findings if finding.is_violation)

    @property
    def has_violations(self) -> bool:
        """True if the report contains at least one violation."""
        findings: tuple[_Finding, ...] = (*self.event_findings, *self.overlap_findings)
        return any(finding.is_violation for finding in findings)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation of the report."""
        return {
            "thresholds": dataclasses_as_dict(self.thresholds),
            "visible_event_count": self.visible_event_count,
            "skipped_event_count": self.skipped_event_count,
            "has_violations": self.has_violations,
            "event_findings": [finding.to_dict() for finding in self.event_findings],
            "overlap_findings": [finding.to_dict() for finding in self.overlap_findings],
        }

    def to_text(self) -> str:
        """Return a human-readable, deterministic plain-text report."""
        lines: list[str] = [
            "Subtitle readability QC report",
            (f"  visible events: {self.visible_event_count}"
             f" (skipped comments/drawings: {self.skipped_event_count})"),
            (f"  thresholds: min_duration={_fmt_number(self.thresholds.min_duration_ms)} ms, "
             f"max_cps={_fmt_number(self.thresholds.max_cps)}, "
             f"min_gap={_fmt_number(self.thresholds.min_gap_ms)} ms"),
        ]

        if self.event_findings:
            lines.append("")
            lines.append("Event findings:")
            for event_finding in self.event_findings:
                lines.append(
                    f"  #{event_finding.index} [{ms_to_str(event_finding.start, fractions=True)} - "
                    f"{ms_to_str(event_finding.end, fractions=True)}] "
                    f"{event_finding.rule}: measured={_fmt_number(event_finding.measured)}, "
                    f"threshold={_fmt_number(event_finding.threshold)}"
                    + (f" (other event #{event_finding.other_index})"
                       if event_finding.other_index is not None else "")
                )

        if self.overlap_findings:
            lines.append("")
            lines.append("Overlapping visible events:")
            for overlap_finding in self.overlap_findings:
                lines.append(
                    f"  #{overlap_finding.first_index} & #{overlap_finding.second_index} "
                    f"{overlap_finding.kind}: "
                    f"shared [{ms_to_str(overlap_finding.start, fractions=True)} - "
                    f"{ms_to_str(overlap_finding.end, fractions=True)}], "
                    f"overlap={overlap_finding.overlap_ms} ms, "
                    f"layers={overlap_finding.first_layer}/{overlap_finding.second_layer}"
                )

        if not self.event_findings and not self.overlap_findings:
            lines.append("")
            lines.append("No findings.")

        lines.append("")
        lines.append(
            f"Summary: {len(self.event_findings)} event finding(s), "
            f"{len(self.overlap_findings)} overlap finding(s), "
            f"{len(self.violations)} violation(s)"
        )
        return "\n".join(lines)


def dataclasses_as_dict(thresholds: QCThresholds) -> dict[str, float]:
    return {
        "min_duration_ms": thresholds.min_duration_ms,
        "max_cps": thresholds.max_cps,
        "min_gap_ms": thresholds.min_gap_ms,
    }


def visible_text(event: SSAEvent) -> str:
    """
    Return the visible text of an event.

    SubStation override tags (``{...}``) are removed and hard/soft line
    breaks (``\\\\N``, ``\\\\n``) are converted to newlines; non-breaking
    spaces (``\\h``) are converted to regular spaces. Comments and drawing
    lines have no visible text by definition and return an empty string.
    """
    if not event.is_text:
        return ""
    return event.plaintext


def _visible_character_count(text: str) -> int:
    """Count visible characters; line breaks do not count as characters."""
    return len(text.replace("\n", ""))


def _fmt_number(value: float) -> str:
    """Stable, human-friendly number formatting (trimmed fixed-point)."""
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        return str(int(value))
    return f"{value:.3f}".rstrip("0").rstrip(".")


def run_readability_qc(subs: SSAFile, thresholds: QCThresholds | None = None) -> QCReport:
    """
    Run a readability quality check over the given subtitle file.

    The check is deterministic and repeatable: it never modifies the events,
    and findings are returned in a stable order. Comment lines and drawing
    commands are skipped; all measurements use the visible text, ie. with
    SubStation override tags stripped and line breaks resolved.

    Per-event rules (see :class:`EventFinding`):

    - ``empty_text`` -- visible event with no visible characters
    - ``zero_duration`` -- event whose end is not after its start
    - ``short_duration`` -- duration below ``thresholds.min_duration_ms``
    - ``high_cps`` -- visible characters per second above
      ``thresholds.max_cps`` (only for events with positive duration
      and non-empty visible text)
    - ``small_gap`` -- gap to the next visible event (in time order) below
      ``thresholds.min_gap_ms``; events whose intervals merely touch are
      excluded (they are reported as a ``touching`` pair instead)

    Pair rules (see :class:`OverlapFinding`) classify every pair of visible
    events whose intervals intersect as ``touching``, ``cross_layer``,
    ``unordered`` or ``overlap``.

    Arguments:
        subs: Subtitle file to inspect. It is not modified.
        thresholds: Check configuration; sensible defaults are used
            when omitted.

    Returns:
        QCReport

    Raises:
        TypeError: If any of the thresholds is not a real number.
        ValueError: If any of the thresholds is zero, negative or non-finite.
    """
    if thresholds is None:
        thresholds = QCThresholds()

    event_findings: list[EventFinding] = []

    # Original indices of visible events, alongside their visible text.
    visible: list[tuple[int, SSAEvent, str]] = []

    for index, event in enumerate(subs.events):
        if not event.is_text:
            continue

        text = visible_text(event)
        visible.append((index, event, text))

        if not text.strip():
            event_findings.append(EventFinding(
                index=index,
                rule="empty_text",
                start=event.start,
                end=event.end,
                measured=0.0,
                threshold=1.0,
            ))
            continue

        duration = event.end - event.start
        if duration <= 0:
            event_findings.append(EventFinding(
                index=index,
                rule="zero_duration",
                start=event.start,
                end=event.end,
                measured=float(duration),
                threshold=0.0,
            ))
            continue

        if duration < thresholds.min_duration_ms:
            event_findings.append(EventFinding(
                index=index,
                rule="short_duration",
                start=event.start,
                end=event.end,
                measured=float(duration),
                threshold=thresholds.min_duration_ms,
            ))

        cps = _visible_character_count(text) / (duration / 1000.0)
        if cps > thresholds.max_cps:
            event_findings.append(EventFinding(
                index=index,
                rule="high_cps",
                start=event.start,
                end=event.end,
                measured=cps,
                threshold=thresholds.max_cps,
            ))

    # Time-ordered view for the gap rule and interval intersection.
    ordered = sorted(visible, key=lambda item: (item[1].start, item[1].end, item[0]))

    # Small gaps between consecutive visible events (in time order).
    # Touching intervals (gap == 0) are handled by the overlap classification.
    for (idx_a, ev_a, _text_a), (idx_b, ev_b, _text_b) in pairwise(ordered):
        gap = ev_b.start - ev_a.end
        if 0 < gap < thresholds.min_gap_ms:
            event_findings.append(EventFinding(
                index=idx_b,
                rule="small_gap",
                start=ev_b.start,
                end=ev_b.end,
                measured=float(gap),
                threshold=thresholds.min_gap_ms,
                other_index=idx_a,
            ))

    event_findings.sort(key=lambda finding: (finding.index, finding.rule))

    # Pairwise interval intersections among visible events with text.
    text_events = [(index, event) for index, event, text in visible if text.strip()]
    overlap_findings: list[OverlapFinding] = []

    for pos, (idx_a, ev_a) in enumerate(text_events):
        for idx_b, ev_b in text_events[pos + 1:]:
            if ev_a.end < ev_b.start or ev_b.end < ev_a.start:
                continue

            shared_start = max(ev_a.start, ev_b.start)
            shared_end = min(ev_a.end, ev_b.end)
            overlap_ms = max(0, shared_end - shared_start)

            if ev_a.layer != ev_b.layer:
                kind: OverlapKind = "cross_layer"
            elif overlap_ms == 0:
                kind = "touching"
            elif ev_b.start < ev_a.start or (ev_b.start == ev_a.start and ev_b.end < ev_a.end):
                # The event listed later in the file starts first.
                kind = "unordered"
            else:
                kind = "overlap"

            first_index, second_index = sorted((idx_a, idx_b))
            overlap_findings.append(OverlapFinding(
                first_index=first_index,
                second_index=second_index,
                kind=kind,
                start=shared_start,
                end=shared_end,
                overlap_ms=overlap_ms,
                first_layer=subs.events[first_index].layer,
                second_layer=subs.events[second_index].layer,
            ))

    overlap_findings.sort(key=lambda finding: (finding.first_index, finding.second_index))

    return QCReport(
        thresholds=thresholds,
        event_findings=tuple(event_findings),
        overlap_findings=tuple(overlap_findings),
        visible_event_count=len(visible),
        skipped_event_count=len(subs.events) - len(visible),
    )
