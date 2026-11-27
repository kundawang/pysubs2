# mypy: disable-error-code="override"

"""
Support for the OpenAI Whisper speech recognition library.

See https://github.com/openai/whisper

"""
import re
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, TextIO, TypedDict, Unpack

from ..ssaevent import SSAEvent
from ..time import make_time, timestamp_to_ms
from ..warnings import PossibleMissedSubtitleWarning
from .base import FormatBase

if TYPE_CHECKING:
    from ..ssafile import SSAFile


class _Word(NamedTuple):
    """A word with normalized, non-negative, ordered timing."""
    start: int
    end: int
    text: str


def _seconds_to_ms(value: Any) -> int | None:
    """Convert a Whisper timestamp in seconds to milliseconds, or None if invalid."""
    try:
        return make_time(s=float(value))
    except (TypeError, ValueError, OverflowError):
        return None


def _normalize_words(segment: dict[str, Any]) -> list[_Word] | None:
    """
    Extract words from a Whisper segment and normalize their timing.

    Returns None when the segment has no words or cannot be reliably processed
    word by word (malformed word entries, missing timing), in which case
    the caller should fall back to the whole-segment cue.

    Words whose timing lies outside the segment bounds are clamped to them.
    Reversed, overlapping and out-of-order words are made non-overlapping while
    preserving word order. Empty words are ignored. The input is not modified.
    """
    words = segment.get("words")
    if not isinstance(words, list) or not words:
        return None

    segment_start = _seconds_to_ms(segment.get("start"))
    segment_end = _seconds_to_ms(segment.get("end"))
    lower_bound = segment_start if segment_start is not None else None
    upper_bound = segment_end if segment_start is not None and segment_end is not None \
        and segment_end >= segment_start else None

    normalized: list[_Word] = []
    previous_end = lower_bound if lower_bound is not None else 0
    for item in words:
        if not isinstance(item, dict):
            return None

        text = item.get("word")
        if not isinstance(text, str):
            return None
        if not text.strip():
            continue

        start = _seconds_to_ms(item.get("start"))
        end = _seconds_to_ms(item.get("end"))
        if start is None or end is None:
            return None

        if lower_bound is not None:
            start = max(start, lower_bound)
            end = max(end, lower_bound)
        if upper_bound is not None:
            start = min(start, upper_bound)
            end = min(end, upper_bound)
        # Reversed timestamps, overlapping words or out-of-order words are
        # normalized: the word keeps its start and gets a zero duration, or
        # starts where the previous word ended, never overlapping.
        start = max(start, previous_end)
        end = max(end, start)

        normalized.append(_Word(start, end, text))
        previous_end = end

    return normalized or None


def _group_words(segment: dict[str, Any],
                 max_pause_ms: int | None, max_chars: int | None) -> list[SSAEvent] | None:
    """
    Split a Whisper segment into cues based on its word timestamps.

    Returns None if word-level processing is not possible, in which case
    the caller should fall back to a single cue for the segment.
    """
    words = _normalize_words(segment)
    if words is None:
        return None

    events: list[SSAEvent] = []
    cue_words: list[_Word] = []
    cue_text = ""

    def flush() -> None:
        nonlocal cue_text
        if not cue_words:
            return
        event = SSAEvent(start=cue_words[0].start, end=cue_words[-1].end)
        event.plaintext = cue_text.strip()
        events.append(event)
        cue_text = ""

    for word in words:
        if cue_words:
            should_break = False
            if max_pause_ms is not None:
                gap = word.start - cue_words[-1].end
                should_break = gap >= max_pause_ms
            if not should_break and max_chars is not None:
                # Words are never split; a single overlong word forms its own cue.
                should_break = len((cue_text + word.text).strip()) > max_chars

            if should_break:
                flush()
                cue_words = []

        cue_words.append(word)
        cue_text += word.text

    flush()
    return events


def load_from_whisper(result_or_segments: dict[str, Any] | list[dict[str, Any]],
                      *,
                      group_words: bool = False,
                      max_pause: float | None = 0.5,
                      max_chars: int | None = 42) -> "SSAFile":
    """
    Load subtitle file from OpenAI Whisper transcript

    Example:
        >>> import whisper
        >>> import pysubs2
        >>> model = whisper.load_model("base")
        >>> result = model.transcribe("audio.mp3")
        >>> subs = pysubs2.load_from_whisper(result)
        >>> subs.save("audio.ass")

    See also:
        https://github.com/openai/whisper

    Arguments:
        result_or_segments: Either a dict with a ``"segments"`` key
            that holds a list of segment dicts, or the segment list-of-dicts.
            Each segment is a dict with keys ``"start"``, ``"end"`` (float, timestamps
            in seconds) and ``"text"`` (str with caption text). Segments may also
            contain a ``"words"`` key (produced by ``word_timestamps=True``), a list
            of dicts with keys ``"word"``, ``"start"`` and ``"end"``.
        group_words: If True, segments with ``"words"`` are split into shorter cues
            based on the word timestamps. Each cue starts and ends at an actual
            word boundary, and text is preserved as-is (including spaces and
            punctuation). Segments without usable words are handled as if
            ``group_words`` was False.
        max_pause: Maximum silence within a cue, in seconds. A pause of at least
            this length between consecutive words starts a new cue.
            ``None`` disables pause-based splitting. Only used with ``group_words``.
        max_chars: Maximum number of visible characters in a cue. Words are never
            split, so a single word longer than this forms a cue on its own.
            ``None`` disables splitting by length. Only used with ``group_words``.

    Word timing edge cases are handled deterministically: timestamps outside the
    segment are clamped to its bounds, reversed timestamps become zero-duration
    words, overlapping/out-of-order words are made non-overlapping in input order,
    and empty words are ignored. Segments with malformed or incomplete word data
    fall back to a single cue for the whole segment. Words are never grouped
    across segment boundaries. The input data is not modified.

    Returns:
        :class:`pysubs2.SSAFile`

    Raises:
        ValueError: ``max_pause`` is negative, or ``max_chars`` is not positive.

    """
    if isinstance(result_or_segments, dict):
        segments = result_or_segments["segments"]
    elif isinstance(result_or_segments, list):
        segments = result_or_segments
    else:
        raise TypeError("Expected either a dict with 'segments' key, or a list of segments")

    max_pause_ms: int | None = None
    if group_words:
        if max_pause is not None:
            if max_pause < 0:
                raise ValueError(f"max_pause must be non-negative ({max_pause}), or None")
            max_pause_ms = make_time(s=max_pause)
        if max_chars is not None and max_chars < 1:
            raise ValueError(f"max_chars must be positive ({max_chars}), or None")

    from ..ssafile import SSAFile
    subs = SSAFile()
    for segment in segments:
        if group_words:
            word_events = _group_words(segment, max_pause_ms, max_chars)
            if word_events is not None:
                subs.extend(word_events)
                continue

        event = SSAEvent(start=make_time(s=segment["start"]), end=make_time(s=segment["end"]))
        event.plaintext = segment["text"].strip()
        subs.append(event)

    return subs


class WhisperJAXFormat(FormatBase):
    """
    Parser for Whisper JAX transcription, one event per line, eg. ``[00:02.880 -> 00:07.240]  transcribed text``

    """
    class ReaderArgs(TypedDict):
        pass

    TIMESTAMP = re.compile(r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.](\d{3})")
    LINE = re.compile(r"\[([^]]+) -> ([^]]+)] (.*)")

    @classmethod
    def guess_format(cls, text: str) -> str | None:
        """See :meth:`pysubs2.formats.FormatBase.guess_format()`"""
        for line in text.lstrip().splitlines():
            if cls.parse_line(line):
                return "whisper_jax"
            else:
                return None

        return None

    @classmethod
    def parse_line(cls, line: str) -> SSAEvent | None:
        m = cls.LINE.match(line)
        if m is None:
            return None

        m_start = cls.TIMESTAMP.fullmatch(m.group(1))
        m_end = cls.TIMESTAMP.fullmatch(m.group(2))
        text = m.group(3).strip()

        if m_start is None or m_end is None:
            return None

        start_ms = cls.timestamp_to_ms(m_start.groups())
        end_ms = cls.timestamp_to_ms(m_end.groups())

        return SSAEvent(start=start_ms, end=end_ms, text=text)

    @staticmethod
    def timestamp_to_ms(groups: Sequence[str]) -> int:
        return timestamp_to_ms([x or "0" for x in groups])

    @classmethod
    def from_file(cls, subs: "SSAFile", fp: TextIO, format_: str, **kwargs: Unpack[ReaderArgs]) -> None:
        """
        See :meth:`pysubs2.formats.FormatBase.from_file()`
        """
        for lineno, line in enumerate(fp, 1):
            line = line.strip()
            e = cls.parse_line(line)
            if e is not None:
                subs.append(e)
            elif re.search(r"\w", line):
                warnings.warn(
                    f"Possible missed subtitle at line {lineno}",
                    PossibleMissedSubtitleWarning
                )
