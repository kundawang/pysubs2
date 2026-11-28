# mypy: disable-error-code="override"

import dataclasses
import re
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, TextIO, Unpack

from ..ssaevent import SSAEvent
from ..ssastyle import SSAStyle
from ..time import make_time
from ..warnings import (
    PossibleMissedSubtitleWarning,
    WebVTTDuplicateIDWarning,
    WebVTTInvalidStructureWarning,
    WebVTTInvalidValueWarning,
    WebVTTUnresolvedRegionReferenceWarning,
)
from .subrip import SubripFormat

if TYPE_CHECKING:
    from ..ssafile import SSAFile


@dataclasses.dataclass
class WebVTTRegion:
    """
    A WebVTT ``REGION`` block.

    The five settings defined by the WebVTT specification are exposed as typed
    attributes, while any other syntactically valid setting is preserved verbatim
    in :attr:`extra_settings` so that reading and writing a file keeps it valid.

    Attributes:
        id: Value of the ``id`` setting, empty string for a region without an id
            (such a region cannot be referenced by cues).
        width: Value of the ``width`` setting as a percentage string, eg. ``"40%"``;
            None when the setting is absent (the WebVTT default is 100%).
        lines: Value of the ``lines`` setting as an integer; None when absent
            (the WebVTT default is 3).
        regionanchor: Value of the ``regionanchor`` setting as an ``(x, y)`` pair
            of percentage strings, eg. ``("0%", "100%")``; None when absent
            (the WebVTT default is ``0%,100%``).
        viewportanchor: Value of the ``viewportanchor`` setting as an ``(x, y)``
            pair of percentage strings; None when absent (the WebVTT default is
            ``0%,100%``).
        scroll: Value of the ``scroll`` setting, currently only ``"up"`` is valid;
            None when absent.
        extra_settings: Any other settings as ordered ``(name, value)`` pairs,
            preserved verbatim on write.

    """
    id: str = ""
    width: str | None = None
    lines: int | None = None
    regionanchor: tuple[str, str] | None = None
    viewportanchor: tuple[str, str] | None = None
    scroll: str | None = None
    extra_settings: tuple[tuple[str, str], ...] = ()


@dataclasses.dataclass
class WebVTTStyle:
    """
    A WebVTT ``STYLE`` block.

    The block content is a CSS style sheet (eg. ``::cue { color: red; }``);
    it is stored verbatim in :attr:`css` and written back unchanged.

    Attributes:
        css: Text content of the STYLE block, without the leading ``STYLE`` line.

    """
    css: str = ""


class WebVTTFormat(SubripFormat):
    """
    Web Video Text Tracks (WebVTT) subtitle format implementation

    In addition to cue text, the format supports reading and writing of WebVTT
    ``REGION`` and ``STYLE`` blocks as well as cue settings. These are stored on
    the :class:`pysubs2.SSAFile` instance (``vtt_regions``, ``vtt_styles`` and
    ``vtt_header_lines``) and on individual cues (:attr:`pysubs2.SSAEvent.vtt_region`
    and :attr:`pysubs2.SSAEvent.vtt_settings`).
    """
    TIMESTAMP = re.compile(r"(\d{0,4}:)?(\d{2}):(\d{2})\.(\d{2,3})")

    class ReaderArgs(SubripFormat.ReaderArgs):
        pass

    class WriterArgs(SubripFormat.WriterArgs):
        pass

    @staticmethod
    def ms_to_timestamp(ms: int) -> str:
        result = SubripFormat.ms_to_timestamp(ms)
        return result.replace(',', '.')

    @staticmethod
    def timestamp_to_ms(groups: Sequence[str]) -> int:
        _h, _m, _s, _ms = groups
        if not _h:
            h = 0
        else:
            h = int(_h.strip(":"))
        m, s, ms = map(int, (_m, _s, _ms))
        return make_time(h=h, m=m, s=s, ms=ms)

    @classmethod
    def guess_format(cls, text: str) -> str | None:
        """See :meth:`pysubs2.formats.FormatBase.guess_format()`"""
        if text.lstrip("\ufeff \t\r\n").startswith("WEBVTT"):
            return "vtt"
        else:
            return None

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    @classmethod
    def from_file(cls, subs: "SSAFile", fp: TextIO, format_: str, **kwargs: Unpack[ReaderArgs]) -> None:
        """
        See :meth:`pysubs2.formats.SubripFormat.from_file()`, additional SRT options are supported by VTT as well

        In addition to cues, WebVTT ``REGION`` and ``STYLE`` blocks are parsed and stored
        on the :class:`pysubs2.SSAFile` (see :attr:`SSAFile.vtt_regions` and
        :attr:`SSAFile.vtt_styles`), together with the optional free-form header lines.
        Cue settings are stored on the cues; the ``region:`` cue setting is available
        as :attr:`SSAEvent.vtt_region`, the rest as :attr:`SSAEvent.vtt_settings`.

        Structural problems (REGION/STYLE blocks after the first cue, duplicate region
        ids, unparseable setting values, cues referencing unknown regions) emit
        :class:`pysubs2.warnings.Pysubs2Warning` subclasses rather than raising.
        """
        keep_html_tags: bool = kwargs.get("keep_html_tags", False)
        keep_unknown_html_tags: bool = kwargs.get("keep_unknown_html_tags", False)

        # Normalize line terminators (CRLF / lone CR -> LF) and strip a leading BOM.
        text = fp.read().replace("\r\n", "\n").replace("\r", "\n")
        text = text.removeprefix("\ufeff")

        lines = text.split("\n")

        # Parse the header: the first line must start with WEBVTT; any text following
        # it on the same line, plus the remaining lines before the first blank line,
        # are free-form header text (eg. a description or the HLS X-TIMESTAMP-MAP line).
        header_lines: list[str] = []
        i = 0
        if lines and lines[0].startswith("WEBVTT"):
            signature_tail = lines[0][len("WEBVTT"):].strip()
            if signature_tail:
                header_lines.append(signature_tail)
            i = 1
            while i < len(lines) and lines[i].strip() != "":
                header_lines.append(lines[i])
                i += 1
        subs.vtt_header_lines = list(header_lines)

        # Split the rest into blocks separated by one or more blank lines.
        blocks: list[list[str]] = []
        current: list[str] = []
        for line in lines[i:]:
            if line.strip() == "":
                if current:
                    blocks.append(current)
                    current = []
            else:
                current.append(line)
        if current:
            blocks.append(current)

        seen_region_ids: set[str] = set()
        first_cue_seen = False

        for block in blocks:
            first = block[0].strip()

            if first == "REGION":
                if first_cue_seen:
                    # The WebVTT spec only allows REGION blocks before the first cue.
                    warnings.warn(
                        "REGION block after the first cue is not valid WebVTT and was ignored",
                        WebVTTInvalidStructureWarning
                    )
                else:
                    region = cls._parse_region(block[1:])
                    if region.id and region.id in seen_region_ids:
                        warnings.warn(
                            f"Duplicate WebVTT region id {region.id!r}, keeping the first definition",
                            WebVTTDuplicateIDWarning
                        )
                    else:
                        if region.id:
                            seen_region_ids.add(region.id)
                        subs.vtt_regions.append(region)

            elif first == "STYLE":
                if first_cue_seen:
                    # The WebVTT spec only allows STYLE blocks before the first cue.
                    warnings.warn(
                        "STYLE block after the first cue is not valid WebVTT and was ignored",
                        WebVTTInvalidStructureWarning
                    )
                else:
                    subs.vtt_styles.append(WebVTTStyle(css="\n".join(block[1:])))

            elif first == "NOTE" or first.startswith(("NOTE ", "NOTE\t")):
                # NOTE blocks are comments and never contain subtitle text.
                continue

            elif cls._find_timestamp_line(block) is not None:
                event = cls._parse_cue(block, keep_html_tags, keep_unknown_html_tags)
                if event is not None:
                    subs.append(event)
                    first_cue_seen = True
                    if event.vtt_region is not None and event.vtt_region not in seen_region_ids:
                        warnings.warn(
                            f"Cue references undefined WebVTT region {event.vtt_region!r}",
                            WebVTTUnresolvedRegionReferenceWarning
                        )

            else:
                warnings.warn(
                    f"Unrecognized WebVTT block starting with {first!r} was ignored",
                    PossibleMissedSubtitleWarning
                )

    @classmethod
    def _find_timestamp_line(cls, block: list[str]) -> int | None:
        for idx, line in enumerate(block):
            if len(cls.TIMESTAMP.findall(line)) == 2:
                return idx
        return None

    @classmethod
    def _parse_region(cls, lines: list[str]) -> WebVTTRegion:
        region = WebVTTRegion()
        extra: list[tuple[str, str]] = []

        for raw_line in lines:
            for token in raw_line.split():
                if ":" not in token:
                    warnings.warn(
                        f"Malformed WebVTT region setting {token!r} was ignored",
                        WebVTTInvalidValueWarning
                    )
                    continue
                name, value = token.split(":", 1)

                if name == "id":
                    region.id = value
                elif name == "width":
                    if re.fullmatch(r"\d+(?:\.\d+)?%", value) and 0 <= float(value[:-1]) <= 100:
                        region.width = value
                    else:
                        cls._warn_bad_value("width", value)
                elif name == "lines":
                    if re.fullmatch(r"\d+", value):
                        region.lines = int(value)
                    else:
                        cls._warn_bad_value("lines", value)
                elif name in ("regionanchor", "viewportanchor"):
                    match = re.fullmatch(r"(\d+(?:\.\d+)?%),(\d+(?:\.\d+)?%)", value)
                    if match and all(0 <= float(p[:-1]) <= 100 for p in match.groups()):
                        anchor = (match.group(1), match.group(2))
                        if name == "regionanchor":
                            region.regionanchor = anchor
                        else:
                            region.viewportanchor = anchor
                    else:
                        cls._warn_bad_value(name, value)
                elif name == "scroll":
                    if value == "up":
                        region.scroll = value
                    else:
                        cls._warn_bad_value("scroll", value)
                else:
                    # Unknown but syntactically valid settings are preserved verbatim.
                    extra.append((name, value))

        region.extra_settings = tuple(extra)
        return region

    @staticmethod
    def _warn_bad_value(name: str, value: str) -> None:
        warnings.warn(
            f"WebVTT setting {name!r} has invalid value {value!r} and was ignored",
            WebVTTInvalidValueWarning
        )

    @classmethod
    def _parse_cue(cls, block: list[str], keep_html_tags: bool,
                   keep_unknown_html_tags: bool) -> SSAEvent | None:
        timestamp_idx = cls._find_timestamp_line(block)
        if timestamp_idx is None:
            warnings.warn(
                f"Malformed WebVTT cue block {block[0]!r} has no valid timestamp line and was ignored",
                PossibleMissedSubtitleWarning
            )
            return None

        timestamp_line = block[timestamp_idx]
        stamps = cls.TIMESTAMP.findall(timestamp_line)
        if len(stamps) != 2:
            warnings.warn(
                f"Malformed WebVTT cue timestamp line {timestamp_line!r} was ignored",
                PossibleMissedSubtitleWarning
            )
            return None

        start, end = map(cls.timestamp_to_ms, stamps)
        arrow_match = re.search(r"-->", timestamp_line)
        end_match = (cls.TIMESTAMP.search(timestamp_line, arrow_match.end())
                     if arrow_match is not None else None)
        if arrow_match is None or end_match is None:
            warnings.warn(
                f"Malformed WebVTT cue timestamp line {timestamp_line!r} was ignored",
                PossibleMissedSubtitleWarning
            )
            return None
        settings_part = timestamp_line[end_match.end():].strip()

        region_id: str | None = None
        settings: list[tuple[str, str]] = []
        seen_names: set[str] = set()
        for token in settings_part.split():
            if ":" not in token:
                warnings.warn(
                    f"Malformed WebVTT cue setting {token!r} was ignored",
                    WebVTTInvalidValueWarning
                )
                continue
            name, value = token.split(":", 1)
            if name in seen_names:
                warnings.warn(
                    f"Duplicate WebVTT cue setting {name!r}, keeping the first value",
                    WebVTTInvalidValueWarning
                )
                continue
            seen_names.add(name)
            if name == "region":
                region_id = value
            else:
                settings.append((name, value))

        payload_lines = block[timestamp_idx + 1:]
        text = cls._prepare_cue_text(payload_lines, keep_html_tags, keep_unknown_html_tags)

        return SSAEvent(
            start=start,
            end=end,
            text=text,
            vtt_region=region_id,
            vtt_settings=tuple(settings)
        )

    @classmethod
    def _prepare_cue_text(cls, lines: list[str], keep_html_tags: bool,
                          keep_unknown_html_tags: bool) -> str:
        s = "\n".join(lines).strip()
        if not keep_html_tags:
            s = re.sub(r"< *i *>", r"{\\i1}", s)
            s = re.sub(r"< */ *i *>", r"{\\i0}", s)
            s = re.sub(r"< *s *>", r"{\\s1}", s)
            s = re.sub(r"< */ *s *>", r"{\\s0}", s)
            s = re.sub(r"< *u *>", r"{\\u1}", s)
            s = re.sub(r"< */ *u *>", r"{\\u0}", s)
            s = re.sub(r"< *b *>", r"{\\b1}", s)
            s = re.sub(r"< */ *b *>", r"{\\b0}", s)
        if not (keep_html_tags or keep_unknown_html_tags):
            s = re.sub(r"< */? *[a-zA-Z][^>]*>", "", s)  # strip other HTML tags
        s = re.sub(r"\n", r"\\N", s)  # convert newlines
        return s

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    @classmethod
    def to_file(cls, subs: "SSAFile", fp: TextIO, format_: str, **kwargs: Unpack[WriterArgs]) -> None:
        """
        See :meth:`pysubs2.formats.SubripFormat.to_file()`, additional SRT options are supported by VTT as well

        The output starts with the ``WEBVTT`` header (including any free-form header
        lines stored in :attr:`SSAFile.vtt_header_lines`), followed by the STYLE and
        REGION blocks stored on the :class:`pysubs2.SSAFile` and then the cues.
        Cue settings, including region references, are written back on each cue.
        """
        apply_styles: bool = kwargs.get("apply_styles", True)
        keep_ssa_tags: bool = kwargs.get("keep_ssa_tags", False)

        print("WEBVTT", file=fp)
        for line in subs.vtt_header_lines:
            print(line, file=fp)
        print(file=fp)

        for style in subs.vtt_styles:
            print("STYLE", file=fp)
            print(style.css, file=fp)
            print(file=fp)

        for region in subs.vtt_regions:
            print("REGION", file=fp)
            print(cls._region_to_string(region), file=fp)
            print(file=fp)

        for lineno, event in enumerate(cls._get_visible_lines(subs), 1):
            start = cls.ms_to_timestamp(event.start)
            end = cls.ms_to_timestamp(event.end)
            text = cls._write_cue_text(event.text, subs.styles.get(event.style),
                                       apply_styles, keep_ssa_tags, subs)

            print(lineno, file=fp)
            timestamp_line = f"{start} --> {end}"
            settings = cls._cue_settings_to_string(event)
            if settings:
                timestamp_line += f" {settings}"
            print(timestamp_line, file=fp)
            print(text, end="\n\n", file=fp)

    @classmethod
    def _region_to_string(cls, region: WebVTTRegion) -> str:
        parts: list[str] = []
        if region.id:
            parts.append(f"id:{region.id}")
        if region.width is not None:
            parts.append(f"width:{region.width}")
        if region.lines is not None:
            parts.append(f"lines:{region.lines}")
        if region.regionanchor is not None:
            parts.append(f"regionanchor:{region.regionanchor[0]},{region.regionanchor[1]}")
        if region.viewportanchor is not None:
            parts.append(f"viewportanchor:{region.viewportanchor[0]},{region.viewportanchor[1]}")
        if region.scroll is not None:
            parts.append(f"scroll:{region.scroll}")
        parts.extend(f"{name}:{value}" for name, value in region.extra_settings)
        return " ".join(parts)

    @staticmethod
    def _cue_settings_to_string(event: SSAEvent) -> str:
        parts = [f"{name}:{value}" for name, value in event.vtt_settings]
        if event.vtt_region is not None:
            parts.append(f"region:{event.vtt_region}")
        return " ".join(parts)

    @classmethod
    def _write_cue_text(cls, text: str, style: SSAStyle | None, apply_styles: bool,
                        keep_ssa_tags: bool, subs: "SSAFile") -> str:
        from .substation import parse_tags

        text = text.replace(r"\h", " ")
        text = text.replace(r"\n", "\n")
        text = text.replace(r"\N", "\n")

        body: list[str] = []
        if keep_ssa_tags:
            body.append(text)
        else:
            effective_style = style if style is not None else SSAStyle.DEFAULT_STYLE
            for fragment, sty in parse_tags(text, effective_style, subs.styles):
                if apply_styles:
                    if sty.italic:
                        fragment = f"<i>{fragment}</i>"
                    if sty.underline:
                        fragment = f"<u>{fragment}</u>"
                    if sty.strikeout:
                        fragment = f"<s>{fragment}</s>"
                body.append(fragment)

        return re.sub("\n+", "\n", "".join(body).strip())

    @classmethod
    def _get_visible_lines(cls, subs: "SSAFile") -> list[SSAEvent]:
        visible_lines = super()._get_visible_lines(subs)
        visible_lines.sort(key=lambda e: e.start)
        return visible_lines
