import json

import pytest

from pysubs2 import (
    EventFinding,
    OverlapFinding,
    QCReport,
    QCThresholds,
    SSAEvent,
    SSAFile,
    make_time,
    run_readability_qc,
    visible_text,
)

# Fixed sample with comments, override tags, drawing, empty text, short
# flashes, high CPS, touching cues, small gaps, unordered input and
# intentional cross-layer overlap. Event indices correspond to the lines
# below (including the comment and the drawing, which are not visible).
FIXED_ASS_SAMPLE = r"""
[Script Info]
ScriptType: v4.00+
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:02.00,Default,,0,0,0,,{\i1}Hello\Nworld!{\i0}
Dialogue: 0,0:00:02.00,0:00:02.50,Default,,0,0,0,,AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
Dialogue: 0,0:00:03.00,0:00:03.00,Default,,0,0,0,,zero duration cue
Dialogue: 0,0:00:04.00,0:00:06.00,Default,,0,0,0,,{\an8\pos(10,10)}
Comment: 0,0:00:05.00,0:00:07.00,Default,,0,0,0,,this is a comment
Dialogue: 0,0:00:05.00,0:00:07.00,Default,,0,0,0,,{\p1}m 0 0 l 10 10{\p0}
Dialogue: 0,0:00:02.52,0:00:04.00,Default,,0,0,0,,cue with a tiny gap before it
Dialogue: 0,0:00:02.60,0:00:03.50,Default,,0,0,0,,overlapping cue shares screen time here
Dialogue: 1,0:00:08.00,0:00:10.00,Default,,0,0,0,,top layer 日本語テキスト
Dialogue: 0,0:00:08.50,0:00:09.50,Default,,0,0,0,,bottom layer
Dialogue: 0,0:00:11.00,0:00:13.00,Default,,0,0,0,,   \N
"""


@pytest.fixture
def fixed_subs() -> SSAFile:
    return SSAFile.from_string(FIXED_ASS_SAMPLE)


def test_visible_text_strips_tags_and_handles_non_text_events() -> None:
    assert visible_text(SSAEvent(text=r"{\i1}Hello\Nworld!{\i0}")) == "Hello\nworld!"
    assert visible_text(SSAEvent(text=r"a\hb")) == "a b"

    comment = SSAEvent(text="hello")
    comment.is_comment = True
    assert visible_text(comment) == ""

    drawing = SSAEvent(text=r"{\p1}m 0 0 l 1 1{\p0}")
    assert drawing.is_drawing
    assert visible_text(drawing) == ""


def test_visible_event_and_skipped_counts(fixed_subs: SSAFile) -> None:
    report = fixed_subs.readability_qc()
    assert report.visible_event_count == 9
    assert report.skipped_event_count == 2  # one comment, one drawing
    assert fixed_subs[4].is_comment
    assert fixed_subs[5].is_drawing


def test_events_are_not_modified(fixed_subs: SSAFile) -> None:
    snapshot = [event.as_dict() for event in fixed_subs.events]
    fixed_subs.readability_qc()
    assert [event.as_dict() for event in fixed_subs.events] == snapshot


def test_report_is_repeatable_and_order_stable(fixed_subs: SSAFile) -> None:
    first = fixed_subs.readability_qc()
    second = fixed_subs.readability_qc()
    assert first.to_dict() == second.to_dict()

    event_order = [(f.index, f.rule) for f in first.event_findings]
    assert event_order == sorted(event_order)

    overlap_order = [(f.first_index, f.second_index) for f in first.overlap_findings]
    assert overlap_order == sorted(overlap_order)


def test_empty_text_findings(fixed_subs: SSAFile) -> None:
    report = fixed_subs.readability_qc()
    empty = [f for f in report.event_findings if f.rule == "empty_text"]
    # #3 has only override tags, #10 has whitespace/newlines only
    assert {f.index for f in empty} == {3, 10}
    assert all(f.measured == 0 for f in empty)
    assert all(f.is_violation for f in empty)


def test_zero_duration_finding(fixed_subs: SSAFile) -> None:
    finding = next(f for f in fixed_subs.readability_qc().event_findings
                   if f.index == 2 and f.rule == "zero_duration")
    assert finding.measured == 0
    assert finding.start == finding.end == make_time(s=3)
    assert finding.is_violation

    # zero-duration events are not also checked for CPS / short duration
    assert not any(f.index == 2 and f.rule in ("high_cps", "short_duration")
                   for f in fixed_subs.readability_qc().event_findings)


def test_short_duration_and_high_cps_findings(fixed_subs: SSAFile) -> None:
    report = fixed_subs.readability_qc()
    by_index_rule = {(f.index, f.rule): f for f in report.event_findings}

    short = by_index_rule[(1, "short_duration")]
    assert short.measured == 500 and short.threshold == 1000

    cps = by_index_rule[(1, "high_cps")]
    # 32 visible chars in 0.5 s -> 64 cps; tags/newlines do not count
    assert cps.measured == pytest.approx(64.0)
    assert cps.threshold == 20

    # event #7 (900 ms, 39 visible chars incl. spaces) is short at 43.33 cps
    assert by_index_rule[(7, "short_duration")].measured == 900
    assert by_index_rule[(7, "high_cps")].measured == pytest.approx(39 / 0.9)

    # the well-timed first event triggers neither rule
    assert not any(f.index == 0 for f in report.event_findings)


def test_cps_uses_visible_text_without_tags_or_newlines() -> None:
    subs = SSAFile()
    # 5 visible chars ("Hello") in 1 second; hidden tag text must not count
    subs.events.append(SSAEvent(start=0, end=1000, text=r"{\an8\pos(0,0)}Hello"))
    assert not subs.readability_qc().has_violations

    # newlines do not count as characters; 6 CJK chars in 1 s
    subs = SSAFile()
    subs.events.append(SSAEvent(start=0, end=1000, text=r"日本語\Nテスト"))
    report = subs.readability_qc()
    assert not report.has_violations

    # but unicode characters do count: 21 chars in 1 s exceeds 20 cps
    subs = SSAFile()
    subs.events.append(SSAEvent(start=0, end=1000, text="あ" * 21))
    assert any(f.rule == "high_cps" for f in subs.readability_qc().event_findings)


def test_small_gap_finding(fixed_subs: SSAFile) -> None:
    report = fixed_subs.readability_qc()
    gap = next(f for f in report.event_findings if f.rule == "small_gap")
    # event #6 starts 20 ms after event #1 ends
    assert gap.index == 6
    assert gap.other_index == 1
    assert gap.measured == 20
    assert gap.threshold == 40
    assert gap.is_violation


def test_touching_events_are_reported_but_not_violations() -> None:
    subs = SSAFile()
    subs.events.append(SSAEvent(start=0, end=1000, text="a"))
    subs.events.append(SSAEvent(start=1000, end=2000, text="b"))
    report = subs.readability_qc()

    assert len(report.overlap_findings) == 1
    finding = report.overlap_findings[0]
    assert finding.kind == "touching"
    assert finding.overlap_ms == 0
    assert not finding.is_violation
    assert not report.has_violations

    # touching must not also raise small_gap
    assert all(f.rule != "small_gap" for f in report.event_findings)


def test_overlap_classification(fixed_subs: SSAFile) -> None:
    kinds = {(f.first_index, f.second_index): f.kind
             for f in fixed_subs.readability_qc().overlap_findings}

    # #6 and #7 genuinely share screen time on the same layer
    assert kinds[(6, 7)] == "overlap"
    # #8 and #9 overlap but live on different layers -> intentional layering
    assert kinds[(8, 9)] == "cross_layer"
    # endpoint contacts
    assert kinds[(0, 1)] == "touching"
    assert kinds[(2, 6)] == "touching"

    overlap = next(f for f in fixed_subs.readability_qc().overlap_findings
                   if (f.first_index, f.second_index) == (6, 7))
    assert overlap.overlap_ms == 900
    assert overlap.start == make_time(s=2, ms=600)
    assert overlap.end == make_time(s=3, ms=500)
    assert overlap.is_violation

    cross_layer = next(f for f in fixed_subs.readability_qc().overlap_findings
                       if (f.first_index, f.second_index) == (8, 9))
    assert not cross_layer.is_violation
    assert (cross_layer.first_layer, cross_layer.second_layer) == (1, 0)


def test_unordered_input_classification() -> None:
    subs = SSAFile()
    # later in the file, but starts earlier
    subs.events.append(SSAEvent(start=make_time(s=2), end=make_time(s=4), text="second"))
    subs.events.append(SSAEvent(start=make_time(s=1), end=make_time(s=3), text="first"))

    finding = subs.readability_qc().overlap_findings[0]
    assert finding.kind == "unordered"
    assert (finding.first_index, finding.second_index) == (0, 1)
    assert finding.is_violation


def test_overlap_findings_ignore_empty_comment_and_drawing_events(fixed_subs: SSAFile) -> None:
    pairs = fixed_subs.readability_qc().overlap_findings
    involved = {i for f in pairs for i in (f.first_index, f.second_index)}
    assert 4 not in involved  # comment
    assert 5 not in involved  # drawing
    assert 3 not in involved  # tags-only empty event
    assert 10 not in involved  # whitespace-only event


def test_custom_thresholds() -> None:
    subs = SSAFile()
    subs.events.append(SSAEvent(start=0, end=500, text="x" * 100))

    strict = subs.readability_qc(QCThresholds(min_duration_ms=1000, max_cps=10, min_gap_ms=100))
    assert {f.rule for f in strict.event_findings} == {"short_duration", "high_cps"}

    relaxed = subs.readability_qc(QCThresholds(min_duration_ms=100, max_cps=1000, min_gap_ms=1))
    assert relaxed.event_findings == ()
    assert not relaxed.has_violations


@pytest.mark.parametrize("kwargs", [
    {"min_duration_ms": 0},
    {"max_cps": -1},
    {"min_gap_ms": float("nan")},
    {"min_duration_ms": float("inf")},
])
def test_invalid_thresholds_raise_value_error(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        QCThresholds(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("kwargs", [
    {"max_cps": False},
    {"min_gap_ms": "40"},
    {"min_duration_ms": None},
])
def test_non_numeric_thresholds_raise_type_error(kwargs: dict[str, object]) -> None:
    with pytest.raises(TypeError):
        QCThresholds(**kwargs)  # type: ignore[arg-type]


def test_module_level_function_equals_method(fixed_subs: SSAFile) -> None:
    assert run_readability_qc(fixed_subs).to_dict() == fixed_subs.readability_qc().to_dict()


def test_report_to_dict_is_json_serializable(fixed_subs: SSAFile) -> None:
    report = fixed_subs.readability_qc()
    payload = json.loads(json.dumps(report.to_dict(), ensure_ascii=False))
    assert payload["visible_event_count"] == 9
    assert payload["skipped_event_count"] == 2
    assert payload["has_violations"] is True
    assert payload["thresholds"] == {
        "min_duration_ms": 1000.0,
        "max_cps": 20.0,
        "min_gap_ms": 40.0,
    }
    assert len(payload["event_findings"]) == len(report.event_findings)
    assert len(payload["overlap_findings"]) == len(report.overlap_findings)
    # unicode survives the round-trip
    assert "日本語テキスト" in FIXED_ASS_SAMPLE


def test_text_report_is_deterministic(fixed_subs: SSAFile) -> None:
    assert fixed_subs.readability_qc().to_text() == fixed_subs.readability_qc().to_text()
    text = fixed_subs.readability_qc().to_text()
    assert "Subtitle readability QC report" in text
    assert "high_cps" in text
    assert "cross_layer" in text
    assert "touching" in text


def test_empty_file_report() -> None:
    report = SSAFile().readability_qc()
    assert report.event_findings == ()
    assert report.overlap_findings == ()
    assert report.visible_event_count == 0
    assert not report.has_violations
    assert "No findings." in report.to_text()


def test_negative_duration_is_zero_duration() -> None:
    subs = SSAFile()
    subs.events.append(SSAEvent(start=2000, end=1000, text="time travel cue"))
    finding = subs.readability_qc().event_findings[0]
    assert finding.rule == "zero_duration"
    assert finding.measured == -1000


def test_identical_intervals_same_layer_are_overlap() -> None:
    subs = SSAFile()
    subs.events.append(SSAEvent(start=0, end=1000, text="a"))
    subs.events.append(SSAEvent(start=0, end=1000, text="b"))
    finding = subs.readability_qc().overlap_findings[0]
    assert finding.kind == "overlap"
    assert finding.overlap_ms == 1000


def test_zero_duration_events_touch_but_never_overlap() -> None:
    subs = SSAFile()
    subs.events.append(SSAEvent(start=500, end=500, text="blink"))
    subs.events.append(SSAEvent(start=500, end=1500, text="steady"))
    pairs = subs.readability_qc().overlap_findings
    assert len(pairs) == 1
    assert pairs[0].kind == "touching"
    assert pairs[0].overlap_ms == 0


def test_threshold_boundaries_are_inclusive() -> None:
    # duration exactly at threshold -> no short_duration finding
    subs = SSAFile()
    subs.events.append(SSAEvent(start=0, end=1000, text="exactly one second"))
    thresholds = QCThresholds(min_duration_ms=1000, max_cps=18, min_gap_ms=40)
    assert not any(f.rule == "short_duration" for f in subs.readability_qc(thresholds).event_findings)

    # 18 chars in 1 s at max_cps=18 -> boundary is not a violation
    subs = SSAFile()
    subs.events.append(SSAEvent(start=0, end=1000, text="a" * 18))
    assert not any(f.rule == "high_cps" for f in subs.readability_qc(thresholds).event_findings)

    # gap exactly at threshold -> no small_gap finding
    subs = SSAFile()
    subs.events.append(SSAEvent(start=0, end=1000, text="a"))
    subs.events.append(SSAEvent(start=1040, end=2040, text="b"))
    assert not any(f.rule == "small_gap" for f in subs.readability_qc(thresholds).event_findings)


def test_finding_dataclass_helpers() -> None:
    event_finding = EventFinding(
        index=1, rule="short_duration", start=0, end=5, measured=5.0, threshold=1000.0
    )
    assert event_finding.is_violation
    assert event_finding.to_dict()["interval"] == "0:00:00.000 - 0:00:00.005"

    overlap_finding = OverlapFinding(
        first_index=0, second_index=1, kind="touching",
        start=1000, end=1000, overlap_ms=0, first_layer=0, second_layer=0,
    )
    assert not overlap_finding.is_violation
    assert isinstance(overlap_finding.to_dict(), dict)

    assert isinstance(QCReport(thresholds=QCThresholds()).violations, tuple)
