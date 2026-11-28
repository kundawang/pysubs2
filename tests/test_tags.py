import pytest

from pysubs2 import SSAEvent, SSAFile, TagIssueCategory, make_time
from pysubs2.formats.substation import parse_tags
from pysubs2.tags import check_override_tags


#: Fixed ASS sample: bad coordinates/numbers, missing style references,
#: an unclosed block, legal adjacent tags, out-of-range relative times and
#: ordinary text that must never be mistaken for a tag.
SAMPLE_ASS = r"""[Script Info]
ScriptType: v4.00+
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1
Style: Alternate,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\pos(10,20)\clip(100,100,10,10)\rMissing Style\b1}broken tags
Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\an8\pos(16,-32)\fad(150,250)\t(500,1500,\fscx120)\rAlternate}legal adjacent tags
Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,plain C:\path {\move(0,0,100,100,500,9000)\fad(2500,100)}out of range
Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,C:\music\song.flac {\i1}hello{\i0} \N not a tag {\myext(1,2,3)} {\pos(abc,5) unclosed
Comment: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\pos(oops,1)}
"""


@pytest.fixture
def sample_subs() -> SSAFile:
    return SSAFile.from_string(SAMPLE_ASS)


def test_fixed_sample_reports_all_issues(sample_subs: SSAFile) -> None:
    issues = sample_subs.check_override_tags()
    categories = {(i.event_index, i.category) for i in issues}

    # Event 0: reversed clip rectangle and an \r reference to a missing style.
    assert (0, TagIssueCategory.BAD_COORDINATES) in categories
    assert (0, TagIssueCategory.UNKNOWN_STYLE) in categories

    # Event 2: relative times beyond the 2000 ms event duration.
    assert (2, TagIssueCategory.TIME_OUT_OF_RANGE) in categories

    # Event 3: an unclosed override block (which also hides a bad \pos number).
    assert (3, TagIssueCategory.UNCLOSED_BLOCK) in categories
    assert (3, TagIssueCategory.BAD_NUMBER) in categories

    # Event 1 contains only legal adjacent tags -> no issues.
    assert all(i.event_index != 1 for i in issues)


def test_fixed_sample_issue_locations(sample_subs: SSAFile) -> None:
    issues = check_override_tags(sample_subs)
    event0 = sample_subs.events[0].text
    event3 = sample_subs.events[3].text

    clip_issue = next(i for i in issues
                      if i.event_index == 0
                      and i.category == TagIssueCategory.BAD_COORDINATES)
    assert clip_issue.tag == r"\clip"
    assert event0[clip_issue.offset:].startswith(r"\clip(100,100,10,10)")

    style_issue = next(i for i in issues
                       if i.event_index == 0
                       and i.category == TagIssueCategory.UNKNOWN_STYLE)
    assert style_issue.tag == r"\r"
    assert "Missing Style" in style_issue.message
    assert event0[style_issue.offset:].startswith(r"\rMissing Style")

    unclosed_issue = next(i for i in issues
                          if i.event_index == 3
                          and i.category == TagIssueCategory.UNCLOSED_BLOCK)
    assert unclosed_issue.tag is None
    assert event3[unclosed_issue.offset] == "{"


def test_time_issues_are_relative_to_event_duration(sample_subs: SSAFile) -> None:
    issues = check_override_tags(sample_subs)
    time_issues = [i for i in issues
                   if i.event_index == 2
                   and i.category == TagIssueCategory.TIME_OUT_OF_RANGE]

    # \move t2 = 9000 ms and \fad fade-in = 2500 ms both exceed the
    # 2000 ms duration; \move t1 = 500 ms and fade-out = 100 ms are fine.
    assert len(time_issues) == 2
    event2 = sample_subs.events[2].text
    offending_snippets = {event2[i.offset:i.offset + 4] for i in time_issues}
    assert offending_snippets == {"9000", "2500"}
    for issue in time_issues:
        assert "2000 ms" in issue.message


def test_plain_text_and_unknown_tags_are_retained(sample_subs: SSAFile) -> None:
    issues = check_override_tags(sample_subs)

    # The escaped backslashes outside blocks and the unknown \myext
    # extension tag are tolerated; event 3's only problems are the
    # unclosed block and the bad number inside it.
    event3_issues = [i for i in issues if i.event_index == 3]
    assert {i.category for i in event3_issues} == {
        TagIssueCategory.UNCLOSED_BLOCK,
        TagIssueCategory.BAD_NUMBER,
    }
    event3 = sample_subs.events[3].text
    assert r"C:\music\song.flac" in event3
    assert r"{\myext(1,2,3)}" in event3


def test_comment_events_skipped_by_default(sample_subs: SSAFile) -> None:
    assert sample_subs.events[4].is_comment
    issues = check_override_tags(sample_subs)
    assert all(i.event_index != 4 for i in issues)

    issues_with_comments = check_override_tags(sample_subs, include_comments=True)
    comment_issues = [i for i in issues_with_comments if i.event_index == 4]
    assert len(comment_issues) == 1
    assert comment_issues[0].category == TagIssueCategory.BAD_NUMBER
    assert comment_issues[0].tag == r"\pos"


def test_issues_are_ordered_deterministically(sample_subs: SSAFile) -> None:
    issues = check_override_tags(sample_subs)
    keys = [(i.event_index, i.offset) for i in issues]
    assert keys == sorted(keys)


def test_check_does_not_modify_events(sample_subs: SSAFile) -> None:
    before = [event.copy() for event in sample_subs.events]
    check_override_tags(sample_subs)
    for original, current in zip(before, sample_subs.events):
        assert original.equals(current)


def test_parse_and_writeback_remain_compatible(sample_subs: SSAFile) -> None:
    # Existing tag parsing still works on the malformed sample.
    fragments = parse_tags(sample_subs.events[0].text,
                           styles=sample_subs.styles)
    assert any(fragment == "broken tags" for fragment, _ in fragments)

    output = sample_subs.to_string("ass")
    reparsed = SSAFile.from_string(output)
    assert sample_subs.equals(reparsed)
    for original, roundtrip in zip(sample_subs.events, reparsed.events):
        assert original.text == roundtrip.text


def test_legal_text_has_no_issues() -> None:
    subs = SSAFile()
    subs.events = [
        SSAEvent(start=make_time(s=1), end=make_time(s=3),
                 text=r"{\an8\pos(16,-32)\fad(150,250)\t(500,1500,\fscx120)}"
                      r"{\fad(0,0)}{\fnComic Sans MS\1c&HFF00FF&}normal"),
        SSAEvent(start=0, end=2000,
                 text=r"{\move(0,0,100,100,0,2000)}{\fade(255,0,255,0,500,1500,2000)}"
                      r"{\clip(0,0,100,100)}{\iclip(1,m 0 0 l 1 1)}"
                      r"{\clip(2,m 10 10 l 20 20)}{\r}{\rAlternate}"),
    ]
    subs.styles["Alternate"] = subs.styles["Default"].copy()
    assert check_override_tags(subs) == []


def test_bad_argument_count() -> None:
    subs = SSAFile()
    subs.events = [SSAEvent(start=0, end=2000, text=r"{\pos(1)}{\fad(1,2,3)}")]
    issues = check_override_tags(subs)
    assert len(issues) == 2
    assert {i.category for i in issues} == {TagIssueCategory.BAD_ARGUMENT_COUNT}
    assert issues[0].tag == r"\pos"
    assert issues[1].tag == r"\fad"
    assert subs.events[0].text[issues[0].offset:].startswith(r"\pos(1)")


def test_stray_closing_brace() -> None:
    subs = SSAFile()
    subs.events = [SSAEvent(start=0, end=2000, text=r"hello}world{\i1}x")]
    issues = check_override_tags(subs)
    assert len(issues) == 1
    issue = issues[0]
    assert issue.category == TagIssueCategory.STRAY_CLOSING_BRACE
    assert issue.tag is None
    assert subs.events[0].text[issue.offset] == "}"


def test_nested_and_unclosed_parenthesis() -> None:
    subs = SSAFile()
    subs.events = [
        SSAEvent(start=0, end=2000, text=r"{{\i1}x"),
        SSAEvent(start=0, end=2000, text=r"{\pos(1,2}y"),
    ]
    issues = check_override_tags(subs)
    assert len(issues) == 2
    nested, unclosed_paren = issues
    assert nested.category == TagIssueCategory.MALFORMED_TAG
    assert unclosed_paren.category == TagIssueCategory.MALFORMED_TAG
    assert unclosed_paren.tag == r"\pos"


def test_bad_fade_alpha() -> None:
    subs = SSAFile()
    subs.events = [SSAEvent(start=0, end=2000,
                            text=r"{\fade(255,300,255,0,500,1500,2000)}")]
    issues = check_override_tags(subs)
    assert len(issues) == 1
    assert issues[0].category == TagIssueCategory.BAD_NUMBER
    assert subs.events[0].text[issues[0].offset:].startswith("300")


def test_non_monotonic_move_times() -> None:
    subs = SSAFile()
    subs.events = [SSAEvent(start=0, end=2000,
                            text=r"{\move(0,0,10,10,1500,500)}")]
    issues = check_override_tags(subs)
    assert len(issues) == 1
    assert issues[0].category == TagIssueCategory.TIME_OUT_OF_RANGE
    assert "non-decreasing" in issues[0].message


def test_escaped_backslash_outside_block_is_not_a_tag() -> None:
    subs = SSAFile()
    subs.events = [SSAEvent(start=0, end=2000,
                            text=r"path \pos(9,9) and \rNope are plain text")]
    assert check_override_tags(subs) == []


def test_tag_issue_category_values_are_stable_strings() -> None:
    assert TagIssueCategory.UNCLOSED_BLOCK.value == "unclosed-block"
    assert TagIssueCategory.STRAY_CLOSING_BRACE.value == "stray-closing-brace"
    assert TagIssueCategory.MALFORMED_TAG.value == "malformed-tag"
    assert TagIssueCategory.BAD_ARGUMENT_COUNT.value == "bad-argument-count"
    assert TagIssueCategory.BAD_NUMBER.value == "bad-number"
    assert TagIssueCategory.BAD_COORDINATES.value == "bad-coordinates"
    assert TagIssueCategory.UNKNOWN_STYLE.value == "unknown-style"
    assert TagIssueCategory.TIME_OUT_OF_RANGE.value == "time-out-of-range"


def test_empty_block_and_bare_reset_are_legal() -> None:
    subs = SSAFile()
    subs.events = [SSAEvent(start=0, end=2000,
                            text=r"{}hello{\r}world{\r }again")]
    assert check_override_tags(subs) == []


def test_multiple_independent_issues_in_one_scan() -> None:
    subs = SSAFile()
    subs.events = [
        SSAEvent(start=0, end=1000,
                 text=r"{\pos(a,b)\fad(2000,3000)\rNope\clip(5,5,1,1)}"),
    ]
    issues = check_override_tags(subs)
    categories = [i.category for i in issues]
    # Bad numbers, an out-of-range time, unknown style and reversed clip are
    # all reported independently from a single scan, ordered by offset.
    assert categories.count(TagIssueCategory.BAD_NUMBER) == 2
    assert categories.count(TagIssueCategory.TIME_OUT_OF_RANGE) == 1
    assert TagIssueCategory.UNKNOWN_STYLE in categories
    assert TagIssueCategory.BAD_COORDINATES in categories
    assert [i.offset for i in issues] == sorted(i.offset for i in issues)


def test_zero_duration_event_accepts_only_zero_relative_times() -> None:
    subs = SSAFile()
    subs.events = [
        SSAEvent(start=5000, end=5000, text=r"{\fad(0,0)}{\t(0,0,\i1)}"),
        SSAEvent(start=5000, end=5000, text=r"{\fad(1,0)}"),
    ]
    issues = check_override_tags(subs)
    assert all(i.event_index != 0 for i in issues)
    assert len(issues) == 1
    assert issues[0].category == TagIssueCategory.TIME_OUT_OF_RANGE
    assert "0 to 0 ms" in issues[0].message


def test_backslash_digit_tags_and_unknown_extensions_retained() -> None:
    subs = SSAFile()
    subs.events = [SSAEvent(
        start=0, end=2000,
        text=r"{\1c&HFF00FF&\blur2\fscx120\ksome custom(1,2)}{\3a&H80&}")]
    assert check_override_tags(subs) == []


def test_block_after_plain_text_is_scanned() -> None:
    subs = SSAFile()
    subs.events = [SSAEvent(start=0, end=2000, text=r"plain text {\pos(1)}")]
    issues = check_override_tags(subs)
    assert len(issues) == 1
    assert issues[0].category == TagIssueCategory.BAD_ARGUMENT_COUNT
    assert subs.events[0].text[issues[0].offset:].startswith(r"\pos(1)")
