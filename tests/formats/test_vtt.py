"""
pysubs2.formats.vtt tests

"""

import warnings
from textwrap import dedent

import pytest

from pysubs2 import SSAEvent, SSAFile, make_time
from pysubs2.formats.webvtt import WebVTTRegion, WebVTTStyle
from pysubs2.warnings import (
    PossibleMissedSubtitleWarning,
    WebVTTDuplicateIDWarning,
    WebVTTInvalidStructureWarning,
    WebVTTInvalidValueWarning,
    WebVTTUnresolvedRegionReferenceWarning,
)


def test_simple_write() -> None:
    subs = SSAFile()

    e1 = SSAEvent()
    e1.start = 0
    e1.end = 60000
    e1.text = "An example subtitle."

    e2 = SSAEvent()
    e2.start = 60000
    e2.end = 120000
    e2.text = "Subtitle number\\Ntwo."

    e3 = SSAEvent()
    e3.start = 60000
    e3.end = 120000
    e3.text = "Invisible subtitle."
    e3.is_comment = True

    subs.append(e1)
    subs.append(e2)
    subs.append(e3)

    ref = dedent("""\
    WEBVTT
    
    1
    00:00:00.000 --> 00:01:00.000
    An example subtitle.

    2
    00:01:00.000 --> 00:02:00.000
    Subtitle number
    two.
    """)

    text = subs.to_string("vtt")
    assert text.strip() == ref.strip()


def test_writes_in_time_order() -> None:
    subs = SSAFile()

    e1 = SSAEvent()
    e1.start = 0
    e1.end = 60000
    e1.text = "An example subtitle."

    e2 = SSAEvent()
    e2.start = 60000
    e2.end = 120000
    e2.text = "Subtitle number\\Ntwo."

    subs.append(e2)
    subs.append(e1)

    ref = dedent("""\
    WEBVTT
    
    1
    00:00:00.000 --> 00:01:00.000
    An example subtitle.

    2
    00:01:00.000 --> 00:02:00.000
    Subtitle number
    two.
    """)

    text = subs.to_string("vtt")
    assert text.strip() == ref.strip()


def test_simple_read() -> None:
    text = dedent("""\
    WEBVTT
    
    1
    00:00:00.000 --> 00:01:00.000
    An example subtitle.

    2
    00:01:00.000 --> 00:02:00.000
    Subtitle number
    two.
    """)

    ref = SSAFile()
    ref.append(SSAEvent(start=0, end=make_time(m=1), text="An example subtitle."))
    ref.append(SSAEvent(start=make_time(m=1), end=make_time(m=2), text="Subtitle number\\Ntwo."))

    subs = SSAFile.from_string(text)
    assert subs.equals(ref)


def test_read_complex() -> None:
    # regression test for #30
    text = dedent("""\
    WEBVTT
    X-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:0

    00:50.099 --> 00:53.299 line:85% align:middle
    Cuidem do seu grupo.
    Cuidem de suas fileiras.

    01:54.255 --> 01:55.455 line:85% align:middle
    Parem!

    01:58.155 --> 01:59.555 line:85% align:middle
    E, parem!
    """)

    ref = SSAFile()
    ref.vtt_header_lines = ["X-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:0"]
    settings = (("line", "85%"), ("align", "middle"))
    ref.append(SSAEvent(start=make_time(s=50, ms=99), end=make_time(s=53, ms=299),
                        text=r"Cuidem do seu grupo.\NCuidem de suas fileiras.",
                        vtt_settings=settings))
    ref.append(SSAEvent(start=make_time(m=1, s=54, ms=255), end=make_time(m=1, s=55, ms=455),
                        text="Parem!", vtt_settings=settings))
    ref.append(SSAEvent(start=make_time(m=1, s=58, ms=155), end=make_time(m=1, s=59, ms=555),
                        text="E, parem!", vtt_settings=settings))

    subs = SSAFile.from_string(text)
    assert subs.equals(ref)


# ---------------------------------------------------------------------------
# REGION / STYLE block support
# ---------------------------------------------------------------------------


TWO_REGION_VTT = dedent("""\
WEBVTT

REGION
id:top
width:40%
lines:3
regionanchor:0%,0%
viewportanchor:10%,10%
scroll:up

REGION
id:bottom
width:80%
lines:2
regionanchor:50%,100%
viewportanchor:50%,100%

STYLE
::cue {
  color: red;
}

STYLE
::cue(.warning) {
  color: yellow;
}

1
00:00:00.000 --> 00:01:00.000 region:top
Top region cue.

2
00:01:00.000 --> 00:02:00.000 region:bottom align:middle line:80%
Bottom region cue.

3
00:02:00.000 --> 00:03:00.000
Cue without a region.
""")


def _two_region_reference_file() -> SSAFile:
    subs = SSAFile()
    subs.vtt_regions = [
        WebVTTRegion(
            id="top", width="40%", lines=3,
            regionanchor=("0%", "0%"), viewportanchor=("10%", "10%"),
            scroll="up"
        ),
        WebVTTRegion(
            id="bottom", width="80%", lines=2,
            regionanchor=("50%", "100%"), viewportanchor=("50%", "100%")
        ),
    ]
    subs.vtt_styles = [
        WebVTTStyle(css="::cue {\n  color: red;\n}"),
        WebVTTStyle(css="::cue(.warning) {\n  color: yellow;\n}"),
    ]
    subs.append(SSAEvent(start=0, end=make_time(m=1), text="Top region cue.", vtt_region="top"))
    subs.append(SSAEvent(
        start=make_time(m=1), end=make_time(m=2), text="Bottom region cue.",
        vtt_region="bottom", vtt_settings=(("align", "middle"), ("line", "80%"))
    ))
    subs.append(SSAEvent(start=make_time(m=2), end=make_time(m=3), text="Cue without a region."))
    return subs


def test_read_regions_and_styles() -> None:
    subs = SSAFile.from_string(TWO_REGION_VTT)

    assert subs.vtt_regions == [
        WebVTTRegion(
            id="top", width="40%", lines=3,
            regionanchor=("0%", "0%"), viewportanchor=("10%", "10%"), scroll="up"
        ),
        WebVTTRegion(
            id="bottom", width="80%", lines=2,
            regionanchor=("50%", "100%"), viewportanchor=("50%", "100%")
        ),
    ]
    assert subs.vtt_styles == [
        WebVTTStyle(css="::cue {\n  color: red;\n}"),
        WebVTTStyle(css="::cue(.warning) {\n  color: yellow;\n}"),
    ]

    assert [e.vtt_region for e in subs] == ["top", "bottom", None]
    assert subs[0].vtt_settings == ()
    assert subs[1].vtt_settings == (("align", "middle"), ("line", "80%"))
    assert subs[2].vtt_settings == ()

    # STYLE / REGION blocks never become cue text
    assert all("REGION" not in e.text and "STYLE" not in e.text and "::cue" not in e.text
               for e in subs)


def test_two_region_roundtrip() -> None:
    subs = SSAFile.from_string(TWO_REGION_VTT)
    ref = _two_region_reference_file()
    assert subs.equals(ref)

    # Re-read of the written output must carry identical region/style information.
    rewritten = SSAFile.from_string(subs.to_string("vtt"))
    assert rewritten.equals(ref)
    assert rewritten.vtt_regions == ref.vtt_regions
    assert rewritten.vtt_styles == ref.vtt_styles
    assert [(e.vtt_region, e.vtt_settings) for e in rewritten] == [
        ("top", ()),
        ("bottom", (("align", "middle"), ("line", "80%"))),
        (None, ()),
    ]


def test_written_vtt_is_well_formed() -> None:
    subs = SSAFile.from_string(TWO_REGION_VTT)
    out = subs.to_string("vtt")

    # header first, then STYLE/REGION blocks, then cues; blocks blank-line separated
    assert out.startswith("WEBVTT\n\nSTYLE\n")
    style_pos = out.index("STYLE")
    region_pos = out.index("REGION")
    cue_pos = out.index("00:00:00.000")
    assert style_pos < region_pos < cue_pos
    assert "\n\n\n" not in out  # no stray double blank lines

    # every cue keeps its region reference on its timestamp line
    assert "00:00:00.000 --> 00:01:00.000 region:top\n" in out
    assert "region:bottom align:middle line:80%" in out or \
           "align:middle line:80% region:bottom" in out


def test_unknown_region_settings_are_preserved() -> None:
    text = dedent("""\
    WEBVTT

    REGION
    id:r1 width:50% x-vendor:frobnicate regionanchor:25%,75%

    00:00:00.000 --> 00:00:01.000 region:r1 position:10% x-custom:yes
    hi
    """)
    with warnings.catch_warnings():
        warnings.simplefilter("error", WebVTTInvalidValueWarning)
        subs = SSAFile.from_string(text)

    region = subs.vtt_regions[0]
    assert region.id == "r1"
    assert region.width == "50%"
    assert region.regionanchor == ("25%", "75%")
    assert region.extra_settings == (("x-vendor", "frobnicate"),)
    assert dict(subs[0].vtt_settings)["x-custom"] == "yes"

    out = subs.to_string("vtt")
    assert "x-vendor:frobnicate" in out
    assert "x-custom:yes" in out

    # round-trips unchanged at the model level
    assert SSAFile.from_string(out).equals(subs)


def test_duplicate_region_id_first_definition_wins() -> None:
    text = dedent("""\
    WEBVTT

    REGION
    id:r1 width:50%

    REGION
    id:r1 width:90% lines:9

    00:00:00.000 --> 00:00:01.000 region:r1
    hi
    """)
    with pytest.warns(WebVTTDuplicateIDWarning):
        subs = SSAFile.from_string(text)

    assert len(subs.vtt_regions) == 1
    assert subs.vtt_regions[0].width == "50%"
    assert subs.vtt_regions[0].lines is None
    assert subs[0].vtt_region == "r1"


def test_missing_region_reference_is_kept_but_warns() -> None:
    text = dedent("""\
    WEBVTT

    00:00:00.000 --> 00:00:01.000 region:ghost
    hi
    """)
    with pytest.warns(WebVTTUnresolvedRegionReferenceWarning):
        subs = SSAFile.from_string(text)

    assert subs.vtt_regions == []
    assert subs[0].vtt_region == "ghost"
    # the dangling reference is still written back verbatim
    assert "region:ghost" in subs.to_string("vtt")


def test_blocks_after_first_cue_are_rejected() -> None:
    text = dedent("""\
    WEBVTT

    00:00:00.000 --> 00:00:01.000
    first cue

    REGION
    id:late

    STYLE
    ::cue { color: red; }

    00:00:02.000 --> 00:00:03.000
    second cue
    """)
    with pytest.warns(WebVTTInvalidStructureWarning) as record:
        subs = SSAFile.from_string(text)

    assert len([w for w in record if w.category is WebVTTInvalidStructureWarning]) == 2
    assert subs.vtt_regions == []
    assert subs.vtt_styles == []
    assert len(subs) == 2
    assert all("REGION" not in e.text and "::cue" not in e.text for e in subs)


def test_invalid_region_and_cue_values_warn_and_are_dropped() -> None:
    text = dedent("""\
    WEBVTT

    REGION
    id:r1 width:200% lines:abc scroll:sideways regionanchor:50%,50% notasetting

    00:00:00.000 --> 00:00:01.000 region:r1 badtoken line:10%
    hi
    """)
    with pytest.warns(WebVTTInvalidValueWarning) as record:
        subs = SSAFile.from_string(text)

    messages = " ".join(str(w.message) for w in record)
    assert "width" in messages and "lines" in messages and "scroll" in messages
    assert "badtoken" in messages and "notasetting" in messages

    region = subs.vtt_regions[0]
    assert region.width is None
    assert region.lines is None
    assert region.scroll is None
    assert region.regionanchor == ("50%", "50%")
    assert subs[0].vtt_settings == (("line", "10%"),)

    out = subs.to_string("vtt")
    assert "200%" not in out and "sideways" not in out and "badtoken" not in out


def test_note_blocks_are_never_cues() -> None:
    text = dedent("""\
    WEBVTT

    NOTE
    a header comment mentioning REGION and STYLE

    NOTE a trailing inline comment

    00:00:00.000 --> 00:00:01.000
    real cue
    """)
    subs = SSAFile.from_string(text)
    assert len(subs) == 1
    assert subs[0].text == "real cue"
    assert subs.vtt_regions == [] and subs.vtt_styles == []


def test_header_lines_are_preserved() -> None:
    text = dedent("""\
    WEBVTT
    X-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:0

    00:00:00.000 --> 00:00:01.000
    hi
    """)
    subs = SSAFile.from_string(text)
    assert subs.vtt_header_lines == ["X-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:0"]
    out = subs.to_string("vtt")
    assert out.startswith("WEBVTT\nX-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:0\n\n")


def test_crlf_and_bom_input() -> None:
    text = "\ufeffWEBVTT\r\n\r\nREGION\r\nid:r1\r\n\r\n00:00:00.000 --> 00:00:01.000 region:r1\r\nhi\r\n"
    subs = SSAFile.from_string(text)
    assert subs.format == "vtt"
    assert subs.vtt_regions[0].id == "r1"
    assert subs[0].vtt_region == "r1"
    assert SSAFile.from_string(subs.to_string("vtt")).equals(subs)


def test_malformed_blocks_warn_instead_of_crashing() -> None:
    for text in (
        "WEBVTT\n\nGARBAGE\nno timestamps\n",
        "WEBVTT\n\n00:00:01.000 --> oops\n",
        "WEBVTT\n\n00:00:01.000 00:00:02.000\nno arrow\n",
    ):
        with pytest.warns(PossibleMissedSubtitleWarning):
            subs = SSAFile.from_string(text)
        assert len(subs) == 0


def test_programmatic_region_api_roundtrip() -> None:
    subs = _two_region_reference_file()
    out = subs.to_string("vtt")
    reread = SSAFile.from_string(out)
    assert reread.vtt_regions == subs.vtt_regions
    assert reread.vtt_styles == subs.vtt_styles
    assert reread.equals(subs)


def test_srt_ignores_vtt_only_constructs() -> None:
    # SRT reader must not treat REGION/STYLE-looking content as cues
    srt = dedent("""\
    1
    00:00:00,000 --> 00:00:01,000
    hello
    """)
    subs = SSAFile.from_string(srt)
    assert len(subs) == 1
    assert subs.vtt_regions == [] and subs.vtt_styles == []
    assert subs[0].vtt_region is None
    assert "WEBVTT" not in subs.to_string("srt")


def test_vtt_without_blocks_stays_compatible() -> None:
    text = dedent("""\
    WEBVTT

    00:00:00.000 --> 00:00:01.000
    hi
    """)
    subs = SSAFile.from_string(text)
    assert subs.vtt_regions == [] and subs.vtt_styles == [] and subs.vtt_header_lines == []
    out = subs.to_string("vtt")
    assert out == "WEBVTT\n\n1\n00:00:00.000 --> 00:00:01.000\nhi\n\n"


def test_vtt_json_roundtrip_keeps_region_data() -> None:
    subs = _two_region_reference_file()
    via_json = SSAFile.from_string(subs.to_string("json"), "json")
    assert via_json.equals(subs)
    assert via_json[0].vtt_region == "top"
    assert via_json[1].vtt_settings == (("align", "middle"), ("line", "80%"))
    assert isinstance(via_json[1].vtt_settings, tuple)
