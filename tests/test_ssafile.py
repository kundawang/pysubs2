import pytest

from pysubs2 import RetimeError, SSAEvent, SSAFile, SSAStyle, make_time


def test_repr_default() -> None:
    subs = SSAFile()
    ref = "<SSAFile with 0 events and 1 styles>"
    assert repr(subs) == ref


def test_repr_simple() -> None:
    subs = SSAFile()
    subs.append(SSAEvent(start=make_time(m=5), end=make_time(m=6)))
    subs.append(SSAEvent(start=make_time(m=125), end=make_time(m=126)))
    subs.append(SSAEvent(start=make_time(m=15), end=make_time(m=16)))
    subs.styles["style1"] = SSAStyle()
    subs.styles["style2"] = SSAStyle()
    ref = "<SSAFile with 3 events and 3 styles, last timestamp 2:06:00>"
    assert repr(subs) == ref


def test_shift() -> None:
    #TODO: write more tests
    subs = SSAFile()

    with pytest.raises(ValueError):
        subs.shift(frames=5)

    with pytest.raises(ValueError):
        subs.shift(fps=23.976)

    with pytest.raises(ValueError):
        subs.shift(frames=5, fps=-1)


def test_import_styles() -> None:
    red1 = SSAStyle()
    red2 = SSAStyle()
    green = SSAStyle()
    subs1 = SSAFile()
    subs2 = SSAFile()

    def prepare() -> None:
        subs1.styles = {}
        subs2.styles = {}
        subs1.styles["green"] = green
        subs1.styles["red"] = red1
        subs2.styles["red"] = red2

    prepare()
    subs2.import_styles(subs1)
    assert subs2.styles["green"] is green
    assert subs2.styles["red"] is red1

    prepare()
    subs2.import_styles(subs1, overwrite=False)
    assert subs2.styles["green"] is green
    assert subs2.styles["red"] is red2

    with pytest.raises(TypeError):
        subs2.import_styles({})  # type: ignore[arg-type]


def test_rename_style() -> None:
    subs = SSAFile()
    red = SSAStyle()
    green = SSAStyle()

    def prepare() -> None:
        subs.events = [SSAEvent(style="red"), SSAEvent(style="unrelated")]
        subs.styles = {"red": red, "green": green}

    prepare()
    subs.rename_style("red", "blue")
    assert "red" not in subs.styles
    assert subs.styles["blue"] is red
    assert subs[0].style == "blue"
    assert subs[1].style == "unrelated"

    prepare()
    with pytest.raises(ValueError):
        # cannot delete style via move
        subs.rename_style("red", "green")

    prepare()
    with pytest.raises(ValueError):
        subs.rename_style("red", "illegal,name")
    with pytest.raises(ValueError):
        subs.rename_style("red", "illegal\nname")
    with pytest.raises(KeyError):
        subs.rename_style("nonexistent-style", "blue")


def test_transform_framerate() -> None:
    subs = SSAFile()
    subs.append(SSAEvent(start=0, end=10))
    subs.append(SSAEvent(start=1000, end=1010))

    with pytest.raises(ValueError):
        subs.transform_framerate(1, 0)
    with pytest.raises(ValueError):
        subs.transform_framerate(1, -1)
    with pytest.raises(ValueError):
        subs.transform_framerate(0, 1)
    with pytest.raises(ValueError):
        subs.transform_framerate(-1, 1)

    subs.transform_framerate(10, 20)
    assert subs[0] == SSAEvent(start=0, end=5)
    assert subs[1] == SSAEvent(start=500, end=505)


# Fixed three-anchor sample used by the retime tests: identity mapping up to
# 60 s, then the target runs faster (60 s of source compressed to 58 s).
THREE_ANCHORS = [(0, 0), (60_000, 60_000), (120_000, 118_000)]


def test_retime_three_anchors() -> None:
    subs = SSAFile()
    subs.append(SSAEvent(start=10_000, end=20_000, text="first segment"))
    subs.append(SSAEvent(start=90_000, end=120_000, text="second segment"))
    subs.append(SSAEvent(start=30_000, end=90_000, text="crossing anchor"))
    subs.append(SSAEvent(start=150_000, end=180_000, text="beyond last anchor"))

    subs.retime(THREE_ANCHORS)

    # first segment maps identically
    assert subs[0] == SSAEvent(start=10_000, end=20_000)
    # second segment: 60000 + (t - 60000) * 58000/60000
    assert subs[1] == SSAEvent(start=89_000, end=118_000)
    # event crossing the middle anchor keeps a continuous duration:
    # 30 s at scale 1 + 30 s at scale 29/30 = 59 s
    assert subs[2] == SSAEvent(start=30_000, end=89_000)
    assert subs[2].duration == 30_000 + 30_000 * 29 / 30
    # beyond the last anchor, the last segment's slope is extrapolated
    assert subs[3] == SSAEvent(start=147_000, end=176_000)

    # text, styles and order are unchanged
    assert [ev.text for ev in subs] == ["first segment", "second segment", "crossing anchor", "beyond last anchor"]
    assert [ev.style for ev in subs] == ["Default"] * 4


def test_retime_output_is_monotonic() -> None:
    subs = SSAFile()
    subs.append(SSAEvent(start=10_000, end=20_000))
    subs.append(SSAEvent(start=30_000, end=89_000))
    subs.append(SSAEvent(start=89_000, end=120_000))
    subs.append(SSAEvent(start=150_000, end=180_000))

    subs.retime(THREE_ANCHORS)

    starts = [ev.start for ev in subs]
    ends = [ev.end for ev in subs]
    assert starts == sorted(starts)
    assert ends == sorted(ends)
    for ev in subs:
        assert ev.start <= ev.end


def test_retime_zero_length_event() -> None:
    subs = SSAFile()
    subs.append(SSAEvent(start=90_000, end=90_000))
    subs.append(SSAEvent(start=60_000, end=60_000))

    subs.retime(THREE_ANCHORS)

    assert subs[0] == SSAEvent(start=89_000, end=89_000)
    assert subs[1] == SSAEvent(start=60_000, end=60_000)


def test_retime_shared_endpoint_stays_shared() -> None:
    # rounding must not pull adjacent events apart or make them overlap
    subs = SSAFile()
    subs.append(SSAEvent(start=89_000, end=90_001))
    subs.append(SSAEvent(start=90_001, end=91_000))

    subs.retime(THREE_ANCHORS)

    assert subs[0].end == subs[1].start
    assert subs[0].start <= subs[0].end <= subs[1].end


def test_retime_invalid_anchors() -> None:
    subs = SSAFile()
    subs.append(SSAEvent(start=0, end=1000))

    with pytest.raises(ValueError):
        subs.retime([])
    with pytest.raises(ValueError):
        subs.retime([(0, 0)])
    with pytest.raises(ValueError):
        subs.retime([(0, 0), (60_000, 60_000), (60_000, 70_000)])  # duplicate source
    with pytest.raises(ValueError):
        subs.retime([(60_000, 60_000), (0, 0)])  # reversed source
    with pytest.raises(ValueError):
        subs.retime([(0, 60_000), (60_000, 50_000)])  # decreasing target
    with pytest.raises(ValueError):
        subs.retime([(0, 0), (60_000, 60_000), (120_000, 118_000), (120_000, 119_000)])  # duplicate source

    # failed validation leaves the file unmodified
    assert subs[0] == SSAEvent(start=0, end=1000)


def test_retime_move_and_fad_within_single_segment() -> None:
    subs = SSAFile()
    subs.append(SSAEvent(start=90_000, end=100_000,
                         text=r"{\move(0,0,100,100,0,3000)\fad(255,0,255,0,1000,2000,3000)}Hello"))
    subs.append(SSAEvent(start=90_000, end=100_000,
                         text=r"{\fade(255,0,255,0,1000,2000,3000)\t(0,3000,\fs30)}{\k30}karaoke"))

    subs.retime(THREE_ANCHORS)

    # second segment scale is 29/30: 1000 -> 967, 2000 -> 1933, 3000 -> 2900
    assert subs[0].text == r"{\move(0,0,100,100,0,2900)\fad(255,0,255,0,967,1933,2900)}Hello"
    assert subs[1].text == r"{\fade(255,0,255,0,967,1933,2900)\t(0,2900,\fs30)}{\k29}karaoke"

    # events in the identity segment are retimed but their tags stay intact
    subs2 = SSAFile()
    subs2.append(SSAEvent(start=10_000, end=20_000, text=r"{\move(0,0,100,100,0,3000)}Hello"))
    subs2.retime(THREE_ANCHORS)
    assert subs2[0].text == r"{\move(0,0,100,100,0,3000)}Hello"


def test_retime_timed_tags_crossing_segments_raise() -> None:
    for text in (r"{\fad(255,0,255,0,1000,2000,3000)}fade",
                 r"{\move(0,0,100,100,0,3000)}move",
                 r"{\t(0,3000,\fs30)}transform",
                 r"{\k50}karaoke"):
        subs = SSAFile()
        subs.append(SSAEvent(start=10_000, end=20_000, text="untouched"))
        subs.append(SSAEvent(start=30_000, end=90_000, text=text))

        with pytest.raises(RetimeError):
            subs.retime(THREE_ANCHORS)

        # the error is raised before any event is modified
        assert subs[0] == SSAEvent(start=10_000, end=20_000)
        assert subs[1] == SSAEvent(start=30_000, end=90_000)


def test_retime_untimed_tags_crossing_segments_are_fine() -> None:
    subs = SSAFile()
    subs.append(SSAEvent(start=30_000, end=90_000, text=r"{\pos(100,200)\fs30}static tags"))
    subs.append(SSAEvent(start=30_000, end=90_000, text=r"{\move(0,0,100,100)}move without times"))

    subs.retime(THREE_ANCHORS)

    assert subs[0] == SSAEvent(start=30_000, end=89_000)
    assert subs[0].text == r"{\pos(100,200)\fs30}static tags"
    assert subs[1] == SSAEvent(start=30_000, end=89_000)
    assert subs[1].text == r"{\move(0,0,100,100)}move without times"


def test_insertion_of_wrong_type() -> None:
    subs = SSAFile()
    subs.append(SSAEvent())

    with pytest.raises(TypeError):
        subs.append(42)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        subs.insert(42)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        subs[0] = 42  # type: ignore[call-overload]


def test_slice_api() -> None:
    subs = SSAFile()
    subs[:] = [
        SSAEvent(text="A"),
        SSAEvent(text="B"),
        SSAEvent(text="C")
    ]
    assert subs[0].text == "A"
    assert subs[-1].text == "C"

    bc = subs[1:]
    assert len(bc) == 2
    assert bc[0].text == "B"
    assert bc[1].text == "C"

    del subs[1:]
    assert len(subs) == 1
    assert subs[0].text == "A"

    subs[:] = (SSAEvent(text=c) for c in "XYZ")
    assert len(subs) == 3
    assert subs[0].text == "X"
    assert subs[1].text == "Y"
    assert subs[2].text == "Z"
