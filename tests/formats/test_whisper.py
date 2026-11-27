import copy

import pytest

import pysubs2
from pysubs2.warnings import PossibleMissedSubtitleWarning

TRANSCRIBE_RESULT = {
    'text': ' And so my fellow Americans ask not what your country can do for you, ask what you can do for your country.',
    'segments': [{'id': 0, 'seek': 0, 'start': 0.0, 'end': 7.6000000000000005,
                  'text': ' And so my fellow Americans ask not what your country can do for you,',
                  'tokens': [50364, 400, 370, 452, 7177, 6280, 1029, 406, 437, 428, 1941, 393, 360, 337, 291, 11, 50744,
                             50744, 1029, 437, 291, 393, 360, 337, 428, 1941, 13, 50894], 'temperature': 0.0,
                  'avg_logprob': -0.39726984089818496, 'compression_ratio': 1.3417721518987342,
                  'no_speech_prob': 0.09207311272621155},
                 {'id': 1, 'seek': 760, 'start': 7.6, 'end': 36.6, 'text': ' ask what you can do for your country.',
                  'tokens': [50364, 1029, 437, 291, 393, 360, 337, 428, 1941, 13, 51814], 'temperature': 0.0,
                  'avg_logprob': -0.4266586701075236, 'compression_ratio': 0.8809523809523809,
                  'no_speech_prob': 0.0026147987227886915}], 'language': 'en'}


WHISPER_JAX_INPUT = """\
[01:14.500 -> 01:15.500]  Okay.
[01:15.500 -> 01:17.500]  You know you can't smoke weed and drive, right?
[01:17.500 -> 01:19.500]  That's a DWI, man.
[01:19.500 -> 01:20.500]  Really?
[01:20.500 -> 01:21.500]  Yeah.
[01:22.500 -> 01:25.000]  And the reason I'm saying that is I can smell it, right?
[01:25.000 -> 01:29.000]  And I don't know if it's literally all over you.
[01:29.000 -> 01:32.000]  Or what's all that all over your shirt and your pants?
[01:32.000 -> 01:34.000]  Yeah, I know what I should say.
[01:34.000 -> 01:36.000]  It's like it's all over you, man.
[01:36.000 -> 01:38.000]  Hey, come on, dude.
[01:38.000 -> 01:40.000]  Yeah.
[01:40.000 -> 01:44.000]  So, if you drink and drive, it's a DWI, right?
[01:44.000 -> 01:47.880]  If you smoke weed and drive drive it's the DWI. They're both legal
xxx
"""

WHISPER_JAX_OUTPUT_SRT = r"""
1
00:01:14,500 --> 00:01:15,500
Okay.

2
00:01:15,500 --> 00:01:17,500
You know you can't smoke weed and drive, right?

3
00:01:17,500 --> 00:01:19,500
That's a DWI, man.

4
00:01:19,500 --> 00:01:20,500
Really?

5
00:01:20,500 --> 00:01:21,500
Yeah.

6
00:01:22,500 --> 00:01:25,000
And the reason I'm saying that is I can smell it, right?

7
00:01:25,000 --> 00:01:29,000
And I don't know if it's literally all over you.

8
00:01:29,000 --> 00:01:32,000
Or what's all that all over your shirt and your pants?

9
00:01:32,000 --> 00:01:34,000
Yeah, I know what I should say.

10
00:01:34,000 --> 00:01:36,000
It's like it's all over you, man.

11
00:01:36,000 --> 00:01:38,000
Hey, come on, dude.

12
00:01:38,000 --> 00:01:40,000
Yeah.

13
00:01:40,000 --> 00:01:44,000
So, if you drink and drive, it's a DWI, right?

14
00:01:44,000 --> 00:01:47,880
If you smoke weed and drive drive it's the DWI. They're both legal
"""


def test_read_whisper_transcript_dict() -> None:
    subs = pysubs2.load_from_whisper(TRANSCRIBE_RESULT)

    e1, e2 = subs
    assert e1.start == 0
    assert e1.end == 7600
    assert e1.text == "And so my fellow Americans ask not what your country can do for you,"
    assert e2.start == 7600
    assert e2.end == 36600
    assert e2.text == "ask what you can do for your country."


def test_read_whisper_segments_list() -> None:
    subs = pysubs2.load_from_whisper(TRANSCRIBE_RESULT["segments"])  # type: ignore[arg-type]

    e1, e2 = subs
    assert e1.start == 0
    assert e1.end == 7600
    assert e1.text == "And so my fellow Americans ask not what your country can do for you,"
    assert e2.start == 7600
    assert e2.end == 36600
    assert e2.text == "ask what you can do for your country."


WORD_TRANSCRIPT = {
    "segments": [{
        "start": 0.0,
        "end": 3.0,
        "text": " Hello world. Again",
        "words": [
            {"word": " Hello", "start": 0.0004, "end": 0.5004},
            {"word": " world.", "start": 0.5006, "end": 0.9996},
            {"word": " Again", "start": 2.0004, "end": 2.4996},
        ],
    }],
}


def test_load_from_whisper_words_groups_on_pause() -> None:
    subs = pysubs2.load_from_whisper(WORD_TRANSCRIPT, group_words=True)

    assert len(subs) == 2

    e1, e2 = subs
    # Cue boundaries come from the first/last word and are rounded to milliseconds.
    assert (e1.start, e1.end) == (0, 1000)
    assert e1.text == "Hello world."
    assert (e2.start, e2.end) == (2000, 2500)
    assert e2.text == "Again"


def test_load_from_whisper_words_grouping_is_opt_in() -> None:
    subs = pysubs2.load_from_whisper(WORD_TRANSCRIPT)

    assert len(subs) == 1
    e1, = subs
    assert (e1.start, e1.end) == (0, 3000)
    assert e1.text == "Hello world. Again"


def test_load_from_whisper_words_max_chars() -> None:
    subs = pysubs2.load_from_whisper(WORD_TRANSCRIPT, group_words=True, max_pause=None, max_chars=10)

    assert [e.text for e in subs] == ["Hello", "world.", "Again"]
    assert [(e.start, e.end) for e in subs] == [(0, 500), (501, 1000), (2000, 2500)]


def test_load_from_whisper_words_falls_back_without_words() -> None:
    segments = copy.deepcopy(TRANSCRIBE_RESULT["segments"])
    for segment in segments:
        segment.pop("words", None)

    subs = pysubs2.load_from_whisper(segments, group_words=True)  # type: ignore[arg-type]

    assert len(subs) == 2
    assert subs[0].text == "And so my fellow Americans ask not what your country can do for you,"
    assert subs[1].text == "ask what you can do for your country."


def test_load_from_whisper_words_does_not_modify_input() -> None:
    original = copy.deepcopy(WORD_TRANSCRIPT)
    pysubs2.load_from_whisper(WORD_TRANSCRIPT, group_words=True)
    assert WORD_TRANSCRIPT == original


def test_load_from_whisper_words_timing_edge_cases() -> None:
    segments = [{
        "start": 10.0,
        "end": 20.0,
        "text": " out of bounds reversed overlap empty",
        "words": [
            # Out of bounds: clamped to the segment.
            {"word": " out", "start": 5.0, "end": 11.0},
            {"word": " of", "start": 19.0, "end": 25.0},
            # Reversed timestamps: zero-duration word.
            {"word": " bounds", "start": 13.0, "end": 12.0},
            # Overlapping word: starts when the previous word ends.
            {"word": " reversed", "start": 12.5, "end": 14.0},
            # Empty word: ignored.
            {"word": "   ", "start": 14.0, "end": 14.0},
            {"word": " overlap", "start": 15.0, "end": 16.0},
            {"word": " empty", "start": 17.0, "end": 18.0},
        ],
    }]

    subs = pysubs2.load_from_whisper(segments, group_words=True, max_pause=None, max_chars=None)

    assert len(subs) == 1
    e1, = subs
    assert (e1.start, e1.end) == (10_000, 20_000)
    assert e1.text == "out of bounds reversed overlap empty"


def test_load_from_whisper_words_do_not_cross_segments() -> None:
    segments = [
        {"start": 0.0, "end": 1.0, "text": " Hello",
         "words": [{"word": " Hello", "start": 0.0, "end": 1.0}]},
        {"start": 1.0, "end": 2.0, "text": " world",
         "words": [{"word": " world", "start": 1.0, "end": 2.0}]},
    ]

    subs = pysubs2.load_from_whisper(segments, group_words=True, max_pause=None, max_chars=None)

    # Even though there is no pause and few characters, the cues stay separate.
    assert [(e.start, e.end, e.text) for e in subs] == [(0, 1000, "Hello"), (1000, 2000, "world")]


def test_load_from_whisper_words_invalid_options() -> None:
    with pytest.raises(ValueError, match="max_pause"):
        pysubs2.load_from_whisper(WORD_TRANSCRIPT, group_words=True, max_pause=-1.0)
    with pytest.raises(ValueError, match="max_chars"):
        pysubs2.load_from_whisper(WORD_TRANSCRIPT, group_words=True, max_chars=0)


def test_parse_whisper_jax() -> None:
    with pytest.warns(PossibleMissedSubtitleWarning, match="Possible missed subtitle at line 15"):
        subs = pysubs2.SSAFile.from_string(WHISPER_JAX_INPUT)
    assert subs.to_string("srt").strip() == WHISPER_JAX_OUTPUT_SRT.strip()
