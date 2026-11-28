__all__ = [
    "PossibleMissedSubtitleWarning",
    "Pysubs2Warning",
    "SubtitleAttributeWarning",
    "TimestampOverflow",
    "TimestampUnderflow",
    "WebVTTDuplicateIDWarning",
    "WebVTTInvalidStructureWarning",
    "WebVTTInvalidValueWarning",
    "WebVTTUnresolvedRegionReferenceWarning",
]


class Pysubs2Warning(UserWarning):
    """Base class for pysubs2 warnings."""


class PossibleMissedSubtitleWarning(Pysubs2Warning):
    """The parser suspects that a subtitle was skipped due to being too malformed"""


class SubtitleAttributeWarning(Pysubs2Warning):
    """Generic warning related to a subtitle event attribute"""


class TimestampOverflow(SubtitleAttributeWarning):
    """During saving, a timestamp was greater than what the output format allows, it was clamped to maximum value"""


class TimestampUnderflow(SubtitleAttributeWarning):
    """During saving, a timestamp negative, it was clamped to zero"""


class WebVTTInvalidStructureWarning(Pysubs2Warning):
    """A WebVTT block appeared where it is not allowed (eg. REGION after the first cue)"""


class WebVTTDuplicateIDWarning(Pysubs2Warning):
    """A WebVTT region id was defined more than once; the first definition was kept"""


class WebVTTInvalidValueWarning(Pysubs2Warning):
    """A WebVTT setting had a value that could not be parsed and was ignored"""


class WebVTTUnresolvedRegionReferenceWarning(Pysubs2Warning):
    """A cue references a region id that no REGION block defines"""
