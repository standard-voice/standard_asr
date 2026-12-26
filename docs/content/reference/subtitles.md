---
title: Subtitle renderers
description: Compare SRT and WebVTT output and choose what to do with text that has no usable time span.
api_module: standard_asr.renderers
---

# Subtitle renderers

Pass a [transcription result](./results.md#TranscriptionResult) to [`to_srt`](#to_srt) or [`to_vtt`](#to_vtt). Each returns a string. The [export guide](../app-developers/results.md#subtitles) shows how to write it to a file.

## When a measured interval disappears

Both functions round each endpoint to a whole millisecond. In this example, the second segment starts and ends at the same millisecond in the output. A player could skip it. By default the renderer raises [`SubtitleRenderingError`](./exceptions.md#SubtitleRenderingError) before returning any subtitles.

```python
from standard_asr import Segment, SubtitleRenderingError, TranscriptionResult, to_srt, to_vtt

first = Segment(start=0, end=1, text="Gas & air.", speaker="A")
second = Segment(start=1.0001, end=1.0004, text=" Now!")
result = TranscriptionResult(
    text=first.text + second.text,
    segments=[first, second],
    duration=2,
)

assert second.timestamp_status == "measured"
try:
    to_srt(result)
except SubtitleRenderingError as exc:
    assert (exc.unrenderable, exc.total) == (1, 2)
else:
    raise AssertionError("A visible segment would have disappeared.")
```

Choose `"omit"` if you can drop the affected text and keep the other times. Choose `"collapse"` if you need the complete transcript in one cue and can give up individual times and speakers.

```python
vtt = to_vtt(result, on_unrenderable="omit", include_speakers=True)
assert vtt == "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n<v A>Gas &amp; air.\n"

srt = to_srt(result, on_unrenderable="collapse", include_speakers=True)
assert srt == "1\n00:00:00,000 --> 00:00:02,000\nGas & air. Now!\n"
```

When all visible segments can be displayed, every policy preserves the individual cues. If the engine supplied no segmentation (`segments=None`), a transcript with visible text produces one cue even under `"omit"`. With `segments=[]`, neither renderer emits a cue.

The whole-transcript cue uses `result.text`. On collapse, if that text is blank the renderer joins the original segment texts instead. Check [text differences](./results.md#text_segments_diagnostics) before publishing subtitles. For the exact rules on line breaks, timing and escaping see [TR.6](../specification/transcription-result.md#tr-6).
