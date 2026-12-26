---
title: Results and subtitles
description: Read a transcript, follow words back to speakers, and export SRT or WebVTT without losing text by accident.
---

# Read a result and export subtitles {#results}

Read `result.text` for the full transcript. Both `engine.transcribe()` and a streaming session's `result()` return a `TranscriptionResult`. Your application can use the same code to save either one.

## Pick the part you need {#fields}

This example gives you a result to work with without loading a model. In your application, use the result from a [recording](../quickstart.md#transcribe) or a [live session](./streaming.md).

```python
from standard_asr import Segment, TranscriptionResult, Word

first = Word(start=0.0, end=0.4, text="Ready")
second = Word(start=0.7, end=1.0, text="Yes", speaker="B")
result = TranscriptionResult(
    text="Ready? Yes.",
    duration=1.2,
    segments=[
        Segment(start=0.0, end=0.5, text="Ready?", speaker="A", words=[first]),
        Segment(start=0.7, end=1.0, text=" Yes.", speaker="B", words=[second]),
    ],
    words=[first, second],
)

print(result.text)
```

Use `result.segments` to show utterances on a timeline. Times are seconds from the beginning of the audio. Zero is a valid start. Check `segment.timestamp_status` for `"measured"`, `"start_only"`, or `"unavailable"` before you use a span.

Segment text includes the spaces between segments. Joining `"Ready?"` and `" Yes."` gives `"Ready? Yes."`. Adding a space would give you two. Keep each segment intact and use `"".join(...)` if you need to join a selection.

To highlight words as the audio plays, use `result.words`. Each entry has a start and an end. The words in this example lack the punctuation in the transcript. They can also cover only part of it. Don't reconstruct the transcript by joining them.

## Tell an empty list from missing data {#missing}

`None` means the list was not requested or does not apply. An empty list means there are no entries. For example, a recording of silence can produce `words=[]` when you [request word timestamps](./request-options.md#timestamps).

There is one important limit to what a streaming result can tell you. If no retained segment has a word list, `session.result().words` is `None`, even after a silent session that requested word times. The session still returns `segments=[]` when there are no final segments left.

Check [capabilities](./discover-and-use.md#5-check-capabilities-before-relying-on-a-feature) to find out what the engine supports. Leave missing times and word boundaries unknown. A segment's duration cannot tell you when each word began.

## Read speaker labels and channels {#speakers}

A speaker label identifies a person within this result. A channel identifies a source of audio, such as one side of a call. Two people can share one microphone. Identical labels in separate recordings do not establish that the same person spoke.

To attribute a word, use its own label first. If the label is missing, use the label of its segment. If both are missing, leave the word unattributed.

```python
for segment in result.segments or []:
    for word in segment.words or []:
        label = word.speaker if word.speaker is not None else segment.speaker
        print(label, word.text)
```

This prints `A Ready` and `B Yes`. The first `Word` still has `speaker=None`. The loop visits only words the engine associated with segments. If you have only the top-level word list, read each word's own label. Guessing its segment by time can assign the wrong speaker when people talk over one another.

If the engine separated the channels, use `result.channels` to read each one. Use `channel.channel` for its index, which can differ from its position in the list. The top level already contains all channels. Its word list follows segment order, even when a later segment starts before the previous one ends. See the [channel example](../specification/transcription-result.md#channel-views).

## Export SRT or WebVTT {#subtitles}

Each subtitle entry, or cue, needs text and a time span. Pass the result to `to_srt` for a subtitle file or `to_vtt` for a web video. Both return strings. Render before opening the destination so an error leaves an existing file intact.

```python
from pathlib import Path

from standard_asr import SubtitleRenderingError, to_srt, to_vtt

try:
    srt = to_srt(result)
    vtt = to_vtt(result, include_speakers=True)
except SubtitleRenderingError as error:
    print(f"Cannot time {error.unrenderable} of {error.total} segments with text.")
    raise

Path("speech.srt").write_text(srt, encoding="utf-8")
Path("speech.vtt").write_text(vtt, encoding="utf-8")
```

By default the renderers use the top-level segments and leave out speaker labels. `include_speakers=True` adds the segment's label when available. The example puts labels in the WebVTT file only.

Both renderers skip empty or blank segments. For a segment with text, missing times or two endpoints that round to the same millisecond cause `SubtitleRenderingError`. Even a measured span from 1.0001 to 1.0004 seconds would disappear in a player.

If you can accept a loss, choose it explicitly. With `on_unrenderable="omit"` the file loses the text of the affected segments. With `"collapse"` a single bad segment makes the renderer replace the entire timeline with one cue for the full transcript, without speaker labels.

When `segments=None`, visible text produces one cue from zero to `duration`. If the duration is missing or rounds to zero milliseconds, that cue lasts three seconds. With `segments=[]` there are no cues. See the [Python examples](../reference/subtitles.md) for the output of each policy and [subtitle rules](../specification/transcription-result.md#tr-6) for whitespace, markup, and timing.

## Investigate differences between text and subtitles {#diagnostics}

For batch results, `EngineBase` checks the text and word lists before returning. Some plugins implement the protocol directly. Call `finalize_result` to run the same checks on results from either kind of engine. Use the returned object. Repeating the call preserves a result that already passed through it.

```python
from standard_asr import finalize_result

checked = finalize_result(result)
for diagnostic in checked.diagnostics:
    if diagnostic.level == "warning":
        print(diagnostic.code)
```

Two [diagnostics](./errors.md) can appear for the whole result and separately for each channel.

- `text_segments_mismatch` means the transcript differs from the joined segments. The check keeps both. Review the difference before publishing subtitles.
- `flat_words_missing` means the engine supplied words inside segments but omitted the combined list. The check copies the available words when it can. Check the diagnostic message to see whether it filled the list.

For all fields, including language detection, confidence, and engine-specific data, see the [result types](../reference/results.md).
