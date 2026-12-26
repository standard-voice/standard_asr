---
title: Transcription results
description: Look up result fields, compare channels and word lists, and check for inconsistent text.
api_module: standard_asr.contract.results
---

# Transcription results {#standard_asrcontractresults}

Read [`TranscriptionResult.text`](#TranscriptionResult.text) for the transcript from a batch request or a streaming session. Check [`diagnostics`](#TranscriptionResult.diagnostics) before relying on details such as word times.

You can import [`TranscriptionResult`](#TranscriptionResult), [`Segment`](#Segment), [`Word`](#Word), [`ChannelResult`](#ChannelResult), and [`Diagnostic`](#Diagnostic) from `standard_asr`. See [read a result](../app-developers/results.md) to work with timing and speakers or [subtitle renderers](./subtitles.md) to export a file.

## Check a result before using its details

Suppose an engine supplied two words inside a segment but forgot the combined word list. Construction succeeds because the transcript is still usable. The first check below reports what is missing. [`finalize_result`](./interface.md#finalize_result) also returns a result with the available words.

```python
from standard_asr import Segment, TranscriptionResult, Word, finalize_result
from standard_asr.contract.results import missing_words_diagnostics

turn = Segment(
    start=0,
    end=1,
    text="All set.",
    words=[
        Word(start=0, end=0.3, text="All"),
        Word(start=0.4, end=1, text=" set."),
    ],
)
original = TranscriptionResult(text=turn.text, segments=[turn])
assert missing_words_diagnostics(original)[0].code == "flat_words_missing"

checked = finalize_result(original)
assert original.words is None
assert checked.words == turn.words
assert checked.diagnostics[0].code == "flat_words_missing"
assert missing_words_diagnostics(checked) == []
```

`EngineBase.transcribe()` already calls `finalize_result`. When you implement the protocol directly, supply every word in the combined list yourself. The helper cannot recover a word that never appeared in a segment. It also leaves existing lists alone, even an empty one. See [TR.4](../specification/transcription-result.md#tr-4) for the rule on missing lists within a channel.

## Keep a result safe to serialize

Use ordinary strings as object keys. Use JSON values in `extra` and diagnostic fields. [`to_json_value`](#to_json_value) can convert a Pydantic model. For other inputs the destination field performs the check. For example, a set, a NumPy array, infinity or a NaN value fails that check.

The models prevent field reassignment, but lists and dictionaries inside them can still change. Treat the nested data as read-only. A change after validation can invalidate a result before you send it. See the [JSON rules](../specification/transcription-result.md#result-json).
