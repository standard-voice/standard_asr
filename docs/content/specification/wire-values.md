---
title: JSON results and events
description: Decode an HTTP transcript or a WebSocket event. Interpret null times, empty lists, word details, speaker labels, and diagnostics.
---

# Read a transcript or event in JSON {#wire-values}

An [HTTP upload](./server-api.md#transcription-response) returns one transcript. A [WebSocket](./websocket.md#ws-4-1-4) delivers changes to a transcript, one message at a time. The two use the same units, word records, and diagnostics. Only HTTP returns a `result` object.

The examples show the fields the reference server sends, including defaults. The [result rules](./transcription-result.md) and [event rules](./streaming-events.md) define what engines can report.

## The result of an upload {#result}

Read `result.text` for the complete transcript. It can be empty. Here the recognizer found the beginning of a sentence but could not time its end.

```json
{
  "model": "example/english",
  "result": {
    "text": "Meet at five.",
    "detected_language": "en",
    "language_confidence": 0.97,
    "duration": 1.8,
    "segments": [
      {
        "start": 0.12,
        "end": null,
        "text": "Meet at five.",
        "words": null,
        "speaker": "A",
        "channel": null,
        "avg_logprob": null,
        "no_speech_prob": null,
        "temperature": null,
        "compression_ratio": null,
        "extra": {}
      }
    ],
    "words": null,
    "channels": null,
    "diagnostics": [],
    "extra": {}
  }
}
```

A detected language is a BCP-47 tag. `language_confidence` is a number from 0 to 1. The language, confidence, and duration can each be `null`. A recognizer can supply a duration without knowing when the last word ends.

Times are nonnegative seconds from the first sample. A segment can have both times, just `start`, or neither. A missing time is `null`. Zero means the beginning of the audio. When both times are present, `end` can equal `start` or come later. There is no `timestamp_status` field on the wire.

For `segments`, `words`, and `channels`, `null` means the list was not requested or does not apply. An empty array means the engine did the work and found no entries. For example, a silent recording can have `"words": []`. To decide which options to offer, [query capabilities](./server-api.md#35-get-v1capabilitiesmodel).

Read segments in array order. Each segment owns its spaces and punctuation. Joining the strings with no separator should reproduce `text`. A `text_segments_mismatch` diagnostic says the server received conflicting versions and kept both. See [TR.1](./transcription-result.md#text-mismatch).

An engine can report the average log probability (`avg_logprob`), estimated probability of no speech (`no_speech_prob`), decoding `temperature`, and `compression_ratio` for each segment. Each is a number or `null`. `extra` holds engine-specific JSON. Portable clients can ignore it.

## Words and speakers {#words}

A word has two measured times. This is one entry from a recognizer that supplies word timing.

```json
{
  "start": 0.92,
  "end": 1.24,
  "text": "five",
  "probability": 0.83,
  "logprob": null,
  "speaker": null,
  "channel": null,
  "extra": {}
}
```

`probability` ranges from 0 to 1. `logprob` is a log probability. Either can be `null`. Use the transcript for display. The word list may cover only part of it.

If a segment supplies words, the same records also appear in `result.words` in segment order. Do not append them twice or sort them by time. A word can cross a measured segment boundary. See [TR.4](./transcription-result.md#result-words).

A word with a `null` speaker inherits its segment's label when it belongs to a segment. For example, the word above would refer to speaker A inside the example segment. A string on the word takes precedence. Labels identify speakers within one transcription. A missing label alone cannot tell you whether speaker identification ran. See [TR.5](./transcription-result.md#speaker-inheritance).

## Channels {#channels}

`result.channels` gives a separate view of each audio channel. The main transcript already includes them all. An entry can contain just text and a channel number, with both optional lists set to `null`.

```json
{
  "channel": 2,
  "text": "Yes.",
  "segments": null,
  "words": null
}
```

Use `channel` as the nonnegative identifier. Array position can differ from this number. Segment and word records can have `"channel": null` even when the result has separate channels. To show one channel, read its own entry.

## WebSocket events {#event}

Read `type` first. This message is a guess, even though it includes `"finality": "final"`. That field has meaning only on a `final` event.

```json
{
  "type": "partial",
  "segment_id": "A",
  "text": "Meet at four",
  "stable_text": "Meet at ",
  "finality": "final",
  "words": null,
  "speaker": null,
  "start": null,
  "end": null,
  "audio_processed_until": null,
  "old_ids": [],
  "new_ids": [],
  "code": null,
  "recoverable": null,
  "retriable_after": null,
  "reconnect": null,
  "gap_start": null,
  "gap_end": null,
  "detected_language": null,
  "extra": {}
}
```

### Text and corrections {#content}

A `partial` or `final` has a string `segment_id` and the entire current `text` for that segment. Keep the space after “at” in `stable_text`. The next event for A can be a `final` with `"text": "Meet at five"` and `"stable_text": "Meet at five"`. A `finality` of `"closed"` rules out any more changes to that segment.

On `supersede`, replace the consecutive IDs in `old_ids` with the IDs in `new_ids` at the same position. Both are arrays of strings. Empty `new_ids` means deletion. See [how to apply events](./websocket.md#ws-4-1-4) for ordering, stable prefixes, and what to keep at `done`.

### Progress and failures {#progress}

Any event can report `audio_processed_until`, the time in seconds up to which the engine has processed audio. The engine must keep this value steady or advance it. A `progress` event can also be a heartbeat with no measured time.

When the Python server falls behind, the session can [combine pending updates](./streaming-sessions.md#partial-fields). The client may see a missing or decreasing time. Report a decrease and keep the highest value for display. A later `null` does not clear `detected_language`. The [language on the terminal event](./streaming-sessions.md#terminal-language) can also reflect an older update.

A `progress` with `"reconnect": true` can mark a possible gap with `gap_start` and `gap_end`. These are times on the original recording. If the next event is `error` with `"code": "content_lost"` and `"recoverable": true`, mark the transcript incomplete and keep listening.

An engine error has a string `code` and a boolean `recoverable`. Continue only on `true`. A [missing or null flag](./websocket.md#event-errors) leaves the outcome uncertain. A non-null `retriable_after` is a delay in seconds. A server error has a different shape, with a `message` and no recovery flag. [Handle both errors](./websocket.md#ws-4-2).

## Diagnostics on either connection {#diagnostics}

Read `result.diagnostics` for uploads. On a WebSocket, [diagnostic messages](./websocket.md#ws-4-1-2) carry a `diagnostics` array, even after the terminal event. Each entry has a string `code` for your program, a string `message` for the reader, and a `level` of `"info"` or `"warning"`.

The optional `param` names a setting. `provided` and `effective` can hold any JSON value, including `null`. They can contain user input. Check [what is safe to log](./server-safety.md#operator-logs) before saving them.
