---
title: Emit streaming events
description: Choose segment IDs, report stable text, revise a transcript, and tell the application about gaps and failures.
---

# Emit streaming events {#events}

Send the full current text of a segment every time you update it. A slow reader can miss a `partial`. If later events contain only the new words, that reader loses part of the transcript.

Use an upstream segment ID when there is one. Otherwise assign IDs deterministically, for example `seg-0` and `seg-1` in order of first appearance. Keep [spaces and punctuation](./batch.md#segment-text-and-whitespace) in the text.

## Tell the caller what can change {#stable}

A `partial` can change with the next audio chunk. Leave `stable_text` empty unless the recognizer guarantees a prefix. A confidence score alone gives no such guarantee. If it never offers one, leave `streaming.partial_stability` unsupported.

Suppose you send `partial("A", "Meet at four", stable_text="Meet at ")`. The next partial can say `"Meet at five"`. It must preserve at least `"Meet at "` as stable, including the space. Omitting `stable_text` on that partial resets the field to `""` and triggers `stable_text_clamped`.

Choose a boundary between complete characters. If you promise `"e"` now, you cannot later attach a combining accent. Waiting for a word boundary often helps. For writing systems where that is insufficient, use [Unicode text segmentation](https://www.unicode.org/reports/tr29/) and allow for marks that have yet to arrive. `validate_stable_text` catches only some unsafe boundaries. See [ST §4.2](../specification/streaming-events.md#grapheme-gaps) for cases such as Thai vowels and Korean jamo.

Wait to set a segment's `speaker` until you can keep the label. Once there is stable text and the session has accepted a label, a later partial or ordinary final cannot change or remove it. Assigning a first label at the final is fine. See the [speaker rules](../specification/streaming-events.md#speaker-lock).

## Finalize or replace a segment {#supersede}

Send a `final` when more audio cannot change the segment. To revise punctuation, capitalization, or number formatting once, send another `final` with the same ID and `finality="closed"`. Use `Event.closed()` for that update. It can also correct the speaker. A closed segment can never change again. You can close a segment directly.

If the recognizer revises segment boundaries, send `supersede` before any text for the new IDs. In this example one segment splits into two, and the second replacement arrives first.

```python
from standard_asr import TranscriptionEvent as Event
from standard_asr.compliance import check_event_sequence
from standard_asr.engine import Capabilities, StreamingCapabilities, TraitFlagCapability
from standard_asr.runtime.streaming import StreamReducer

caps = Capabilities(
    streaming_output=TraitFlagCapability(supported=True),
    streaming=StreamingCapabilities(
        emits_partials=TraitFlagCapability(supported=True),
        partial_stability=TraitFlagCapability(supported=True),
        re_segments=TraitFlagCapability(supported=True),
    ),
)
events = [
    Event.partial("A", "Meet at four", stable_text="Meet at "),
    Event.final("A", "Meet at five"),
    Event.final("B", " in room ten."),
    Event.final("C", " Bring a map."),
    Event.supersede(["B"], ["D", "E"]),
    Event.final("E", " ten."),
    Event.final("D", " in room"),
    Event.closed("E", " 10."),
    Event.done(),
]
report = check_event_sequence(events, capabilities=caps)
assert report.passed, report.issues
reducer = StreamReducer()
for event in events:
    reducer.add(event)
assert reducer.result().text == "Meet at five in room 10. Bring a map."
```

The replacement withdraws all of B, including its stable text. List D before E because “in room” belongs before “ten.” You can send the text of E first. The client already knows where to put it. [Replay the caption updates](../app-developers/caption-updates.md#the-core-reduce) to see what the reader sees between events.

List a contiguous range of live IDs in reading order, then fresh IDs in their intended order. Use an empty replacement list for deletion. Never reuse an ID or combine different speakers' words into one segment. The [checks for replacements](../specification/streaming-segments.md#supersede-diagnostics) cannot verify the speaker of each word.

## Match events to declarations {#declarations}

Declare `streaming.emits_partials` before sending a `partial`. If any partial carries nonempty `stable_text`, also declare `streaming.partial_stability`. To send a `supersede`, declare `streaming.re_segments`.

Declare timestamps, word timing, and speaker labeling before including the corresponding fields. For example, setting `audio_processed_until` requires a timestamp mode other than `none`.

Use `finality_level.mode="closed"` only if you close every final segment that survives until `done`. The default `"final"` lets you close some or all without promising it.

`EngineBase` binds the instance's capabilities to each session. If you implement the protocol directly, use `bind_session_capabilities(session, engine)`. The reference server does this for the sessions it opens. A session with no binding skips these checks. [ST §9](../specification/streaming.md#streaming-violations) lists every mismatch and its diagnostic code.

## Investigate missing or changed updates {#diagnostics}

Compare what you yielded with `session.diagnostics()`. In a normal session, a capability mismatch produces a warning and the event still arrives. An illegal transition can suppress the entire update. For example, `lifecycle_partial_after_final` means the recognizer tried to reopen a final segment.

- `lifecycle_final_after_final` means a second ordinary final. `lifecycle_after_terminal` means another text update for a closed or withdrawn ID.
- `stable_text_rewritten` and `locked_speaker_rewritten` discard an update that breaks a promise. If the discarded event was a final, the segment may be absent from the result. Finish every segment with stable text before `done` or withdraw it. Otherwise expect `stable_text_abandoned`.
- `audio_cursor_decreased` means the session kept the previous audio position. Measure time from the first sample. A slow consumer may still see [reordered cursor updates](../specification/streaming-sessions.md#partial-fields) after pending partials combine.

Use `super().__init__(strict_lifecycle=True)` in a test session to turn violations into a terminal `engine_error`. This switch is independent of request validation. Test the final text, surviving IDs, and diagnostics. A fixed number of partials makes a test depend on scheduling.

## Report a gap or failure {#reconnect}

Your engine handles reconnects to the upstream service. Determine which audio the service already processed before using `replay_buffer()`. A replayable source can include chunks the service has yet to receive. A live source keeps only recent chunks. Preserve IDs, times, language, and speaker identity across the interruption.

Call `self.note_reconnect(start, end, content_lost=lost)` with the gap times in seconds. It emits a reconnect `progress` event. If replay left a gap, pass `True` to add a recoverable `content_lost` error immediately afterward. An old chunk leaving the buffer alone does not establish loss. See [ST §6.3](../specification/streaming-sessions.md#st-6-3).

Use [`self.emit_diagnostic()`](../reference/streaming.md#TranscriptionSession.emit_diagnostic) for a nonfatal change to the request or result. A client can receive every field verbatim. Keep credentials, signed URLs, and raw exceptions out of diagnostics.

Give each kind of problem a stable code. For example, use `vad_fallback` each time the voice detector falls back to its default settings. Putting a chunk number in the code would make the [overflow summary](../specification/streaming-sessions.md#session-diagnostics) grow with every chunk. Leave `diagnostics_truncated` to the session. It can overwrite a warning that uses this code.

If the session fails, yield `TranscriptionEvent.make_error(code)` and stop. Pass `recoverable=True` only when the current session can continue. If you adapt upstream messages with `model_validate`, supply a boolean on every error. An omitted flag on a `UserDict` can [reach a network client as `null`](../specification/websocket.md#event-errors).

Keep artifact exceptions intact. During `_open` they propagate to the caller. During `_produce` the base translates them to [terminal events](../specification/streaming-sessions.md#stream-artifact-errors).
