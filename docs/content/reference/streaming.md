---
title: Streaming sessions
description: Send audio, manage deadlines, and find diagnostic codes for streaming sessions.
api_module: standard_asr.runtime.streaming
---

# Streaming sessions {#standard_asrruntimestreaming}

Call `engine.start_transcription()` to get a [`TranscriptionSession`](#TranscriptionSession). Enter it with `async with`, read events from one task and keep reading until the stream ends. For a complete example, see [display live captions](../app-developers/streaming.md). For blocking code, use [`SyncSession`](./sync.md#SyncSession) in a `with` block.

## Choose the state you need

For the current display, pass each [event](./events.md#TranscriptionEvent) to [`reduce_event`](./events.md#reduce_event). A [replacement](../app-developers/caption-updates.md#the-core-reduce) can change the order and remove text even after a final.

For the transcript, use [`session.result()`](#TranscriptionSession.result). If you have a recorded sequence of events instead of a session, feed them to a [`StreamReducer`](./events.md#StreamReducer).

## Interpret a diagnostic

Check [`session.diagnostics()`](#TranscriptionSession.diagnostics) separately from the result. For example, if the plugin sets `max_guard_diagnostics=1`, the first lifecycle diagnostic already appears as a `diagnostics_truncated` summary. Replace that summary when its counts change. The [session guide](../app-developers/session-control.md#diagnostics-mid-stream) explains which problems can affect the transcript.

The [constants](#constants-standard_asr.runtime.streaming) below follow the module's public exports. The [segment rules](../specification/streaming-segments.md#st-5) also define `supersede_noncontiguous_old_ids`. The session can report it even though `DIAG_SUPERSEDE_NONCONTIGUOUS` is absent from `__all__`.
