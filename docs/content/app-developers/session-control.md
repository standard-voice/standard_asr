---
title: Session control
description: Choose an input method, stop a sender when a stream ends, and distinguish timeouts from silence and lost audio.
---

# Control a streaming session {#session-control}

Use `session.feed(chunks)` for most live sources. The session reads the chunks and signals the end of input for you. See the [complete caption program](./streaming.md) to try it.

With a complete recording, ask the engine to stream results for the file. With a microphone you control, send chunks yourself. In both cases, keep one event reader running until a terminal event arrives.

The readers below call `on_event` for each update. Pass `print` to inspect the events, or have your callback [record any gaps](#reconnect). On `done`, each reader returns a `TranscriptionResult` and a list of session diagnostics. Keep the gaps you recorded. A successful finish can still leave words missing.

## Stream results for a complete file {#complete-file}

Check `streaming_output` and pass the recording as `audio`. Leave out `audio_format` and make no calls to `feed`, `send_audio`, or `end_audio`. The callback `on_event` sees each update, including recoverable errors.

```python
from collections.abc import Callable

from standard_asr import AudioInputLike, StandardASR, TranscriptionEvent, bind_session_capabilities


async def watch_recording(
    engine: StandardASR, audio: AudioInputLike, on_event: Callable[[TranscriptionEvent], None]
):
    if not engine.supports("streaming_output"):
        raise ValueError("Choose a model that streams results.")
    session = engine.start_transcription(audio=audio)
    bind_session_capabilities(session, engine)
    async with session:
        async for event in session:
            on_event(event)
            if event.type == "error" and not event.recoverable:
                raise RuntimeError(event.code)
            if event.type == "done":
                return session.result(), session.diagnostics()
    raise RuntimeError("The session ended without a terminal event.")
```

The `audio` argument follows [batch input rules](./audio.md). Check the plugin's support for this mode. For example, with the [faster-whisper plugin at `e54f0d5`](https://github.com/standard-voice/std-faster-whisper/blob/e54f0d58d6cff91ac12e8bd4bcf296b855f3671c/src/std_faster_whisper/engine.py#L576-L627), a path or encoded bytes can raise `TranscriptionError` here even though batch transcription accepts them. Use a [mono `AudioArray`](./audio.md#pcm) at 16 kHz or [feed PCM chunks](./streaming.md#feeding-audio).

## Open a session for chunks {#open-input}

Check `streaming_input` before picking a format. An engine can recommend a format even if it cannot take incremental audio. To receive results while recording, check `streaming_output` too.

```python
from standard_asr import StandardASR, StreamDeadlines, bind_session_capabilities


def open_input(engine: StandardASR, limits: StreamDeadlines | None = None):
    if not engine.supports("streaming_input"):
        raise ValueError("Choose a model that accepts audio in chunks.")
    fmt = engine.recommended_wire_format()
    if fmt is None:
        raise ValueError("Check the plugin's required audio format.")
    session = engine.start_transcription(audio_format=fmt, deadlines=limits)
    bind_session_capabilities(session, engine)
    return session, fmt
```

Configure your source to match the returned `fmt`. If your source has a fixed format, you can instead pass an `AudioFormat` with its actual sample rate and encoding. `UnsupportedFeatureError` means you need a conversion or another engine. The session takes mono audio. See the [format requirements](../specification/streaming.md#recommended-format).

If `engine.properties.wire_encodings` is `None`, check the plugin's instructions. The core can recommend `pcm_s16le` even when a plugin manages its own format and expects `start_transcription()` without either audio argument. The [current declaration cannot distinguish those cases](https://github.com/standard-voice/standard_asr/issues/45#issuecomment-5167503497). Use the plugin's documented format for the chunks.

Pass [request options](./request-options.md) as `params` when opening either kind of session. They apply throughout the session. `bind_session_capabilities` enables checks against the engine's declarations for plugins that implement the protocol directly. You can call it on every session. `EngineBase` already performs this step.

## Send chunks yourself {#manual}

Use manual input when you need to control when the next chunk goes into the queue. Send and read concurrently. If you send the entire recording first, a full audio queue can block the sender while the engine waits for the application to read its events.

Call the following function with a fresh session from `open_input`, an asynchronous source of matching bytes, and a callback for every event. It uses `asyncio.TaskGroup` from Python 3.11 or later.

```python
import asyncio
from collections.abc import AsyncIterable, Callable

from standard_asr import StreamClosedError, TranscriptionEvent, TranscriptionSession


async def run_manual(
    session: TranscriptionSession,
    source: AsyncIterable[bytes],
    on_event: Callable[[TranscriptionEvent], None],
):
    async def send():
        async for chunk in source:
            try:
                await session.send_audio(chunk)
            except StreamClosedError:
                return  # The reader handles the terminal event.
        await session.end_audio()

    async with session:
        async with asyncio.TaskGroup() as tasks:
            sender = tasks.create_task(send())
            async for event in session:
                on_event(event)
                if event.is_terminal:
                    sender.cancel()
                    break
            else:
                raise RuntimeError("The session ended without a terminal event.")

        if event.type == "error":
            raise RuntimeError(event.code)
        return session.result(), session.diagnostics()
```

If input ends first, the reader keeps listening for the last words. If the session ends first, the reader cancels the sender even when it is waiting for another chunk. The source must allow cancellation. A source or callback failure propagates from the group as an exception group.

If you need a complete recording, track how much your source supplied. A session can send `done` before it consumes all queued audio. Even a source failure in `feed` can go unseen if the engine stops before it reads the failure from its queue. See [input errors](../specification/streaming-sessions.md#st-6-2).

If you stop reading early, cancel and await your sender before leaving the session. The session cleans up its own tasks. A separate task you started can stay blocked on a full queue.

Never mix manual sending with `feed`. Even after a managed source runs out, calling `end_audio()` would raise `InvalidSessionUseError`. In manual mode you can repeat `end_audio()` safely, but a later `send_audio()` raises `StreamClosedError`.

## Set a time limit {#deadlines}

For a meeting that can include long quiet stretches, set a session limit and leave the silence limit off. The following limits apply to the `open_input` example as `open_input(engine, limits)`.

```python
from standard_asr import StreamDeadlines

limits = StreamDeadlines(max_session_seconds=3600, max_idle=None)
```

Explicit values override the plugin's choices. `None` disables that timer. Omitting `done_timeout` preserves the plugin's setting, or the standard default if the plugin leaves it alone.

| Limit in seconds | What keeps the session alive | Terminal error code |
| --- | --- | --- |
| `done_timeout` | Any event or the engine consuming audio, including silence | `done_timeout` |
| `max_idle` | A `partial`, `final`, or `supersede` | `stream_stalled` |
| `max_session_seconds` | Nothing extends the time from session entry | `session_timeout` |

Queuing audio alone does not reset `done_timeout`. Progress events can reset it even after input ends. Use a session limit if you need a bound on the whole conversation. The event reader checks these timers. They cannot interrupt a plugin stuck opening a connection or blocking the event loop. See [defaults and timing](../specification/streaming-sessions.md#stream-deadlines).

## Handle errors and gaps {#reconnect}

Opening the session or entering its context can raise an exception. For example, a missing model can raise `ArtifactUnavailableError`. Once the engine starts producing events, the corresponding failure arrives as an `error` with `code="artifact_unavailable"`. See [model file errors](./errors.md#setup) and the [stream error codes](../specification/streaming-sessions.md#st-6-2).

Keep reading after a recoverable error. For a reconnect, a `progress` event can indicate the affected interval with `gap_start` and `gap_end`. If `content_lost` follows, some audio could not be recovered. Mark the gap even if the session later delivers `done`. A `speaker_labels_reset` diagnostic means the engine had to assign new labels. Avoid counting everyone after the reconnect as a new person.

Recovery depends on the plugin and the source. Passing a list, tuple, or single block to `feed` lets the session retain all input for replay. Leave the list unchanged after the call. The session saves a copy for replay immediately but reads from the original list in the background. Appending a chunk can make the engine hear audio that the saved copy lacks.

With a generator, an asynchronous source, or manual input, the engine can only replay a limited number of recent chunks. See [replay rules](../specification/streaming-sessions.md#replay-buffer).

## Read the diagnostics {#diagnostics-mid-stream}

Read `session.diagnostics()` for settings changed on entry, reports from the engine, and problems with the event sequence. Read `session.result().diagnostics` for problems with the assembled result. Neither list replaces handling `error` events.

- `stable_text_rewritten` or `stable_text_clamped` means the session suppressed or adjusted an update. `stable_text_abandoned` means some stable text never made it into a final segment.
- `stream_exceeds_re_segments` or `stream_exceeds_partial_stability` means an event went beyond the engine's declaration. The session normally delivers it and reports the mismatch once per kind. `finality_level_not_reached` means the session reached `done` without closing all the segments it promised to close.
- `diagnostics_truncated` summarizes repeated issues after the diagnostic limit. If the plugin built the session with `strict_lifecycle=True`, the first lifecycle violation ends it with `engine_error`. This setting is separate from request validation.

Keep the reader responsive. Move slow processing off the event loop. A slow reader can see fewer partials for the same segment or a terminal `backpressure` error. See [what the buffer can combine](../specification/streaming-sessions.md#st-6-4).

If you display progress from `audio_processed_until`, keep the largest value you saw and report any decrease. The Python buffer can replace a pending update in place. Updates for segments A, B, A at 1, 2, 3 seconds can reach a slow reader as A at 3 seconds followed by B at 2 seconds.

## Use a synchronous application {#synchronous-bridge}

Wrap a fresh session from `open_input` in `SyncSession`. Supply a synchronous iterable of byte chunks. The same input rules apply, with blocking calls instead of `await`.

```python
from collections.abc import Callable, Iterable

from standard_asr import SyncSession, TranscriptionEvent, TranscriptionSession


def run_sync(
    session: TranscriptionSession,
    chunks: Iterable[bytes],
    on_event: Callable[[TranscriptionEvent], None],
):
    with SyncSession(session) as sync:
        sync.feed(chunks)
        for event in sync:
            on_event(event)
            if event.type == "error" and not event.recoverable:
                raise RuntimeError(event.code)
            if event.type == "done":
                return sync.result(), sync.diagnostics()
    raise RuntimeError("The session ended without a terminal event.")
```

Construct the wrapper directly in `with`. The constructor starts a thread. On exit the wrapper tries to stop it. Use one reader because two iterators can split the stream between them. After shutdown you can still read `result()` and `diagnostics()`, but further input or iteration raises `StreamClosedError`.

The wrapper's `submit_timeout` limits how long it waits for operations such as opening the session or submitting audio. A submission timeout can tear down the thread and raise `TimeoutError`. Waiting for transcript events uses the session's own timers. See [synchronous sessions](../reference/sync.md) and the [timing rules](../specification/streaming-sessions.md#st-6-5).
