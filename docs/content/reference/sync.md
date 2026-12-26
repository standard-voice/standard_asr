---
title: Synchronous sessions
description: Use an engine from blocking code and distinguish session deadlines from a blocked background thread.
api_module: standard_asr.runtime.streaming
api_members:
  - SyncSession
---

# Synchronous sessions

Wrap a fresh [asynchronous session](./streaming.md#TranscriptionSession) in `SyncSession`. Construct it in the `with` statement because the constructor starts a thread. For a complete example that handles live input and failures, see [use a synchronous application](../app-developers/session-control.md#synchronous-bridge).

## Check when the thread stops

This example runs without a plugin. A test session waits for the end of input, then reports success. With a real model, get the session from `engine.start_transcription(...)` and supply audio using [`feed`](#SyncSession.feed) or the [manual input methods](#SyncSession.send_audio).

```python
from standard_asr import SyncSession, TranscriptionEvent, TranscriptionSession


class EmptyRecording(TranscriptionSession):
    async def _produce(self):
        async for chunk in self.audio_chunks():
            raise ValueError("Expected an empty recording.")
        yield TranscriptionEvent.done()


with SyncSession(EmptyRecording()) as stream:
    stream.end_audio()
    events = list(stream)

assert [event.type for event in events] == ["done"]
assert not stream.is_loop_alive()
assert stream.result().text == ""
```

Use one event reader. Two synchronous iterators share the session's only stream and can each see just part of it. If several subscribers need every event, send each one a copy from the same loop.

## Identify a timeout

If you receive an `error` event with code `done_timeout`, `stream_stalled` or `session_timeout`, a [session deadline](./streaming.md#StreamDeadlines) expired. An event can take longer to arrive than `submit_timeout`, for example while someone pauses before speaking.

If a call raises `TimeoutError`, check the operation that failed. The wrapper can time out while opening the session, submitting input, reading a snapshot or closing the session. During iteration it can also detect a dead thread or a loop that repeatedly fails to respond. The engine can raise its own timeout during setup or cleanup. See [how the wrapper handles closing errors](#SyncSession.__exit__).
