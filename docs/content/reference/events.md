---
title: Streaming events
description: Look up event fields, replay corrections, and compare a caption with the final transcript.
api_module: standard_asr.runtime.streaming
api_members:
  - TranscriptionEvent
  - EventType
  - reduce_event
  - StreamReducer
  - validate_stable_text
---

# Streaming events

A [session](./streaming.md#TranscriptionSession) yields [`TranscriptionEvent`](#TranscriptionEvent) objects. Use [`reduce_event`](#reduce_event) to maintain a caption. Use [`StreamReducer`](#StreamReducer) to reconstruct a transcript from a recording of the events. A live session already does the latter for you.

## Why the caption and the transcript can differ

Suppose the engine finishes one sentence and starts another just before the audio stops. The caption includes the unfinished text. Only the first sentence has a final event, so only that sentence reaches the transcript.

```python
from standard_asr import TranscriptionEvent as Event
from standard_asr.runtime.streaming import StreamReducer, reduce_event

order: list[str] = []
texts: dict[str, str] = {}
transcript = StreamReducer()

for event in [
    Event.partial("a", "I can"),
    Event.final("a", "I can help."),
    Event.partial("b", " Let me"),
    Event.done(),
]:
    reduce_event(order, texts, event)
    transcript.add(event)

assert "".join(texts.get(key, "") for key in order) == "I can help. Let me"
assert transcript.result().text == "I can help."
```

At the end of a session, decide how to mark or clear unfinished captions. To handle a split, a withdrawal or a final correction, see [replay a replacement](../app-developers/caption-updates.md#the-core-reduce). A reducer cannot tell you whether an engine followed every rule. For that, [check an event sequence](./compliance.md#check_event_sequence) against the [event specification](../specification/streaming-events.md).
