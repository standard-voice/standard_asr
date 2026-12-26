---
title: Caption updates
description: Replay an edit in the middle of a sentence, keep replacement segments in order, and decide when you can act on the words.
---

# Handle corrections to a caption {#caption-updates}

A `partial` or `final` event contains the current text of one segment, including any spaces at its edges. Replace the previous text for that ID. Even after a `final`, the engine can split the segment into two and send the second half first.

## Replay a correction {#the-core-reduce}

Install the [core package](../installation.md#core-package). You can replay all nine events from the home page without a microphone or a plugin. This example uses the same `reduce_event` function as the [live caption program](./streaming.md).

```python
from standard_asr import TranscriptionEvent as Event
from standard_asr.runtime.streaming import reduce_event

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

order: list[str] = []
texts: dict[str, str] = {}
for event in events:
    if event.is_content:
        reduce_event(order, texts, event)
        caption = "".join(texts.get(key, "") for key in order)
        print(order, repr(caption))
```

Each line shows the reading order and the text after an edit. `done` makes no edit here.

```text
['A'] 'Meet at four'
['A'] 'Meet at five'
['A', 'B'] 'Meet at five in room ten.'
['A', 'B', 'C'] 'Meet at five in room ten. Bring a map.'
['A', 'D', 'E', 'C'] 'Meet at five Bring a map.'
['A', 'D', 'E', 'C'] 'Meet at five ten. Bring a map.'
['A', 'D', 'E', 'C'] 'Meet at five in room ten. Bring a map.'
['A', 'D', 'E', 'C'] 'Meet at five in room 10. Bring a map.'
```

When `supersede` withdraws B, reserve two empty positions for D and E between A and C. The room number arrives before the words “in room.” If you appended segments in arrival order, you would get “Meet at five Bring a map. ten. in room”. Sorting by time cannot help here because these events have no timestamps.

The temporary caption “Meet at five ten” could make someone think the meeting starts at 5:10. To show that part of the sentence is missing, display a placeholder for an ID that has no text yet. Use `texts.get(key, " …")` in the display code. Keep the placeholder out of the transcript.

To port this to another language, keep the order and the text separately. On `supersede`, replace the continuous range of `old_ids` with `new_ids` in the given order. Delete all the old text and any work based on it. An empty `new_ids` simply removes the range. Use fresh state for each session.

Even if today's engine declares `streaming.re_segments` unsupported, the next one may split segments. See the [JavaScript client](../tools/javascript.md) for another implementation and the [replacement rules](../specification/streaming-segments.md#replace-in-place) for the exact order.

## What can still change after a final {#finality}

A `final` settles the segment against new audio. It can still be withdrawn. It can also get a last update with `type="final"` and `finality="closed"`. The example uses `Event.closed` to change `" ten."` to `" 10."`. Apply the update in place, including any change to `speaker`.

A closed segment cannot change or be withdrawn. Other segments in the same session may still change. A segment can also arrive already closed.

Check `streaming.finality_level.mode` on the streaming declaration before waiting for every segment to close. In `"closed"` mode the engine promises to close each surviving final segment before `done`. In `"final"` mode it may never send that last update. In either mode, `done` can leave unfinished partials out of the result.

## Use stable text for work you can redo {#stable-text}

In the first event, `"Meet at "` is stable. The user might see `"four"` change to `"five"`. You can start translating the stable words while waiting for the number. To display the latest caption, keep using the whole `text`.

Run the next two examples after [the replay](#the-core-reduce). They reuse the `Event` import and the same nine events.

```python
def split_caption(event: Event) -> tuple[str, str]:
    if event.type not in ("partial", "final"):
        raise ValueError("Choose an event with text.")
    stable = event.stable_text
    assert stable is not None and event.text is not None
    return stable, event.text[len(stable) :]


print(split_caption(events[0]))  # ('Meet at ', 'four')
```

A `partial` can have empty stable text. It can have nonempty stable text only if the engine supports `streaming.partial_stability`. Each later partial and ordinary final preserves that text at the beginning. The stable text of a final is the whole segment. A replacement withdraws this promise along with the segment. A closed final can revise the spelling, punctuation, or number format one last time.

For work you can cancel, track the stable text you have already used per segment. This function calls `start` with only the new part. A revision can even replace the previous text with an empty string.

```python
from collections.abc import Callable


def update_work(
    processed: dict[str, str],
    event: Event,
    start: Callable[[str, str], None],
    cancel: Callable[[str], None],
) -> None:
    if event.type == "supersede":
        for key in event.old_ids:
            if key in processed:
                cancel(key)
                del processed[key]
        return
    if event.type not in ("partial", "final"):
        return

    key = event.segment_id
    stable = event.stable_text
    assert key is not None and stable is not None
    previous = processed.get(key, "")
    if not stable.startswith(previous):
        cancel(key)
        del processed[key]
        previous = ""
    if stable != previous:
        start(key, stable[len(previous) :])
        processed[key] = stable


processed: dict[str, str] = {}
for event in events:
    update_work(processed, event, print, lambda key: print("Cancel", key))
```

You should see `Cancel B` when the segment splits and `Cancel E` before the number changes. The function assumes you can work on each segment separately. If a translation depends on the whole sentence, a correction to one segment can mean translating its neighbors again too.

If your work depends on the speaker, invalidate it when the label changes. At the end, discard work for unfinished segments and reconcile the rest with `session.result()`. The [session checks](./session-control.md#diagnostics-mid-stream) can tell you about a broken promise.

### Keep characters together {#where-stable-text-ends}

Slice by the exact prefix the engine sent. Python's `len(stable)` counts code points. In Swift use `unicodeScalars` for this split. Counting displayed characters can accidentally remove an extra code point.

One displayed character can consist of several code points. The engine must keep them together, but the runtime catches only [some broken boundaries](../specification/streaming-events.md#grapheme-gaps). For instance, it can accept the first code point of Thai `ทำ` on its own. Two separately styled spans or two separate speech synthesis calls could split the character.

If that matters for your application, find the character boundaries in the whole string first. Use `Intl.Segmenter` in JavaScript, `Character` in Swift, ICU in Java or C++, or `\X` in Python's third-party `regex` module. If the split falls inside a character, keep the entire character tentative until it is safe to display or process.

## Decide when to act {#actions}

A later segment can settle first. If your destination can only append, wait for earlier segments too. For an exact transcript, wait for `done` and check for [missing audio](./session-control.md#reconnect). If you need one segment earlier and cannot revise it, wait for that segment to close. The recognizer can still get the words wrong.

For a speaker label, check `streaming.diarization` and ask for `RuntimeParams(diarization=DIARIZE)` when opening the session. A model with diarization always on can supply labels without a request. Never take an irreversible action such as routing a call based on a partial's speaker while its stable text is empty. Even a stable label cannot prove someone's identity. See the [speaker rules](../specification/streaming-events.md#speaker-lock).
