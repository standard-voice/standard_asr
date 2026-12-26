---
title: Caption updates
description: Replay an edit in the middle of a sentence, keep replacement segments in order, and decide when you can act on the words.
---

# Handle corrections to a caption {#caption-updates}

A `partial` or `final` event contains the current text of one segment, including any spaces at its edges. Replace the previous text for that ID. Even after a `final`, the engine can split the segment into two and send the second half first.

## Replay a correction {#the-core-reduce}

Run this example with the core package alone. It uses the same `reduce_event` function as the [live caption program](./streaming.md).

```python
from standard_asr import TranscriptionEvent as Event
from standard_asr.runtime.streaming import reduce_event

events = [
    Event.partial("a", "Meet at four", stable_text="Meet at "),
    Event.final("a", "Meet at five"),
    Event.final("b", " on Friday."),
    Event.supersede(["a"], ["c", "d"]),
    Event.final("d", " five"),
    Event.final("c", "Meet at"),
    Event.closed("d", " 5"),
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

The output shows the order and the exact caption, including its leading spaces.

```text
['a'] 'Meet at four'
['a'] 'Meet at five'
['a', 'b'] 'Meet at five on Friday.'
['c', 'd', 'b'] ' on Friday.'
['c', 'd', 'b'] ' five on Friday.'
['c', 'd', 'b'] 'Meet at five on Friday.'
['c', 'd', 'b'] 'Meet at 5 on Friday.'
```

The `supersede` withdraws `a` and puts `c` and `d` before `b`. Both positions start empty. A dictionary alone would put `b` first. Sorting by time would also fail here because none of these events has timestamps.

To port this to another language, keep the order and the text separately. On `supersede`, replace the continuous range of `old_ids` with `new_ids` in the given order. Delete all the old text and any work based on it. An empty `new_ids` simply removes the range. Use fresh state for each session.

The same rule applies in the middle of a sentence. Say the order is A, B, C and the engine replaces B with D and E. Reserve A, D, E, C immediately. Even if E arrives first, it belongs before C. Appending D and E would move part of the sentence past its ending.

Keep handling replacements even if today's engine declares `streaming.re_segments` unsupported. The engine you switch to may use them. See the [replacement rules](../specification/streaming-segments.md#replace-in-place).

## What can still change after a final {#finality}

A `final` settles the segment against new audio. It can still be withdrawn. It can also get a last update with `type="final"` and `finality="closed"`. The example uses `Event.closed` to make that update. It changes `" five"` to `" 5"`. Apply the update in place, including any change to `speaker`.

A closed segment cannot change or be withdrawn. Other segments in the same session may still change. A segment can also arrive already closed.

Check `streaming.finality_level.mode` on the streaming declaration before waiting for every segment to close. In `"closed"` mode the engine promises to close each surviving final segment before `done`. In `"final"` mode it may never send that last update. In either mode, `done` can leave unfinished partials out of the result.

## Use stable text for work you can redo {#stable-text}

In the first event, `"Meet at "` is stable. The user might see `"four"` change to `"five"`. You could start a translation of the stable text while waiting for the number. If you only display the latest caption, use the whole `text` as above.

```python
def split_caption(event):
    if event.type not in ("partial", "final"):
        raise ValueError("Choose an event with text.")
    stable = event.stable_text
    return stable, event.text[len(stable) :]


print(split_caption(events[0]))  # ('Meet at ', 'four')
```

A `partial` can have empty stable text. It can have nonempty stable text only if the engine supports `streaming.partial_stability`. Each later partial and ordinary final preserves that text at the beginning. The stable text of a final is the whole segment. A replacement withdraws this promise along with the segment. A closed final can revise the spelling, punctuation, or number format one last time.

For work you can cancel, track the stable text you have already used per segment. This function calls `start` with only the new part. A revision can even replace the previous text with an empty string.

```python
def update_work(processed, event, start, cancel):
    if event.type == "supersede":
        for key in event.old_ids:
            if key in processed:
                cancel(key)
                del processed[key]
        return
    if event.type not in ("partial", "final"):
        return

    key = event.segment_id
    previous = processed.get(key, "")
    stable = event.stable_text
    if not stable.startswith(previous):
        cancel(key)
        del processed[key]
        previous = ""
    if stable != previous:
        start(key, stable[len(previous) :])
        processed[key] = stable


processed = {}
for event in events:
    update_work(processed, event, print, lambda key: print("Cancel", key))
```

You should see `Cancel a` when the segment splits, and `Cancel d` before the number changes. If your work depends on the speaker too, invalidate it when the label changes. At the end, discard work for unfinished segments and reconcile the rest with `session.result()`. The [session checks](./session-control.md#diagnostics-mid-stream) can tell you about a broken promise.

### Keep characters together {#where-stable-text-ends}

Slice by the exact prefix the engine sent. Python's `len(stable)` counts code points. In Swift use `unicodeScalars` for this split. Counting displayed characters can accidentally remove an extra code point.

One displayed character can consist of several code points. The engine must keep them together, but the runtime catches only [some broken boundaries](../specification/streaming-events.md#grapheme-gaps). For instance, it can accept the first code point of Thai `ทำ` on its own. Two separately styled spans or two separate speech synthesis calls could split the character.

If that matters for your application, find the character boundaries in the whole string first. Use `Intl.Segmenter` in JavaScript, `Character` in Swift, ICU in Java or C++, or `\X` in Python's third-party `regex` module. If the split falls inside a character, keep the entire character tentative until it is safe to display or process.

## Decide when to act {#actions}

A later segment can settle first. If your destination can only append, wait for earlier segments too. For an exact transcript, wait for `done` and check for [missing audio](./session-control.md#reconnect). If you need one segment earlier and cannot revise it, wait for that segment to close. The recognizer can still get the words wrong.

For a speaker label, check `streaming.diarization` and ask for `RuntimeParams(diarization=DIARIZE)` when opening the session. A model with diarization always on can supply labels without a request. Never take an irreversible action such as routing a call based on a partial's speaker while its stable text is empty. Even a stable label cannot prove someone's identity. See the [speaker rules](../specification/streaming-events.md#speaker-lock).
