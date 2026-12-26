---
title: Live captions
description: Feed audio in chunks, replace captions as the recognizer revises them, and save the text that survives the session.
---

# Display live captions {#streaming}

A recognizer can send `"turn left"`, change it to `"turn right"`, then add punctuation. If you append every update, your reader sees three instructions. Keep one place for each segment and replace its text.

You can try this without a microphone. The program below sends a short recording in chunks and prints what the caption area should show after each change. Once that works, you can [connect a live source](#feeding-audio).

## Run a session {#opening-a-session}

Start with the [first transcription](../quickstart.md) plugin and downloaded model. Use a mono WAV file with 16-bit uncompressed PCM samples at 16 kHz. Save it as `speech.wav` next to this script, `captions.py`. If your recording has a different format, [convert it first](#convert).

You can also use the [PocketSphinx example](../two-engines.md#english) and its short recording. In `main()`, replace `discover_models().create("faster-whisper/tiny", device="cpu")` with `discover_models().create("my-engine/live")`. This plugin runs on the CPU and has no `device` setting.

```python
import asyncio
import wave
from collections.abc import AsyncIterable, Callable, Iterable

from standard_asr import AudioFormat, StandardASR, bind_session_capabilities, discover_models
from standard_asr.runtime.streaming import reduce_event


async def captions(
    engine: StandardASR,
    audio_format: AudioFormat,
    chunks: Iterable[bytes] | AsyncIterable[bytes],
    display: Callable[[str], None],
):
    order: list[str] = []
    texts: dict[str, str] = {}
    lost_audio = False

    session = engine.start_transcription(audio_format=audio_format)
    bind_session_capabilities(session, engine)
    async with session:
        session.feed(chunks)
        async for event in session:
            if event.is_content:
                reduce_event(order, texts, event)
                display("".join(texts.get(key, "") for key in order))
            elif event.type == "error":
                if not event.recoverable:
                    raise RuntimeError(f"Transcription stopped ({event.code}).")
                print("Stream warning", event.code)
                if event.code == "content_lost":
                    lost_audio = True
            elif event.type == "done":
                result = session.result()
                display(result.text)
                return result, session.diagnostics(), lost_audio
    raise RuntimeError("The session ended without a terminal event.")


async def main():
    engine = discover_models().create("faster-whisper/tiny", device="cpu")
    if not engine.supports("streaming_input"):
        raise ValueError("Choose a model that accepts live audio.")
    if not engine.supports("streaming_output"):
        raise ValueError("Choose a model that returns text while you record.")
    fmt = engine.recommended_wire_format()
    if fmt is None or fmt.encoding != "pcm_s16le" or fmt.channels != 1:
        raise ValueError("This example needs mono, 16-bit little-endian PCM.")

    with wave.open("speech.wav", "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("Convert the WAV file to 16-bit mono PCM.")
        if source.getframerate() != fmt.sample_rate:
            raise ValueError(f"Convert the recording to {fmt.sample_rate} Hz.")
        chunks = iter(lambda: source.readframes(1600), b"")
        result, notices, lost = await captions(engine, fmt, chunks, print)
        read_all = source.tell() == source.getnframes()

    for notice in notices + result.diagnostics:
        print(notice.level, notice.code)
    if not read_all:
        print("The session read fewer frames than the WAV header declares.")
    if lost:
        print("Some audio is missing. Review the recording before using this text.")
    print("Incomplete" if lost or not read_all else "Result", result.text)


if __name__ == "__main__":
    asyncio.run(main())
```

Run `python captions.py`. Each printed caption replaces the previous one. In an application, pass a function that sets your caption area's text in place of `print`. A short recording may produce only a final segment. Check `engine.supports("streaming.emits_partials")` to find out whether the engine can send interim text.

For example, in one run with PocketSphinx the [first card](../two-engines.md#sample) changed from “eight of spades” to “eight of states” and back. The last caption appeared twice because the program displays both the final segment and the complete result. The warning `segment_timestamps_unavailable` means you have the words but no times for placing them in a subtitle file.

If the program prints `Incomplete`, check the recording before saving the text. A file can end before the number of frames in its header, or the engine can finish before the program reads the whole file. Even when every frame was read, `done` tells you that the session ended normally. It cannot tell you how much of the recording the engine actually used.

### Convert a recording for the example {#convert}

If you have [FFmpeg](https://ffmpeg.org/) on your system, you can convert another recording to the format this model expects. Choose an unused output name so you keep the original.

```bash
ffmpeg -n -i recording.mp3 -ac 1 -ar 16000 -c:a pcm_s16le speech.wav
```

## Connect a microphone {#feeding-audio}

Set your audio source to the sample rate, encoding, and channel count in `fmt`. Replace `chunks` with an asynchronous iterable of byte strings from the microphone. The example reads 1,600 samples at a time, or 100 milliseconds at 16 kHz. It sends them as fast as the engine can take them. A microphone supplies them as you speak.

Call `session.feed(chunks)` once, without `await`. It reads the source in the background and ends input when the source runs out. Keep reading events after you stop recording. The engine may still have text to send.

The bytes must already match the format. `readframes` leaves out the WAV header. Sending the entire WAV file to `feed` would put that header into the audio. The standard layer does no decoding, mixing, or resampling on this path. A synchronous source that blocks while waiting for the next chunk can also stall the event loop.

For a complete recording, [open a session with `audio`](./session-control.md#complete-file) if the engine supports it. To push each chunk yourself, see [manual input](./session-control.md#manual).

## How updates reach the display {#the-event-protocol}

`event.is_content` covers three kinds of change. A `partial` replaces a segment's current guess. A `final` gives its text after recognition. A `supersede` withdraws one or more segments and reserves their position for replacements. The new text can arrive later.

`reduce_event` updates the list of IDs in reading order and the text for each ID. Join the strings without a separator. Each segment already carries the spaces it needs. The display skips IDs that have no text yet. [Step through a replacement](./caption-updates.md) to see why order matters.

A `progress` event can report how much audio the engine has processed. It leaves the text alone. An `error` can end the session or warn about a problem such as a gap after reconnecting. A `done` means normal completion. See [session control](./session-control.md#diagnostics-mid-stream) for warnings and failures.

## Save the result {#collapsing-a-session-into-a-result}

Use `session.result()` at `done`, even if the display already looks complete. It keeps the final segments that survived replacement. An unfinished `partial` disappears. A later `final` with `finality="closed"` may have corrected punctuation or a speaker label. The last display update uses exactly the text you can save.

The result has the same [fields as a batch result](./results.md). If a segment lacks a complete time span, look for `segment_timestamps_unavailable` in `result.diagnostics` before [exporting subtitles](./results.md#subtitles). A terminal error can leave some final segments available. Mark such a result incomplete.

## Where to go next {#further-reading}

- [Caption updates](./caption-updates.md) explains which text can change, how to display stable text, and when an application can safely act.
- [Session control](./session-control.md) covers input choices, deadlines, reconnects, and the synchronous interface.
- [Streaming rules](../specification/streaming.md) define the protocol, including [all event fields](../specification/streaming-events.md#event-fields).
