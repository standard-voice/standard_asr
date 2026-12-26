---
title: Implement a streaming session
description: Read chunks from an application or a complete recording, run a decoder, and emit partial and final text.
---

# Implement a streaming session {#streaming}

Return a new `TranscriptionSession` for each call to `_start_transcription`. The session owns the recognizer state for that recording. An async generator reads audio and yields events. The base class runs it, manages the queues, applies timeouts, and provides the synchronous interface.

## Choose the input paths {#input-paths}

Declare a `streaming` domain and at least one of two traits at the root of `Capabilities`.

- `streaming_input` lets an application feed chunks. Declare `wire_encodings` on the preset. If you leave it unset, the core skips the encoding check. The compliance warning is `streaming_input_without_wire_encodings`.
- `streaming_output` promises that you can return text incrementally. In `EngineBase` this also admits `start_transcription(audio=...)` with a complete recording. If your recognizer accepts only chunks, split that recording yourself.

Declare `streaming.emits_partials` separately if the recognizer can revise unfinished text. An engine that sends one final at a time can stream output without partials.

## Add a live preset {#live-example}

Continue from the [PocketSphinx batch example](./batch.md#example). This preset keeps the batch method and handles both streaming inputs. It treats a short recording as one utterance. To adapt a different recognizer, keep the session structure and replace the decoder calls.

If you [installed the completed example](../two-engines.md), you already have `my-engine/live`. Go straight to [trying both paths](#try-session). You can skip the install command there.

Add this line under `[project.entry-points."standard_asr.models"]` in `pyproject.toml`.

```toml
"my-engine/live" = "my_engine:LiveEnglish"
```

Append the following block to `my_engine.py`.

```python
import asyncio
from collections.abc import AsyncIterator

from standard_asr import AudioProcessingError
from standard_asr.audio.wire import pcm16_encode
from standard_asr.engine import (
    AudioFormat,
    StreamingCapabilities,
    TraitFlagCapability,
    TranscriptionEvent,
    TranscriptionSession,
)


class LiveProps(EnglishProps):
    model_name: str = "live"
    wire_encodings: list[str] | None = ["pcm_s16le"]


class LiveSession(TranscriptionSession):
    def __init__(self, recording: PreparedAudio | None) -> None:
        super().__init__()
        self.recording = recording

    async def _open(self) -> None:
        if self.recording is None:
            return
        samples = self.recording.array
        if samples is None or samples.ndim != 1:
            raise AudioProcessingError("Use a mono recording.")
        self.feed(pcm16_encode(samples[i : i + 1600]) for i in range(0, len(samples), 1600))

    async def _produce(self) -> AsyncIterator[TranscriptionEvent]:
        from pocketsphinx import Decoder

        decoder = None
        previous = ""
        sent_partial = False
        async for chunk in self.audio_chunks():
            if not chunk:
                continue
            if len(chunk) % 2:
                yield TranscriptionEvent.make_error("incomplete_pcm_sample")
                return
            if decoder is None:
                decoder = await asyncio.to_thread(Decoder)
                decoder.start_utt()
            await asyncio.to_thread(decoder.process_raw, chunk)
            hypothesis = decoder.hyp()
            text = hypothesis.hypstr if hypothesis is not None else ""
            if text != previous:
                yield TranscriptionEvent.partial("utterance", text)
                previous = text
                sent_partial = True

        if decoder is None:
            return
        await asyncio.to_thread(decoder.end_utt)
        hypothesis = decoder.hyp()
        text = hypothesis.hypstr if hypothesis is not None else ""
        if sent_partial or text:
            yield TranscriptionEvent.final("utterance", text)


class LiveEnglish(English):
    properties: ClassVar[BaseProperties] = LiveProps()
    declared_capabilities: ClassVar[Capabilities] = Capabilities(
        batch=BatchCapabilities(),
        streaming_input=TraitFlagCapability(supported=True),
        streaming_output=TraitFlagCapability(supported=True),
        streaming=StreamingCapabilities(emits_partials=TraitFlagCapability(supported=True)),
    )

    def _start_transcription(
        self,
        *,
        gated_params: RuntimeParams,
        audio_format: AudioFormat | None,
        prepared_audio: PreparedAudio | None,
    ) -> TranscriptionSession:
        return LiveSession(prepared_audio)
```

This preset has one language and one wire format. It expects every chunk to contain complete 16-bit samples. The error code `incomplete_pcm_sample` belongs to this example. A recognizer that accepts several rates or languages should pass the selected format and options to its session.

A session can end without receiving audio. Wait for the first nonempty chunk before starting the decoder.

The decoder can revise the entire utterance. Each `partial` carries the whole current text and leaves `stable_text` empty. When `_produce` finishes normally, the base supplies `done`. For a recognizer that splits or merges segments, see [how to replace text](./events.md#supersede).

## Try both paths {#try-session}

Reinstall and check the new preset in the same environment.

```bash
python -m pip install --only-binary=pocketsphinx .
standard-asr compliance run my-engine/live
```

Use the same mono 16 kHz WAV file as before. Save this as `listen.py`.

```python
import asyncio
import wave

from standard_asr import discover_models
from standard_asr.engine import TranscriptionSession


async def read(session: TranscriptionSession) -> None:
    async for event in session:
        if event.type == "error":
            raise RuntimeError(f"Decoder reported {event.code}")
        if event.is_content:
            print(event.type, event.text)
    result = session.result()
    print("Result", result.text)
    for diagnostic in session.diagnostics() + result.diagnostics:
        print(diagnostic.code, diagnostic.message)


async def main() -> None:
    engine = discover_models(strict=True).create("my-engine/live")
    async with engine.start_transcription(audio="speech.wav") as session:
        await read(session)

    fmt = engine.recommended_wire_format()
    if fmt is None:
        raise RuntimeError("Expected a recommended input format.")
    with wave.open("speech.wav", "rb") as source:
        if source.getparams()[:3] != (1, 2, fmt.sample_rate):
            raise ValueError("Use mono, 16-bit PCM at the recommended sample rate.")
        async with engine.start_transcription(audio_format=fmt) as session:
            session.feed(iter(lambda: source.readframes(1600), b""))
            await read(session)


asyncio.run(main())
```

Run `python -I listen.py`. The first call lets the core decode the WAV. In the second, the application sends raw samples. Expect two results. This decoder supplies no segment times, so the result can flag `segment_timestamps_unavailable`. The partials you see can differ because a slow consumer may receive only the latest pending revision.

In one run with the [card names](../two-engines.md#sample), a partial said `eight of spades`. A later partial changed it to `eight of states`. The final restored `spades` but misheard “four of clubs.” Send the full segment each time it changes, even when the decoder revises the beginning. A final can still be wrong.

This script stops on any error. An application can [continue after recoverable errors](../app-developers/session-control.md#reconnect).

## Open a session safely {#start}

`_start_transcription` is synchronous. Return a session without starting a background task. `EngineBase` checks that the request selects a supported input path, checks the format when supplied, and resolves the [request options](./configuration.md#request-params). It binds the instance's capabilities, diagnostics, and any caller deadlines to the session.

For a complete recording, `prepared_audio` has one of the [accepted payloads](./batch.md#audio-you-receive) and `audio_format` is `None`. For incremental input, `prepared_audio` is `None`. The format can also be absent if the caller manages it. Document the format that path assumes.

The core checks an explicit wire format for mono audio and an accepted rate. A `required_input_sample_rate` takes precedence over other accepted rates. The core does no mixing, decoding, or resampling of incremental frames. See [ST §3.1](../specification/streaming.md#st-3-1).

Use `gated_params` for the session's lifetime. Avoid changing lists inside it. A frozen model prevents assigning a new value to a field but cannot prevent every mutation inside a list.

Open connections in `_open`. Clean up any partially opened resources there if it fails. After a successful entry, the base cancels and awaits the producer and feed tasks before calling `_close` on exit. Canceling an `asyncio.to_thread` wait can leave a native call running. Give each session its own state and follow the shutdown rules for your recognizer.

Keep blocking work off the event loop. A decoder that must run on one particular thread needs its own worker. For event ordering, reconnects, and errors, continue to [emit streaming events](./events.md).
