---
title: Engine interface
description: Call an engine through StandardASR, check the version of a supplied instance, and handle batch or live input.
api_module: standard_asr.runtime.interface
---

# Engine interface

Type an application parameter as [`StandardASR`](#StandardASR) to accept any compliant engine. Obtain the instance through [`ModelRegistry.create`](./discovery.md#ModelRegistry.create) or accept one from your caller. To implement an engine, see the [base class and plugin methods](./engine-base.md).

Use [`transcribe`](#StandardASR.transcribe) for a recording and [`transcribe_async`](#StandardASR.transcribe_async) to await the same kind of result. For intermediate results, [open a session](#StandardASR.start_transcription). Both paths can need [model files](./artifacts.md).

## When another component supplies the engine

The registry checks the engine version. If your application accepts an engine from another source, [check its declaration](#require_engine_protocol) before using it. A Python `isinstance(engine, StandardASR)` check cannot tell you which version the engine implements or whether its methods return the right values.

```python
from standard_asr import StandardASR, TranscriptionResult, finalize_result, require_engine_protocol


def transcribe_file(engine: StandardASR, path: str) -> TranscriptionResult:
    require_engine_protocol(engine)
    return finalize_result(engine.transcribe(path))
```

[`finalize_result`](#finalize_result) adds diagnostics for inconsistent text and fills certain missing word lists. This lets the caller apply the same checks to an independent implementation as to [`EngineBase`](./engine-base.md#EngineBase). See [an example with a missing word list](./results.md#check-a-result-before-using-its-details).

## Before sending microphone audio

First check that the engine can take live input. Even an engine that accepts only complete recordings can recommend a frame format. Set the microphone or encoder to match the actual [encoding, sample rate and channels](./wire.md).

```python
from standard_asr import AudioFormat


def microphone_format(engine: StandardASR) -> AudioFormat:
    require_engine_protocol(engine)
    if not engine.supports("streaming_input"):
        raise ValueError("Choose a model that accepts live audio.")
    audio_format = engine.recommended_wire_format()
    if audio_format is None:
        raise ValueError("Check the plugin's instructions for sending audio.")
    return audio_format
```

For a session from an independent implementation, call [`bind_session_capabilities`](#bind_session_capabilities) before entering the session. It enables the same event checks that `EngineBase` sets up for you. See [display live captions](../app-developers/streaming.md) for a complete program.
