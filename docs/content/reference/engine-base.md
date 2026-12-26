---
title: Engine base class
description: Find the methods an engine author implements and the checks EngineBase performs for each request.
api_module: standard_asr.runtime.interface
api_members:
  - EngineBase
---

# Engine base class

Subclass [`EngineBase`](#EngineBase) from `standard_asr.engine`. For a complete class and its packaging files, start with [build your first plugin](../engine-authors/adapt-an-asr-system.md). The [application interface](./interface.md) describes what callers can expect even from plugins that implement the protocol independently.

## Which methods should I implement?

For a batch engine, implement [`_transcribe`](#EngineBase._transcribe). The core checks the requested options and prepares the recording before calling your method. The asynchronous entry point runs the same code on a worker thread. If the recognizer has thread affinity or cannot run concurrent requests, manage access inside the plugin.

For streaming, implement [`_start_transcription`](#EngineBase._start_transcription). Return an unopened [session](./streaming.md#TranscriptionSession). See [which input paths to support](../engine-authors/streaming.md#input-paths) before declaring the streaming capabilities.

If a preset manages [model files](../engine-authors/model-files.md), implement [`_artifact_requirements`](#EngineBase._artifact_requirements). Add [`_acquire_artifacts`](#EngineBase._acquire_artifacts) when you declare explicit acquisition. The optional [`prepare`](#EngineBase.prepare) method warms up the current instance.

## Test your input declaration

You can check a proposed audio format before you implement a session. This preset accepts recordings at 8 or 16 kHz but requires 16 kHz when the recognizer receives them. A complete recording can be resampled. Live frames arrive unchanged.

```python
from standard_asr import AudioFormat, UnsupportedFeatureError
from standard_asr.engine import BaseProperties, InputKind, ensure_wire_format_supported

properties = BaseProperties(
    engine_id="example",
    model_name="phone",
    protocol_version="0.2.0",
    accepted_input={InputKind.ARRAY},
    native_sample_rate=16_000,
    required_input_sample_rate=16_000,
    accepted_sample_rates=[8_000, 16_000],
    wire_encodings=["pcm_s16le"],
)
phone = AudioFormat(encoding="pcm_s16le", sample_rate=8_000)
try:
    ensure_wire_format_supported(properties, phone)
except UnsupportedFeatureError as exc:
    assert exc.param == "audio_format.sample_rate"
else:
    raise AssertionError("The required rate was ignored.")

microphone = AudioFormat(encoding="pcm_s16le", sample_rate=16_000)
ensure_wire_format_supported(properties, microphone)
```

[`ensure_wire_format_supported`](./interface.md#ensure_wire_format_supported) checks the declaration only. For the actual bytes, see [streaming audio and PCM](./wire.md).
