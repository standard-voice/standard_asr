---
title: Application imports
description: Find the Python names for loading an engine, sending audio, reading a result, or displaying a live transcript.
api_module: standard_asr
---

# Application imports {#standard_asr}

Import the common application types from `standard_asr`. The [first transcription](../quickstart.md) walks through installation and model files. If you already have a plugin, this function takes a model key and a path to a recording.

```python
from standard_asr import TranscriptionResult, discover_models


def transcribe_file(key: str, path: str) -> TranscriptionResult:
    engine = discover_models().create(key)
    if not engine.supports("batch"):
        raise ValueError(f"{key} does not support batch transcription.")
    return engine.transcribe(path)
```

Keep the engine and call [`transcribe`](./interface.md#StandardASR.transcribe) again if you have several recordings. Pass [`RuntimeParams`](./params.md#RuntimeParams) for options that change per recording. Check [`result.diagnostics`](./results.md#TranscriptionResult.diagnostics) for any conversions or options the engine could not apply.

For live audio, check [streaming support](./capabilities.md) before opening a [session](./streaming.md#TranscriptionSession). The [caption helper](./events.md#reduce_event) has its own import path, `from standard_asr.runtime.streaming import reduce_event`.

## Find an import

In search results, choose **Python API** to look up a signature. For example, [Engine interface](./interface.md#StandardASR.transcribe) gives the arguments for `StandardASR.transcribe`. [Engine base class](./engine-base.md#EngineBase._transcribe) has the plugin's `_transcribe` hook.

The lists below contain every name you can import through `standard_asr` using its public exports. Follow a name for its signature, fields, and exceptions. For classes you implement in a plugin, see [engine imports](./engine.md).
