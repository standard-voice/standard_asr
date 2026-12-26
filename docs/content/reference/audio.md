---
title: Audio inputs and decoding
description: Choose the right input type and decide whether to preserve the recording's sample rate.
api_module:
  - standard_asr.audio.input
  - standard_asr.audio.loader
---

# Audio inputs and decoding

Pass a file path to `engine.transcribe()` if the engine can handle the recording. Use a loader when your application needs the samples. The [audio guide](../app-developers/audio.md) shows how to check an engine's input choices.

| What you have | What to call | Result |
| --- | --- | --- |
| A path or encoded file bytes | [`decode_audio`](#decode_audio) | Samples and original rate |
| Base64 text or a data URI | [`decode_audio_from_data_uri`](#decode_audio_from_data_uri) | Samples and original rate |
| A file, bytes, binary stream or Base64 data URI | [`load_audio`](#load_audio) | Samples at the requested rate |
| Samples and a known rate | [`normalize_audio`](#normalize_audio) | Samples at the requested rate and channel count |

## When a string is a path

For `transcribe()`, even a string beginning with `data:` names a file. Use `AudioBase64` to tell the engine what the text contains. The standalone `load_audio()` helper recognizes Base64 data URIs on its own.

```python
from standard_asr import AudioBase64, AudioPath
from standard_asr.audio.input import coerce_audio_input

uri = "data:audio/wav;base64,UklGRg=="
assert isinstance(coerce_audio_input(uri), AudioPath)
assert isinstance(coerce_audio_input(AudioBase64(uri)), AudioBase64)
```

This example checks how Python chooses a wrapper. Its four decoded bytes spell `RIFF`. A decoder needs a complete recording.

## When you have integer samples

Casting a PCM code to `float32` preserves the number. Normalizing it converts the number to an amplitude.

```python
import numpy as np

from standard_asr.audio.loader import ensure_datatype, normalize_audio

pcm = np.array([-32768, 0, 16384], dtype=np.int16)
assert ensure_datatype(pcm).tolist() == [-32768.0, 0.0, 16384.0]
assert normalize_audio(pcm, original_sr=16000).tolist() == [-1.0, 0.0, 0.5]
```

For a stream of little-endian signed 16-bit samples, see [streaming audio and PCM](./wire.md).
