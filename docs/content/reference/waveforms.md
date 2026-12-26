---
title: Resampling and WAV files
description: Change a waveform's sample rate, encode a mono upload, or save a recording with all its channels.
api_module:
  - standard_asr.audio.resampling
  - standard_asr.audio.wav
---

# Resampling and WAV files

Use [`resample_with_backend`](#resample_with_backend) to change the sample rate. The WAV writers only record the rate in the header. Giving them a different rate changes the playback speed.

## Choose the output channels

[`save_wav`](#save_wav) keeps the channels and overwrites the destination file. [`encode_array_to_wav_bytes`](#encode_array_to_wav_bytes) averages them to mono for an upload.

```python
import numpy as np

from standard_asr.audio.resampling import resample_with_backend
from standard_asr.audio.wav import encode_array_to_wav_bytes

stereo = np.zeros((480, 2), dtype=np.float32)
samples, backend = resample_with_backend(stereo, 48000, 16000)
assert samples.shape == (160, 2)

upload = encode_array_to_wav_bytes(samples, sample_rate=16000)
assert upload.downmixed
assert upload.sanitized_non_finite == 0
print(backend, len(upload.data))
```

## Check lengths before aligning tracks

Both methods in the resampling module operate on frames. SciPy rounds a fractional output length up. The built-in Fourier method rounds to the nearest frame with a minimum of one. Four frames at 48 kHz become two frames at 16 kHz with SciPy and one with the built-in method.

For the conversion rules that engines follow, see [AI R4](../specification/audio-input.md#ai-r4) and [AI R8](../specification/audio-input.md#ai-r8). For bytes without a WAV header, use the [PCM codec](./wire.md).
