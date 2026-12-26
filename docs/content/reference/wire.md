---
title: Streaming audio and PCM
description: Declare a frame format, encode floating-point samples, and decode raw PCM bytes.
api_module:
  - standard_asr.audio.format
  - standard_asr.audio.wire
---

# Streaming audio and PCM {#standard_asraudiowire}

Check [whether the engine takes live input](./interface.md#before-sending-microphone-audio) before asking for `recommended_wire_format()`. Even a batch engine can return a format. If it returns `None`, check the engine's requirements before choosing a format. The core does not resample incoming frames or mix channels for you.

This example assumes the engine accepts mono audio at 16 kHz in `pcm_s16le`. The bytes contain three samples and no WAV header.

```python
import numpy as np

from standard_asr import AudioFormat
from standard_asr.audio.wire import CANONICAL_WIRE_ENCODING, pcm16_decode, pcm16_encode

audio_format = AudioFormat(encoding=CANONICAL_WIRE_ENCODING, sample_rate=16_000)
frame = pcm16_encode(np.array([-1.0, 0.0, 1.0], dtype=np.float32))
assert frame.hex() == "01800000ff7f"
assert pcm16_decode(frame).shape == (3,)
```

For the rest of the session, see [display live captions](../app-developers/streaming.md). For the exact rate checks, see [AI R7.2](../specification/audio-input.md#ai-r7-2).
