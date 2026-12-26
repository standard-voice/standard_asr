---
title: Audio conversion plans
description: Check whether an input kind can reach an engine and inspect what the engine receives.
api_module:
  - standard_asr.audio.negotiation
  - standard_asr.audio.conversion
---

# Audio conversion plans

An application usually [passes a recording to the engine](../app-developers/audio.md). Inspect a plan when you want to offer only the input choices that a particular engine can use. An engine author receives the converted payload as [`PreparedAudio`](#PreparedAudio).

## Find a route

Call [`can_accept`](#can_accept) for a yes or no answer or [`negotiate`](#negotiate) to find out why. Use the engine's `properties.accepted_input` for `accepted`. In this example the engine takes files only.

```python
from standard_asr import AudioBytes, AudioPath
from standard_asr.audio.negotiation import NoViablePath, can_accept, negotiate
from standard_asr.engine import InputKind

accepted = {InputKind.ENCODED_FILE}
assert can_accept(AudioPath("missing.wav"), accepted)
answer = negotiate(AudioBytes(b""), accepted)
assert isinstance(answer, NoViablePath)
print(answer.hint)
```

The path passes because the engine accepts paths. The bytes fail because the core cannot create a temporary file to give to the engine. Neither call examines the audio. [AI R3](../specification/audio-input.md#ai-r3) gives the full conversion order.

## Prepare the input

[`execute_plan`](#execute_plan) performs the conversion and checks the limits it can measure. For example, the same array can reach one engine as samples and another as a WAV file in memory.

```python
import numpy as np

from standard_asr import AudioArray
from standard_asr.audio.conversion import execute_plan
from standard_asr.audio.negotiation import negotiate_or_raise
from standard_asr.engine import InputKind

source = AudioArray(np.zeros(160, dtype=np.float32), sample_rate=16000)
plan = negotiate_or_raise(source, {InputKind.ENCODED_BYTES})
prepared = execute_plan(
    source,
    plan,
    accepted_sample_rates=[16000],
    native_sample_rate=16000,
)
assert prepared.data is not None and prepared.data.startswith(b"RIFF")
assert prepared.container == "wav"
assert any(d.code == "audio_conversion" for d in prepared.diagnostics)
```

A plan that passes encoded bytes straight through does not establish the recording's duration or sample rate. When a rate is mandatory, see the [current restriction in AI R7.1](../specification/audio-input.md#ai-r7-1). For remote inputs, see the [HTTPS and cloud storage rules](../specification/audio-input.md#ai-r5).
