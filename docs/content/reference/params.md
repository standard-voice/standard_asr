---
title: Request parameters
description: Check the Python and JSON fields and see how the runtime handles unsupported options.
api_module:
  - standard_asr.contract.params
  - standard_asr.runtime.gating
---

# Request parameters

Pass [`RuntimeParams`](#RuntimeParams) to `transcribe` or `start_transcription`. For the server, [check the JSON options](./server.md#check-a-json-request-before-sending-it) with [`WireRuntimeParams`](#WireRuntimeParams). Both types validate the values before the engine decides whether it can honor them.

For help choosing settings, see [options for a recording](../app-developers/request-options.md) or [portable options over HTTP and WebSocket](../specification/server-api.md#portable-options).

## Check an option against a mode

This batch engine declares no support for prompts. Even setting [`RuntimeParams.prompt`](#RuntimeParams.prompt) to the empty string requests the feature. With `strict=False` the runtime drops it and tells you what changed.

```python
from standard_asr import InvalidProviderParamError, RuntimeParams
from standard_asr.engine import BatchCapabilities, Capabilities, ProviderParams
from standard_asr.runtime.gating import gate_params

caps = Capabilities(batch=BatchCapabilities())
request = RuntimeParams(prompt="")
options, changes = gate_params(request, caps, "batch", strict=False)
assert request.prompt == "" and options.prompt is None
assert [change.code for change in changes] == ["unsupported_parameter_ignored"]
```

Now suppose the application switches engines but keeps the first engine's settings. The new engine accepts no provider parameters. This error stops the request under either policy.

```python
class PreviousOptions(ProviderParams):
    beam_size: int = 3


request = RuntimeParams(provider_params=PreviousOptions())
try:
    gate_params(request, caps, "batch", strict=False)
except InvalidProviderParamError:
    print("Remove the previous engine's options before switching.")
else:
    raise AssertionError("The new engine accepted the previous options.")
```

Engines built with `EngineBase` already call [`gate_params`](#gate_params). Its output still needs [language selection](./language.md). See the rules for [unsupported requests](../specification/runtime-parameters.md#rt-r2) and [converting hints to a prompt](../specification/runtime-parameters.md#guidance-fallback).
