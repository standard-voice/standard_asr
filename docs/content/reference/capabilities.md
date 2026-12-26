---
title: Engine capabilities
description: Check what an engine can do, which options callers can request, and how an instance can limit those choices.
api_module: standard_asr.contract.capabilities
---

# Engine capabilities {#standard_asrcontractcapabilities}

For a model you have already created, start with [`engine.supports(path)`](./interface.md#StandardASR.supports). Before loading the engine, use its [class declaration](../app-developers/discover-and-use.md#inspect-declarations). The [list of standard paths](../specification/capabilities.md#c-3-2) gives the exact names.

For example, `batch.guidance.prompt` tells you whether to offer a text box for [`RuntimeParams.prompt`](./params.md#RuntimeParams.prompt). Check [`constraints.max_tokens`](#PromptConstraints.max_tokens) for a limit on the prompt. The [length estimate](../specification/runtime-parameters.md#prompt-length) counts `Q3 budget` as two units. For `人工智能` it counts one unbroken string plus one unit for each of the four Chinese characters, for a total of five.

## Can the user ask for speaker labels?

Some engines label speakers on every call. A request for labels works, but clearing a checkbox cannot turn them off. Ask about both the feature and the [`always_on` trait](#DiarizationCapability).

```python
from standard_asr.engine import (
    BatchCapabilities,
    Capabilities,
    DiarizationCapability,
    TraitFlagCapability,
)

labels = DiarizationCapability(supported=True, always_on=TraitFlagCapability(supported=True))
tree = Capabilities(batch=BatchCapabilities(diarization=labels))
assert tree.can_request("batch.diarization")
assert tree.supports("batch.diarization.always_on")
assert tree.role_at("batch.diarization.always_on") == "trait"
assert not tree.can_request("batch.diarization.always_on")
```

Use [`role_at()`](#Capabilities.role_at) to decide what to put on the screen. A `trait` such as automatic labeling describes what the engine does. Show `constraints` such as the [maximum number of speakers](#DiarizationConstraints.max_speakers) next to the corresponding control. In this example the engine gives no maximum.

For a [standard capability](../specification/capabilities.md#capability-roles), `requestable` means there is a request field. Use [`can_request()`](#Capabilities.can_request) to decide whether to enable the control. The same engine declares batch mode but leaves word timestamps disabled. It declares no streaming mode at all.

```python
assert tree.role_at("batch.diarization.constraints") == "constraints"
assert labels.constraints.max_speakers is None
assert tree.role_at("batch.word_timestamps") == "requestable"
assert not tree.can_request("batch.word_timestamps")
assert tree.role_at("streaming.word_timestamps") is None
```

Use [`node_at`](#Capabilities.node_at) to inspect limits, [`covers`](#Capabilities.covers) to compare the declaration with a configured instance, and [`to_protocol_dict`](#Capabilities.to_protocol_dict) for the HTTP representation.
