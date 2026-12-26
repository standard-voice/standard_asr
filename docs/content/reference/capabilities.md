---
title: Engine capabilities
description: Check what an engine can do, which options callers can request, and how an instance can limit those choices.
api_module: standard_asr.contract.capabilities
---

# Engine capabilities {#standard_asrcontractcapabilities}

For a model you have already created, start with `engine.supports(path)`. For decisions you can make before loading the engine, use its [class declaration](../app-developers/discover-and-use.md#inspect-declarations). The [list of standard paths](../specification/capabilities.md#c-3-2) gives the exact names.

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

A request field can also exist without support. This engine declares a batch mode and leaves timestamps at their default.

```python
assert tree.role_at("batch.word_timestamps") == "requestable"
assert not tree.can_request("batch.word_timestamps")
assert tree.role_at("streaming.word_timestamps") is None
```

Use [`node_at`](#Capabilities.node_at) to inspect limits, [`covers`](#Capabilities.covers) to compare the declaration with a configured instance, and [`to_protocol_dict`](#Capabilities.to_protocol_dict) for the HTTP representation.
