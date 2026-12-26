---
title: Model properties and metadata
description: Inspect a preset to find its accepted inputs, languages and requirements for model files.
api_module:
  - standard_asr.contract.properties
  - standard_asr.contract.metadata
---

# Model properties and metadata

You can inspect `engine_class.properties` and `engine_class.declared_metadata` before you create an engine. [Loading the class](./discovery.md#ModelRegistry.engine_class) imports the plugin. These declarations describe the preset. Check [capabilities](./capabilities.md) on the instance for a particular feature and [artifact status](./artifacts.md) for the files a request needs.

## Can I send audio at this rate?

This preset accepts two rates but requires 16 kHz at its input. A membership check alone would tell you that 48 kHz works. Always check the required rate too.

```python
from standard_asr.engine import BaseProperties, InputKind, sample_rate_accepted

preset = BaseProperties(
    engine_id="demo",
    model_name="english",
    protocol_version="0.2.0",
    accepted_input={InputKind.ARRAY},
    native_sample_rate=16_000,
    accepted_sample_rates=[16_000, 48_000],
    required_input_sample_rate=16_000,
)
source_rate = 48_000
assert sample_rate_accepted(preset.accepted_sample_rates, source_rate)
assert preset.required_input_sample_rate != source_rate
```

For an array, the batch runtime resamples to 16 kHz when the conversion is available. When sending chunks to a streaming session, declare and send audio at the required rate. See [the rules for batch and streaming input](../specification/audio-input.md#ai-r7-1).

## Who supplies the model files?

This second declaration describes a model whose operator installs the files. The engine depends on them but has no way to acquire them itself.

```python
from standard_asr.engine import ArtifactDeclaration, DeclaredEngineMetadata

metadata = DeclaredEngineMetadata(
    artifacts=ArtifactDeclaration(
        applicable=True,
        supports_explicit_acquisition=False,
        may_acquire_during_inference=False,
    )
)
section = metadata.to_protocol_dict()["artifacts"]
assert isinstance(section, dict) and section["applicable"] is True
```

Use [`NO_ARTIFACT_LIFECYCLE`](#NO_ARTIFACT_LIFECYCLE) only when no supported request needs a separate persistent artifact. The distinction matters when the application decides whether to offer [a download action](../app-developers/model-files.md#inspect).
