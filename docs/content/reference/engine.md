---
title: Engine imports
description: Find the configuration, declarations, method inputs, and output types for an engine plugin.
api_module: standard_asr.engine
---

# Engine imports {#standard_asrengine}

Start with [build your first plugin](../engine-authors/adapt-an-asr-system.md) for a complete, installable example. The [base class](./engine-base.md#EngineBase) documents the methods you implement. The [engine interface](./interface.md#StandardASR) describes the methods applications call.

## Choose an import path

Import configuration, input requirements, capabilities, and result types from `standard_asr.engine`. Use `standard_asr` for the [exceptions](./exceptions.md) you raise and `standard_asr.compliance` for [tests](./compliance.md).

```python
from standard_asr.compliance import check_transcription_result
from standard_asr.engine import BatchCapabilities, Capabilities, TranscriptionResult

capabilities = Capabilities(batch=BatchCapabilities())
result = TranscriptionResult(text="Ready.")
assert check_transcription_result(result, capabilities=capabilities).passed
```

This example checks one batch result against a declaration. A working preset also needs [properties and metadata](./properties.md) and an [entry point](../engine-authors/plugin-entry-points.md). For the settings that belong to one instance, see [engine configuration](./config.md).
