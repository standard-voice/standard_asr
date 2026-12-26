---
title: Engine checks
description: Test a configured instance for parameter handling, audio format support, and synchronous session shutdown.
api_module: standard_asr.compliance
api_members:
  - check_recommended_wire_format
  - check_provider_params_swap_safety
  - check_streaming_param_gating
  - check_sync_bridge
  - validate_bridge_timeout
  - SupportsWireRecommendation
  - SupportsCapabilities
  - DEFAULT_SYNC_BRIDGE_TIMEOUT
---

# Test an engine instance

Use these functions when you need to pass settings to an engine before a check. Each returns a [compliance report](./compliance.md#ComplianceReport), except the [timeout validator](#validate_bridge_timeout). For the checks on an installed wheel, see [test a plugin](../engine-authors/compliance.md#commands).

## Choose what can run

[Check the recommended format](#check_recommended_wire_format) to compare a proposed audio format with the declared inputs. This check runs even for batch engines during [registration checks](./compliance.md#check_entrypoints).

[Try foreign parameters](#check_provider_params_swap_safety) to exercise `transcribe`. [Try an unsupported streaming request](#check_streaming_param_gating) to exercise `start_transcription` when a suitable request exists. Both can reach a paid service if the engine starts inference before checking the request.

## Check shutdown

[`check_sync_bridge`](#check_sync_bridge) can open a real connection. Pass a callable that creates a new session. This example requires a model that accepts chunks and recommends a format. Run it with a test account if the provider charges for connections.

```python
from standard_asr import StandardASR
from standard_asr.compliance import ComplianceReport, check_sync_bridge


def check_shutdown(engine: StandardASR) -> ComplianceReport:
    if not engine.supports("streaming_input"):
        raise ValueError("Choose a model that accepts audio in chunks.")
    fmt = engine.recommended_wire_format()
    if fmt is None:
        raise ValueError("Consult the plugin for a supported audio format.")
    return check_sync_bridge(
        lambda: engine.start_transcription(audio_format=fmt),
        engine=engine,
    )
```

If the plugin opens a session without arguments, call `check_sync_bridge(engine.start_transcription, engine=engine)`. Pass the method itself so the check can create the session and time its setup. A pass here leaves the [explicit format used by the CLI](../engine-authors/compliance.md#managed-format) untested.

The check ends input without sending a chunk. If setup or shutdown times out, inspect the engine logs and try a longer `timeout`. A session can also end promptly with an error. Use [recorded output](./compliance.md#check_event_sequence) to test the events and the [synchronous wrapper](./sync.md) to handle failures in your application.
