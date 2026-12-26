---
title: Compliance reports and recordings
description: Check plugin registration, read warnings, and verify transcripts and event sequences from a recording.
api_module: standard_asr.compliance
---

# Compliance reports and recordings {#standard_asrcompliance}

Use [`check_entrypoints`](#check_entrypoints) for an installation, [`check_transcription_result`](#check_transcription_result) for a batch result and [`check_event_sequence`](#check_event_sequence) for a streaming recording. For checks that send requests to an engine, see [test an engine instance](./engine-checks.md).

## Check the intended installation

A passing [report](#ComplianceReport) can include warnings about skipped instances. For example, a factory that requires credentials can pass the class checks without the suite ever inspecting an instance. Read both levels of [issues](#ComplianceIssue).

If the test depends on a particular installed key, check for the exact name first. The `names` filter silently skips unknown names, even when none of them match.

```python
from standard_asr import discover_models
from standard_asr.compliance import ComplianceReport, check_entrypoints


def check_installed(key: str) -> ComplianceReport:
    registry = discover_models(strict=True)
    if key not in registry.names():
        raise LookupError(f"Expected {key}. Found {registry.names()}")
    report = check_entrypoints(registry, names=[key])
    for warning in report.iter_level("warning"):
        print(warning.code, warning.message)
    return report
```

Here strict discovery can raise before the check runs. If you need a report that includes invalid declarations, let `check_entrypoints(strict_discovery=True)` do discovery. See [test a plugin](../engine-authors/compliance.md) for a complete test run.

## Tell a valid sequence from a successful transcription

An engine can report a failure correctly. This sequence passes the protocol checks, even though there is no transcript to use.

```python
from standard_asr import TranscriptionEvent
from standard_asr.compliance import check_event_sequence

events = [TranscriptionEvent.make_error("engine_error")]
assert check_event_sequence(events).passed
assert events[-1].is_terminal
assert events[-1].type == "error"
```

Check for `done` and review any earlier recoverable errors, especially `content_lost`. Compare the transcript with known speech. The [recording example](../engine-authors/compliance.md#recorded-output) tests both batch and streaming results.
