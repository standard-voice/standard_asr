---
title: Artifact reports
description: Interpret the state of a model's files, acquisition blockers, actions, and readiness.
api_module: standard_asr.contract.artifacts
---

# Artifact reports {#inference-artifacts}

Both `engine.artifact_status(context)` and `engine.acquire_artifacts(context)` return an [`ArtifactReport`](#ArtifactReport). Import these types from `standard_asr`. For a working example and the corresponding commands, see [model files and downloads](../app-developers/model-files.md).

[`ArtifactContext`](#ArtifactContext) identifies an inference mode and the `RuntimeParams` for one request. The report gives the resolved `mode`, whether artifact management is `applicable`, the individual `requirements`, any `diagnostics`, and a `readiness` value for the whole request. It cannot tell you whether a service is reachable or a device has enough memory.

## Requirement state {#requirement-state}

Each [`ArtifactRequirement`](#ArtifactRequirement) describes one logical dependency. It can cover several files. Use `artifact_id` to match items from the same engine across reports and progress updates. Use `label` for display.

| `state` | Evidence available to the engine |
| --- | --- |
| `ready` | It can use the item without acquiring new files. |
| `missing` | There is no usable copy. |
| `incomplete` | Part of the required content is present. |
| `corrupt` | A check found an integrity or layout problem. |
| `unknown` | A local inspection cannot establish the state. |

`ArtifactReport.from_requirements()` computes readiness. When `applicable` is false, `requirements` is empty and `readiness` is `not_applicable`. Otherwise only items with `required_for_inference=True` count toward readiness.

1. If all required items are ready, the report says `ready`. This includes a report with only optional items.
2. Any missing, incomplete, or corrupt required item gives `unavailable`.
3. In all other cases the report says `unknown`.

States, readiness values, blockers, action kinds, phases and units use short codes. Start with a lowercase ASCII letter. The remaining characters can include lowercase ASCII letters, digits and underscores, up to 64 characters in all. Direct construction also accepts unfamiliar readiness codes. Preserve them when forwarding a report and treat them as unready. For the exact rules, see [AR §3.3](../specification/artifact-lifecycle.md#ar-section-3-3).

### A ready model can still have missing files

In this example a preset could use a local dictionary, but the recording can be transcribed without it. The report says `ready`. An explicit acquisition would still try to get the dictionary.

```python
from standard_asr import ArtifactReport, ArtifactRequirement

dictionary = ArtifactRequirement(
    artifact_id="medical-terms",
    label="Medical dictionary",
    state="missing",
    required_for_inference=False,
    can_acquire_now=True,
    may_acquire_during_inference=False,
    source_is_mutable=False,
)
report = ArtifactReport.from_requirements(
    mode="batch",
    applicable=True,
    requirements=[dictionary],
)
assert report.readiness == "ready"
assert report.requirements[0].can_acquire_now
```

## Actions and blockers {#actions}

For any state other than `ready`, check `can_acquire_now`. When this is false, `acquisition_blocker` explains why. The standard values are `action_required`, `downloads_disabled`, and `unsupported`. A ready item has no blocker and has `can_acquire_now=False`.

Each `ArtifactAction` in `required_actions` has a machine-readable `kind`, a `message` for the operator, and an optional HTTPS `url`. Present the action to the user. A plugin can ask them to accept terms, authenticate, request access, supply files, or install software.

`may_acquire_during_inference` describes what can happen during transcription. `source_is_mutable` says whether the source can resolve to different content. A ready item with a mutable source still qualifies for a [refresh](../app-developers/model-files.md#refresh).

## Errors {#error-handling}

`ArtifactStatusError` reports an inspection failure. A report with `readiness="unknown"` means that inspection succeeded but could not establish readiness.

`ArtifactUnavailableError` always carries the report that explains why inference or warm-up could not proceed. `ArtifactAcquisitionError` can carry a report, further actions, and a suggested retry delay in seconds. Read `reason` on either exception. For details see [exceptions](./exceptions.md) and [AR.8](../specification/artifact-lifecycle.md#ar-8).

## Declarations and reports {#engine-author-contract}

The [class declaration](./properties.md#ArtifactDeclaration) describes what the preset might need across all configurations. The report covers one request on a configured instance. A [progress callback](#ArtifactProgressCallback) receives updates during acquisition. Read the final report to check what became available. To implement these methods, see [manage model files](../engine-authors/model-files.md) and [AR §3.2](../specification/artifact-lifecycle.md#ar-section-3-2).
