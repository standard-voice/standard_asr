---
title: Artifact reports
description: Interpret the state of a model's files, acquisition blockers, actions, and readiness.
---

# Artifact reports {#inference-artifacts}

Both `engine.artifact_status(context)` and `engine.acquire_artifacts(context)` return an `ArtifactReport`. Import the data types on this page from `standard_asr`. For a working example and the corresponding commands, see [model files and downloads](../app-developers/model-files.md).

`ArtifactContext` identifies an inference mode and the `RuntimeParams` for one request. The report gives the resolved `mode`, whether artifact management is `applicable`, the individual `requirements`, any `diagnostics`, and a `readiness` value for the whole request. The report belongs to that configuration and request. It cannot tell you whether a service is reachable or a device has enough memory.

## Requirement state {#requirement-state}

Each `ArtifactRequirement` describes one logical dependency. It can cover several files. Use `artifact_id` to match items from the same engine across reports and progress updates. Use `label` for display.

| `state` | Evidence available to the engine |
| --- | --- |
| `ready` | It can use the item without acquiring new files. |
| `missing` | There is no usable copy. |
| `incomplete` | Part of the required content is present. |
| `corrupt` | A check found an integrity or layout problem. |
| `unknown` | A local inspection cannot establish the state. |

When `applicable` is false, `requirements` is empty and `readiness` is `not_applicable`. Otherwise only items with `required_for_inference=True` count toward readiness.

1. If all required items are ready, the report says `ready`. This includes a report with only optional items.
2. Any missing, incomplete, or corrupt required item gives `unavailable`.
3. In all other cases the report says `unknown`.

The protocol allows new state and readiness strings. Preserve unfamiliar values and avoid assuming success. For the exact rules see [AR §3.3](../specification/artifact-lifecycle.md#ar-section-3-3).

## Actions and blockers {#actions}

An item marked `can_acquire_now` is eligible for explicit acquisition. Otherwise a non-ready item gives an `acquisition_blocker`. The standard values are `action_required`, `downloads_disabled`, and `unsupported`. A ready item has no blocker and has `can_acquire_now=False`.

Each `ArtifactAction` in `required_actions` has a machine-readable `kind`, a `message` for the operator, and an optional HTTPS `url`. Present the action to the user. A plugin can ask them to accept terms, authenticate, request access, supply files, or install software.

`may_acquire_during_inference` describes what can happen during transcription. `source_is_mutable` says whether the source can resolve to different content. A ready item with a mutable source still qualifies for a [refresh](../app-developers/model-files.md#refresh).

## Errors {#error-handling}

`ArtifactStatusError` reports an inspection failure. A report with `readiness="unknown"` means that inspection succeeded but could not establish readiness.

`ArtifactUnavailableError` always carries the report that explains why inference or warm-up could not proceed. `ArtifactAcquisitionError` can carry a report, further actions, and a suggested retry delay in seconds. Read `reason` on either exception. For details see [exceptions](./exceptions.md) and [AR.8](../specification/artifact-lifecycle.md#ar-8).

## Declarations and reports {#engine-author-contract}

The engine class declares which operations any of its instances might need. Read [AR §3.2](../specification/artifact-lifecycle.md#ar-section-3-2) before setting `declared_metadata.artifacts`. A configured engine can narrow that declaration. An engine with nothing to manage still implements the lifecycle methods and declares `NO_ARTIFACT_LIFECYCLE`.

In an `EngineBase` subclass, implement `_artifact_requirements` for local inspection and `_acquire_artifacts` for explicit acquisition when applicable. The public methods check the context, compute readiness, enforce declaration limits, deliver progress, and verify the final report. An engine limited to acquisition during inference must declare that limitation and leave the explicit operation unsupported.
