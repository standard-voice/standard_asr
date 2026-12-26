---
title: Model files and downloads
description: Find out what a model needs, offer downloads, handle missing permissions, and prepare for offline use.
---

# Check and download model files {#model-files}

A model can appear in `standard-asr list` before you have the weights to run it. The weights, tokenizers, and installed system assets a recognizer needs are called **inference artifacts**. Ask the configured engine what it needs before a long job or a trip without internet access.

## Check a machine from the terminal {#terminal}

```bash
standard-asr status faster-whisper/tiny
```

If a required item is missing and `acquisition: now=yes`, you can ask the engine to get it. Review any terms, sign-in instructions, or file locations the command reports first.

If you see `blocker: action_required`, read the `action` lines. For example, `action [provide_artifacts]` can ask you to unpack a model and point the plugin at its directory. Follow the instruction and run `status` again. Retrying the download alone cannot supply a local path.

When the engine can acquire the files, run these commands.

```bash
standard-asr pull faster-whisper/tiny
standard-asr status faster-whisper/tiny --require-ready
```

Check that `pull` finishes successfully. The second command exits 0 for `ready` or `not_applicable`. Plain `status` can exit 0 with an `unavailable` report. For all exit codes see the [command-line reference](../specification/cli.md#standard-asr-status-enginemodel).

Use `--require-ready` to check files during deployment. Test a short recording separately. For example, [the DashScope preset](https://github.com/standard-voice/std-qwen3-asr/blob/150edba907acc5e9efa03a30157f3434610f8197/src/std_qwen3_asr/engine.py#L85-L155) reports `not_applicable` because the service manages the weights. With no API key, `standard-asr status qwen3-asr/flash --require-ready` still exits 0, but the first transcription raises `ConfigError`.

## Check a specific request {#inspect}

Use the same model, configuration, and request options you plan to use for transcription. For example, a model may require an extra file only for word timestamps.

```python
from standard_asr import (
    ArtifactAction,
    ArtifactContext,
    ArtifactReport,
    RuntimeParams,
    discover_models,
)

engine = discover_models().create("faster-whisper/tiny", device="cpu")
options = RuntimeParams(language="en")
context = ArtifactContext(mode="batch", params=options)
report = engine.artifact_status(context)


def show_report(report: ArtifactReport, extra_actions: tuple[ArtifactAction, ...] = ()) -> None:
    actions = list(extra_actions)
    print(report.mode, report.readiness)
    for diagnostic in report.diagnostics:
        print(diagnostic.code, diagnostic.message)
    for item in report.requirements:
        print(item.label, item.state, item.acquisition_blocker or "")
        for action in item.required_actions:
            if action not in actions:
                actions.append(action)
    for action in actions:
        print(action.message, action.url or "")


show_report(report)
```

The check reads local state without downloading files, loading weights, initializing an accelerator, or running inference. It can still take time, especially on a mounted drive. Keep it off a UI thread.

Omit the context for the engine's default request. The engine prefers batch mode when available. To check live audio, supply `mode="streaming"`. An explicit unsupported mode raises `ValueError`.

Status checks apply best-effort handling to standard options, even on a strict engine. Read `report.diagnostics`. A request that asks for unsupported timestamps may get a report for transcription without them and still fail when you send it. A parameter object from the wrong engine raises `InvalidProviderParamError` even during this check.

### Decide what to offer {#readiness}

- `ready` means all required items are ready. An optional item can still be missing.
- `not_applicable` means this request needs no separately managed artifacts. It tells you nothing about whether the engine sends audio to a remote service.
- `unavailable` means at least one required item is missing, incomplete, or corrupt. Read its blocker and any required actions.
- `unknown` means the engine cannot establish readiness with a cheap local check. Test the configuration offline before relying on it.

For a download button, check `can_acquire_now` on each item. For a warning before transcription, look for items that are not ready and have `may_acquire_during_inference`. Both can be true for the same item. An engine that can fetch files only during inference reports `unsupported` for explicit acquisition.

The report can change. A user might delete a cache to make space, then the next transcription might download the same files again. There is no change notification. Check again before a job where this matters and handle failure during transcription too. A Python call to `transcribe()` can start a transfer without prompting or reporting download progress.

## Download after the user agrees {#acquire}

The following function continues the Python example. Call it from your download action. It reports progress and preserves the failure for the application to handle.

```python
from standard_asr import ArtifactAcquisitionError, ArtifactProgress, ArtifactProgressCallbackError


def show_progress(event: ArtifactProgress) -> None:
    if event.completed_units is None or not event.total_units:
        print(event.phase)
    else:
        print(event.phase, event.completed_units, "of", event.total_units, event.unit)


def download() -> ArtifactReport:
    try:
        return engine.acquire_artifacts(context, progress=show_progress)
    except ArtifactAcquisitionError as error:
        print(error.reason)
        if error.retriable_after is not None:
            print("Retry after", error.retriable_after, "seconds")
        if error.report is not None:
            show_report(error.report, error.required_actions)
        else:
            for action in error.required_actions:
                print(action.message, action.url or "")
        raise
    except ArtifactProgressCallbackError as error:
        print("Files acquired. The progress callback failed.", error.report.readiness)
        raise
```

`download()` is synchronous. It tries **all** eligible items, including optional ones. It never submits audio. If the engine supports loading the model into the current process ahead of time, use the separate [`prepare()` hook](../specification/init-config.md#ic-11).

One file can finish downloading while another still requires permission. The operation can then raise `ArtifactAcquisitionError`. Check both the exception's actions and the requirements in its report. A sign-in step can first become known during acquisition.

### Show progress {#progress}

The callback receives updates in order, one at a time. Calls can come from different threads. For a graphical app, send updates to the UI thread. Show a phase name when there is no usable total. An unknown total and a total of zero both leave you without a useful percentage.

Raising an exception in the callback stops further notifications. The transfer continues. If acquisition and the final check succeed, `ArtifactProgressCallbackError.report` contains the final report. When running acquisition with `asyncio.to_thread`, canceling the wait does not reliably stop the download.

### Recover from a failure {#failures}

Inspect `ArtifactAcquisitionError.reason` to choose a response.

| Reason | Next step |
| --- | --- |
| `action_required` | Show the required actions. Wait for the user or operator to complete them. |
| `downloads_disabled` | Check the deployment policy and the engine's own settings. |
| `unsupported` | Check whether the engine can acquire files during inference or requires local files. |
| `busy` | Wait for the current operation. Honor `retriable_after` in seconds when present. |
| `failed` | Inspect the report and failure details. Check status again before retrying. |

The engine checks the files again after acquisition. If either inspection fails with `ArtifactStatusError`, check the files before retrying. They may already be on disk. Every item the engine tried to acquire must now be `ready`, even an optional one. A different state gives `ArtifactAcquisitionError` with reason `failed`. An item missing from the final report gives `EngineContractError`.

If inference or warm-up cannot proceed without a missing file, expect `ArtifactUnavailableError`. Acquisition during inference can also raise `ArtifactAcquisitionError`. See the [error guide](./errors.md) and the [artifact reference](../reference/artifacts.md).

## Prepare for offline use {#offline}

Run `pull` while connected, then set `STANDARD_ASR_ALLOW_DOWNLOAD=0` in the environment you plan to use for inference. Check readiness again with the deployment account and configuration. Try a representative recording there. A local status report cannot verify credentials for a remote service or available device memory.

The setting blocks artifact downloads during both explicit acquisition and inference. There is no standard setting that permits only explicit transfers. Local work such as extracting an existing archive can still run. The setting leaves other network activity, including remote transcription, up to the engine.

### Find the files {#cache}

An explicit engine setting such as `download_root` takes precedence over `STANDARD_ASR_MODEL_DIR`. Without either, a library with its own cache can keep using it. For example, a faster-whisper installation may use the Hugging Face cache even when `standard-asr cache` prints a different directory. Use the report's `location` when available. Several items can share files. A reported path alone does not mean you can safely delete it.

### Check for an updated model {#refresh}

A ready item can still point to a branch that has changed upstream. Use `standard-asr pull faster-whisper/tiny --refresh` or `engine.acquire_artifacts(context, refresh=True)` to check mutable sources again. This includes unblocked ready items and all the work a normal acquisition would do. A pinned revision needs no update check.

With downloads disabled, any mutable item makes a refresh fail, even one with a blocker. See the [download policy](../specification/download-policy.md) for the exact order of checks and the platform cache paths.
