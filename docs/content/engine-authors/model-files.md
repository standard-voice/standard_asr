---
title: Manage model files
description: Declare which files a preset can need, inspect them without side effects, and test explicit acquisition offline.
---

# Manage model files {#manage-model-files}

An application needs to know whether it can run a model before it sends a recording. Your engine knows where its weights live and which options need extra files. Report those dependencies through the [artifact API](../reference/artifacts.md). An artifact can stand for several files that work together, such as a checkpoint and its index.

## Decide what the preset needs {#declaration}

Set `declared_metadata.artifacts` on the engine class. Use `NO_ARTIFACT_LIFECYCLE` when the plugin and its dependencies include everything, or when an independent service manages all the files. A system asset that the user must install separately counts as an artifact.

Otherwise set `applicable=True` on `ArtifactDeclaration`. Answer two questions for the preset across all supported configurations.

- Can the application ask the engine to get any of these files? Set `supports_explicit_acquisition=True` and implement `_acquire_artifacts`.
- Can the engine acquire any during inference? Set `may_acquire_during_inference=True` and document what can trigger that work.

Set both fields explicitly. If only an operator can supply the files, both are false. Whenever the declaration has `applicable=True`, implement `_artifact_requirements`. An individual report can narrow what the class declares.

## Exercise the hooks offline {#example}

Install the [test plugin](./adapt-an-asr-system.md) first. Save the next two blocks together as `check_files.py`. The test uses a five-byte file in a temporary directory so you can follow every state change. The engine still produces fixed test text.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar

from my_engine import MyConfig, MyEngine
from standard_asr import ArtifactUnavailableError, ConfigError
from standard_asr.engine import (
    ArtifactContext,
    ArtifactDeclaration,
    ArtifactProgress,
    ArtifactProgressCallback,
    ArtifactRequirement,
    BaseConfig,
    DeclaredEngineMetadata,
    Diagnostic,
    PreparedAudio,
    RuntimeParams,
    TranscriptionResult,
)


class FileConfig(MyConfig):
    directory: Path


class FileEngine(MyEngine):
    config_type: ClassVar[type[BaseConfig[str]] | None] = FileConfig
    declared_metadata: ClassVar[DeclaredEngineMetadata] = DeclaredEngineMetadata(
        artifacts=ArtifactDeclaration(
            applicable=True,
            supports_explicit_acquisition=True,
            may_acquire_during_inference=False,
        )
    )

    def __init__(self, **settings: Any) -> None:
        config = FileConfig.from_env("my-engine", **settings)
        if not config.directory.is_absolute():
            raise ConfigError("Use an absolute directory for the test.")
        self.config = config
        self.target = config.directory / "example.txt"

    def _artifact_requirements(
        self, context: ArtifactContext
    ) -> tuple[bool, tuple[ArtifactRequirement, ...], tuple[Diagnostic, ...]]:
        try:
            with self.target.open("rb") as file:
                state = "ready" if file.read(6) == b"hello" else "corrupt"
        except FileNotFoundError:
            state = "missing"
        item = ArtifactRequirement(
            artifact_id="example",
            label="Example text",
            location=self.target,
            state=state,
            required_for_inference=True,
            can_acquire_now=state != "ready",
            may_acquire_during_inference=False,
            source_is_mutable=False,
        )
        return True, (item,), ()

    def _acquire_artifacts(
        self,
        context: ArtifactContext,
        requirements: tuple[ArtifactRequirement, ...],
        refresh: bool,
        progress: ArtifactProgressCallback | None,
    ) -> None:
        self.target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.target.parent) as staging:
            candidate = Path(staging) / self.target.name
            candidate.write_bytes(b"hello")
            candidate.replace(self.target)
        if progress is not None:
            progress(ArtifactProgress(phase="transferring", artifact_id="example"))

    def _transcribe(self, prepared: PreparedAudio, params: RuntimeParams) -> TranscriptionResult:
        report = self.artifact_status(ArtifactContext(mode="batch", params=params))
        item = report.requirements[0]
        if item.state != "ready":
            raise ArtifactUnavailableError(
                "Acquire the example text before transcription.",
                reason="missing" if item.state == "missing" else "corrupt",
                report=report,
            )
        return super()._transcribe(prepared, params)
```

The status hook reads at most six bytes. A sixth byte proves that the file differs from the expected five. The acquisition hook writes the complete file beside its destination, then replaces the old copy in one operation.

```python
with TemporaryDirectory() as directory:
    engine = FileEngine(directory=Path(directory).resolve())
    before = engine.artifact_status()
    assert before.readiness == "unavailable"
    assert not engine.target.exists()

    events: list[ArtifactProgress] = []
    after = engine.acquire_artifacts(progress=events.append)
    assert after.readiness == "ready"
    assert [e.phase for e in events] == ["resolving", "transferring", "finalizing"]

    events.clear()
    assert engine.acquire_artifacts(progress=events.append) == after
    assert not events
```

Run `python -I check_files.py`. Success produces no output. The first call inspects the directory without creating the file. The second obtains it. The third finds no work, so even the progress callback stays idle. The base emits `resolving` and `finalizing` around the hook. If the application callback raises an exception, delivery stops but acquisition continues. If acquisition and the final check both succeed, the caller gets `ArtifactProgressCallbackError` with the final report in `exc.report`.

## Report one request at a time {#status}

The hook receives an `ArtifactContext` with a resolved mode and request options. The core uses best effort for standard options during inspection, even on a strict engine. Check the options you received. A word aligner might appear only for word timing.

Keep inspection local and read-only. Do not load the model, repair the cache, contact a service, or probe a GPU. Use `unknown` if inspection works but the evidence is insufficient. Raise `ArtifactStatusError` if inspection itself fails.

Use the same `artifact_id` across inspections and progress events. For any item that is not ready and cannot be acquired now, supply an [`acquisition_blocker`](../reference/artifacts.md#ArtifactRequirement.acquisition_blocker). Keep credentials and signed URLs out of reports.

### When an operator supplies the files {#operator-files}

Suppose the recognizer needs an encoder, a decoder, and a vocabulary in the same directory. A user who sees three missing files might look for three downloads. If the files come in one bundle, report one requirement and tell the user where to put it.

Here is the item to return from `_artifact_requirements` when the entire bundle is missing. This example runs on its own.

```python
from standard_asr.engine import ArtifactAction, ArtifactRequirement

install = ArtifactAction(
    kind="provide_artifacts",
    message="Unpack the English model and set the directory option to the unpacked folder.",
)
bundle = ArtifactRequirement(
    artifact_id="english",
    label="English model",
    state="missing",
    required_for_inference=True,
    can_acquire_now=False,
    may_acquire_during_inference=False,
    source_is_mutable=False,
    acquisition_blocker="action_required",
    required_actions=(install,),
)
```

Run `standard-asr status` with your model key. Check that the output shows `action [provide_artifacts]` and the instruction. Try the same command after installing just the vocabulary. Report `incomplete` if the bundle is only partly present. Once all files are usable, report `ready` with no blocker or actions. Keep `can_acquire_now=False`. The user has no work left to do.

## Acquire only the requested items {#acquire}

The base selects the targets, including eligible optional items, and calls the synchronous hook. Respect `refresh` for mutable sources. Return `None`. The base inspects again. It must find every attempted ID and each one must be ready, including optional items. If you offer progress counts, include a unit. See [AR.3–7](../specification/artifact-lifecycle.md#ar-3) for failures, callback errors, and precedence.

Check `allow_downloads()` before each network transfer, including implicit ones during inference. Also enforce the plugin's own offline setting, even on refresh. [Download policy](../specification/download-policy.md) distinguishes a transfer from local work. Guard concurrent writes with the native cache's lock or another safe strategy. A busy engine can raise `ArtifactAcquisitionError` with `reason="busy"`.

A successful check cannot reserve the files. Handle a missing requirement again at load time. Use `ArtifactUnavailableError` with a report when the engine cannot proceed and `ArtifactAcquisitionError` when an acquisition attempt fails. Keep [process warm-up](../specification/init-config.md#ic-11) separate. Loading a model in one process cannot warm another.

Run your own tests with missing, partial, and corrupt data, with downloads disabled, and with concurrent requests. The [default compliance checks](../specification/artifact-lifecycle.md#ar-10) inspect declarations and method signatures without calling the artifact operations.
