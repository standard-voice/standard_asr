---
title: Your first engine plugin
description: Package a test engine in two files, discover it from a clean Python environment, and check its contract.
---

# Build your first engine plugin {#adapting-an-asr-system-to-standard-asr-engine-authors}

If you can already turn a waveform into text, you can expose that recognizer to a [model picker](../two-engines.md#picker), the [CLI](../tools/command-line.md), and the [reference server](../tools/http.md) with one Python package.

For a batch plugin, describe the audio and settings you accept, register a preset, and implement `_transcribe`. The base class checks each request, prepares the audio, and provides both the synchronous call and its [async wrapper](../reference/engine-base.md#EngineBase.transcribe_async). You load the recognizer and turn its output into a result. Live input requires a separate [streaming session](./streaming.md).

Start with a test engine that returns `hello` for every recording and adds a warning to the result. You can verify installation and discovery without loading any weights.

Create an empty directory with two files, `pyproject.toml` and `my_engine.py`. Use Python 3.12 or 3.13 and Git for the steps below. Choose 3.13 if you plan to try the PocketSphinx examples.

To see where the tutorial leads, [try the finished plugin](../two-engines.md) first. It has two presets for real recordings. Use a separate environment for this tutorial because it builds the same package name with a test preset.

## Register one preset {#the-contract}

Put this in `pyproject.toml`.

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "std-my-engine"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = ["standard-asr>=0.2.0.dev0,<0.3"]

[project.entry-points."standard_asr.models"]
"my-engine/base" = "my_engine:MyEngine"

[tool.setuptools]
py-modules = ["my_engine"]
```

The installed package is `std-my-engine`. An application selects the model key `my-engine/base`. When it needs the engine, the registry imports `MyEngine` from `my_engine.py`. The entry point connects those names.

## Write a batch engine you can test {#minimal-batch-engine}

Save this block as `my_engine.py`. Start reading at `MyEngine._transcribe`. That is where your recognizer goes. The other two classes tell applications what to ask the user for (`MyConfig`) and what audio to send (`MyProps`).

This test engine has one language setting. It lets you check that a choice made by an application reaches your method. In the [next example](./batch.md), the recognizer has a fixed language, so you can remove the choice.

```python
from typing import Any, ClassVar, Literal

from standard_asr import EngineContractError
from standard_asr.engine import (
    NO_ARTIFACT_LIFECYCLE,
    BaseConfig,
    BaseProperties,
    BatchCapabilities,
    Capabilities,
    DeclaredEngineMetadata,
    Diagnostic,
    EngineBase,
    InputKind,
    LanguageCapabilities,
    LanguageConfigMixin,
    LanguageOverrideCapability,
    PreparedAudio,
    RuntimeParams,
    SampleRateRange,
    TranscriptionResult,
)


class MyConfig(LanguageConfigMixin, BaseConfig[Literal["my-engine"]]):
    engine: Literal["my-engine"] = "my-engine"
    default_language: str | None = "en"


class MyProps(BaseProperties):
    engine_id: str = "my-engine"
    model_name: str = "base"
    protocol_version: str = "0.2.0"
    accepted_input: set[InputKind] = {InputKind.ARRAY}
    native_sample_rate: int = 16000
    accepted_sample_rates: list[int] | SampleRateRange | Literal["any"] = [16000]
    selectable_languages: list[str] = ["en", "auto"]
    detectable_languages: list[str] = ["en"]


class MyEngine(EngineBase):
    properties: ClassVar[BaseProperties] = MyProps()
    config_type: ClassVar[type[BaseConfig[str]] | None] = MyConfig
    declared_capabilities: ClassVar[Capabilities] = Capabilities(
        batch=BatchCapabilities(
            language=LanguageCapabilities(
                runtime_override=LanguageOverrideCapability(supported=True)
            )
        )
    )
    declared_metadata: ClassVar[DeclaredEngineMetadata] = DeclaredEngineMetadata(
        artifacts=NO_ARTIFACT_LIFECYCLE
    )

    def __init__(self, **settings: Any) -> None:
        defaults = MyConfig.env_overrides("my-engine")
        self.config = MyConfig.model_validate(defaults | settings)

    def _transcribe(self, prepared: PreparedAudio, params: RuntimeParams) -> TranscriptionResult:
        if prepared.array is None or prepared.sample_rate != 16000:
            raise EngineContractError("Expected a 16 kHz waveform.")
        return TranscriptionResult(
            text="hello",
            duration=prepared.array.shape[0] / prepared.sample_rate,
            detected_language="en" if params.language == "auto" else None,
            diagnostics=[
                Diagnostic(
                    level="warning",
                    code="example_fixed_text",
                    message="This test plugin always returns hello. No speech was recognized.",
                )
            ],
        )
```

An application can inspect four [class attributes](../reference/engine-base.md) before it creates an engine. For this preset, `properties` tells the library to prepare a 16 kHz array. The app can read `config_type` to offer a default language and `declared_capabilities` to see if the user can change it for one recording. The `artifacts` field in `declared_metadata` tells the app there are no separate files to acquire.

The registry checks `protocol_version` against the core. Set it to the protocol your plugin implements, independently of your package version and the range of core versions in `dependencies`. Copying the installed core's version can claim support for a protocol you have never tested.

The constructor reads settings without loading a model. This example has no aliases or credentials. Explicit settings take precedence over environment variables. For a production plugin, use [`from_env` and secret fields](./configuration.md#settings).

`EngineBase.transcribe()` checks the request and prepares the waveform. Your `_transcribe` method receives the effective language. For `"auto"` this test engine simulates a recognizer that always detects English. A real engine must return the language it actually detected or leave `detected_language` unset. Returning `"auto"` would make the result invalid.

## Install and check the plugin {#install-plugin}

From the directory containing the two files, create and activate a [new virtual environment](../quickstart.md#install). Install the development version of the core and the current directory together. If pip sees only `0.1.1` on PyPI, installing `.` alone fails because this example needs the newer API.

```bash
python -m pip install "standard-asr @ git+https://github.com/standard-voice/standard_asr.git@main" .
standard-asr list
standard-asr show my-engine/base
standard-asr compliance entrypoints --strict-discovery
standard-asr compliance run my-engine/base
```

Look for `my-engine/base` in the list, then check that `show` reports your settings and capabilities. If the key is missing, check the [entry point](./plugin-entry-points.md#naming-rules) and reinstall after changing `pyproject.toml`.

Both compliance commands should pass. They check registration and parts of the implementation. Neither can tell you whether the recognizer got a word right. If you see `missing_config` or `missing_config_type`, [check where you assigned the settings](./compliance.md#configuration).

## Call it from an application {#smoke-test}

Save this as `check_plugin.py`. It passes one second of silence, so you need no recording.

```python
import numpy as np

from standard_asr import RuntimeParams, discover_models

engine = discover_models(strict=True).create("my-engine/base")
audio = (np.zeros(16000, dtype=np.float32), 16000)
result = engine.transcribe(audio, RuntimeParams(language="auto"))
print(result.text)
for notice in result.diagnostics:
    print(notice.code, notice.message)
```

Run `python -I check_plugin.py`. Isolated mode keeps the script directory off the import path. This checks that Python can import the installed module even if the source file happens to sit beside the script. Expect `hello` and the `example_fixed_text` warning.

Add `print(result.detected_language)` to the end of the script. The request for automatic detection gives `en`. Change `language="auto"` to `language="en"` and run it again. Now you get `None`. You told the engine which language to use, so it skipped detection.

## Replace the test behavior {#publish}

Keep this package in a test environment. Before distributing your own plugin, replace the fixed result, choose a unique engine ID, and declare only what your recognizer does.

- [Connect a recognizer](./batch.md) to the batch method and build a result.
- [Configure an engine](./configuration.md) and map request options to its native arguments.
- [Manage model files](./model-files.md) if the engine needs separately installed files.
- [Implement a streaming session](./streaming.md) and [send corrections](./events.md) if your recognizer streams.
- [Build and install a wheel](./plugin-entry-points.md#local-testing-with-a-plugin). [Test the installed plugin](./compliance.md) with real recordings before you [distribute it](./plugin-entry-points.md#checklist-for-plugin-authors).
