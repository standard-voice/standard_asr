---
title: Register and package presets
description: Choose a model key, expose an engine class or factory, and verify what discovery sees after installation.
---

# Register and package presets {#plugin-entry-points}

An installed plugin tells Python which presets it supplies through the `standard_asr.models` entry point group. Register one entry per preset. Applications can then [list and choose models](../app-developers/discover-and-use.md) without importing your package by name.

For a complete project, start with [your first engine plugin](./adapt-an-asr-system.md). To check an installed one, go to [compliance testing](./compliance.md).

## Choose the model key {#naming-rules}

In `pyproject.toml`, quote each key so TOML treats the entire name as one string. This example uses the classes from the [batch guide](./batch.md).

```toml
[project.entry-points."standard_asr.models"]
"my-engine/base" = "my_engine:MyEngine"
"my-engine/english" = "my_engine:English"
```

The name before the slash identifies the engine. Start with a lowercase ASCII letter or digit. The rest can also include `.`, `_`, and `-`. Discovery rejects uppercase letters and folds runs of separators to one hyphen. A declaration of `my_engine/base` routes to `my-engine/base`. Use `my-engine` for `properties.engine_id` and `config.engine`.

The name after the slash selects the preset. Start with an ASCII letter or digit. The rest can also include `.`, `_`, `+`, `%`, `:`, and `-`. Case matters. Give each preset a matching `properties.model_name`. The computed `properties.model_id` must match the canonical key.

The distribution name can differ from the engine ID. For example, `std-my-engine` installs both presets above. Two distributions must never share a normalized engine ID, even if the presets differ. See [IC.2](../specification/init-config.md#ic-2).

### Default models {#default-models}

Prefer a named preset. To publish a default, declare `"my-engine/"` and set `model_name=""`. Explain what users get when they choose it. The core logs a warning for an empty name.

The slash is required in a declaration. A caller can look up `"my-engine"` as shorthand for `"my-engine/"`. It never means “the first installed preset.”

## Expose a class or a factory {#declaring-entry-points}

The value after `=` names an importable module and an attribute in it. A class works directly. To use a factory, append this function to the first plugin's `my_engine.py` and change the target for `"my-engine/base"` to `"my_engine:create_base"`.

```python
def create_base(**settings: Any) -> MyEngine:
    return MyEngine(**settings)
```

The annotation must resolve at runtime to the exact class you return. A protocol such as `StandardASR` cannot tell a settings form which fields to show. A subclass can have different capabilities. A missing or unreadable annotation causes `class_metadata_unreadable`. A different return class causes `factory_return_class_mismatch` in compliance and `EngineContractError` in `registry.create()` when the declared class resolved.

### What a caller can inspect {#required-metadata}

Discovery reads package metadata. A caller that asks for the class or its schema can import the module without calling the factory. Keep model loading and authentication out of the import and the constructor.

Declare `properties`, `declared_capabilities`, and `declared_metadata` on the class. Pin the [protocol version](../specification/protocol-version.md#ar-1) in `properties`. Supply the [artifact declaration](./model-files.md#declaration) even if the preset has no model files to manage. Use `x_<vendor>_<name>` for extra metadata sections.

Expose your [configuration and request types](./configuration.md) through `config_type` and `provider_params_type`. Keep the preset in the class. A second model selector in the constructor could make the instance differ from what discovery described.

## Verify the package {#local-testing-with-a-plugin}

In a test environment with the [development core](../installation.md#install-from-source) installed, build the wheel from the directory containing `pyproject.toml`. The filename here assumes the tutorial package name and version.

```bash
python -m pip wheel --no-deps --wheel-dir dist .
python -m pip install dist/std_my_engine-0.1.0-py3-none-any.whl
python -m pip check
standard-asr list
standard-asr show my-engine/base
standard-asr compliance entrypoints --strict-discovery
```

Build a new wheel after changing the entry points. Install it in a fresh environment, even if an editable install worked on your machine. If you see an old key, run `python -m pip show std-my-engine` to check which version you installed and where.

### The key appears but the engine fails to load

Suppose the wheel registers `my-engine/base` but omits `my_engine.py`. `pip check` finds no missing dependencies. `standard-asr list` finds the registered key. Neither tries to import the module. Now `show` fails with `FactoryLoadError`, and compliance reports `entrypoint_factory_unloadable`.

Run the [application smoke test](./adapt-an-asr-system.md#smoke-test) with `python -I check_plugin.py`. If it works only without `-I`, Python may be importing a file next to the script. Check `py-modules` in `pyproject.toml`, rebuild the wheel, and verify the installed copy again.

### Inspect the installed entry {#discovering-models-programmatically}

```python
from standard_asr import discover_models

registry = discover_models(strict=True)
spec = registry.spec("my-engine/base")
print(spec.declared_engine_id, spec.engine_id, spec.model_name)
print(registry.keys_by_engine(spec.engine_id))
print(spec.entry_point.value)
```

Use `parse_entrypoint_name` and `pep503_normalize` from `standard_asr.plugins.discovery` to check how the core parses a lookup key or normalizes an ID.

If your key is missing, check the active interpreter and the installed distribution. Malformed declarations normally produce a logged warning and discovery skips them. Strict discovery raises `EntrypointValidationError`.

For a duplicate model key, discovery warns and keeps the first by default. `on_conflict="replace"` keeps the last. Neither choice resolves an engine ID collision between distributions. The registry records the ID in `shadowed_engine_ids`, strict discovery fails, and compliance reports `engine_id_collision`. In tests, injected entry points without distribution metadata use the import target as the provider identity.

## What to ship with a plugin {#checklist-for-plugin-authors}

Give someone who has never seen your recognizer a short path from installation to one real transcript. For each preset, document the model key, supported languages, and whether it accepts recordings, live audio, or both. Give one command you tested with the wheel.

Explain what the user needs before running that command. Include supported Python and core versions, hardware and memory requirements, credentials, model files, and license terms. State where audio goes, when the engine uses the network, and which actions can incur charges. For a local engine, explain how to prepare the files and [test it offline](../app-developers/model-files.md#offline).

For example, the [batch tutorial](./batch.md) registers `my-engine/english`. Its American English recognizer runs on the CPU. The recognition files come with PocketSphinx, so transcription works without a separate download or account. Remove the entry point for `my-engine/base` before distributing a real plugin. That test preset always returns `hello`. The `English` class still inherits from `MyEngine`, so keep the base class if you use this design.

Follow your own instructions from a clean environment. Run [the plugin checks](./compliance.md) and test a recording through each mode you advertise. Use `check_transcription_result` for batch output and `check_event_sequence` for streaming output. The CLI runs neither check because it has no recording.
