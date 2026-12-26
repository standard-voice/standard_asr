---
title: Choose and switch models
description: List installed presets, inspect an engine before loading it, and check which features an instance supports.
---

# Choose and switch models {#discover-and-use-an-engine-app-developers}

Suppose your application lets someone pick a recognizer for a recording. You can list the choices without importing any plugins. Load the plugin they select, check its settings, then create an engine for that selection.

The examples build on one another and use the plugin from the [first transcription](../quickstart.md). To see how a new plugin changes the available choices, [run a complete model picker](../two-engines.md#picker).

## List installed models {#1-discover-installed-engines}

```python
from standard_asr import discover_models

registry = discover_models()
for key in registry.names():
    spec = registry.spec(key)
    print(key, spec.engine_id, spec.model_name)
```

A model key such as `faster-whisper/tiny` selects a preset. Use the whole key as the value in your picker. Display the engine ID and preset name separately if you want to group choices by engine. The default preset, when present, has an empty name and a key like `example/`.

`registry.names()` returns a sorted list. `registry.keys_by_engine("faster-whisper")` limits the list to one engine. Run `discover_models()` again to refresh the [registry](../reference/discovery.md) after an installation. An empty list means discovery found no valid entries in this environment. [Check your Python environment](../installation.md#verify) if you expected to find one.

By default, discovery warns about malformed entries and skips them. For a duplicate key, it warns and keeps the first entry. Do not rely on that order. If `registry.shadowed_engine_ids` contains the engine ID you want, resolve the conflicting installations before using it. Use `discover_models(strict=True)` to reject malformed entries and engine IDs claimed by multiple distributions. See the [naming rules](../engine-authors/plugin-entry-points.md#naming-rules).

## Inspect a model before asking for settings {#inspect-declarations}

```python
from standard_asr import require_engine_protocol

key = "faster-whisper/tiny"
engine_class = registry.engine_class(key)
properties = require_engine_protocol(engine_class)
declared = engine_class.declared_capabilities

print(properties.selectable_languages)
print(declared.supports("batch"))
print(declared.can_request("batch.word_timestamps"))

schema = registry.config_schema(key)
if schema is not None:
    print(sorted(schema.get("properties", {})))
```

`engine_class()` imports the plugin and resolves the class. Before interpreting the class's declarations, call `require_engine_protocol()`. It returns the checked properties or raises an error such as `ProtocolCompatibilityError`. Listing the key alone cannot detect an incompatible plugin.

`config_schema()` checks compatibility itself. It returns JSON Schema or `None` when the engine declares no configuration type. You can [build a settings form](./settings.md) before creating an engine that requires credentials. Treat `writeOnly` password fields as secrets. Never log the form values.

## Create the selected engine {#2-create-an-engine}

```python
engine = registry.create(key, device="cpu")
```

This plugin accepts `device`. Check the next plugin's schema before reusing that setting. Configuration belongs to the instance. Keep that instance for subsequent recordings with the same settings. Create another when the user changes the model or its configuration.

`registry.create()` checks the engine's protocol version. If an application accepts an engine directly, for example through dependency injection, call `require_engine_protocol(engine)` before using it. See the [version checks](../specification/protocol-version.md#version-create).

Construction does not load the weights. [Check the files](./model-files.md) before starting a job if a download would be disruptive.

## Check what this instance can do {#5-check-capabilities-before-relying-on-a-feature}

The class describes the most the engine can offer. An instance can support less. For example, a plugin might provide speaker labels only with a particular configuration. To enable a control, check that the feature takes a request and that the selected instance supports it.

```python
path = "batch.diarization"
offer_speaker_labels = declared.can_request(path) and engine.supports(path)
print("Offer speaker labels:", offer_speaker_labels)
print("Accepts live audio:", engine.supports("streaming_input"))
```

Use the full path. Support for `batch.guidance` tells you the group exists. Check `batch.guidance.prompt` to decide whether to offer a prompt. A missing path returns false. If a query surprises you, check the spelling against the [capability paths](../specification/capabilities.md#requestable-paths).

For a choice with several values, check [which values this instance accepts](./request-options.md#timestamps) too. For example, a model may support both word and segment times. If you configure it without the word aligner, `engine.supports("batch.word_timestamps")` can still be true because segment times remain available.

`declared.role_at(path)` explains what the path means.

- A `requestable` feature maps to a request option. It can still have limits. For [timestamps](./request-options.md#timestamps), check whether the engine can time words, segments, or characters.
- A `trait` such as `streaming.re_segments` describes what the engine might do. If it can replace earlier segments, the display must handle replacements. There is no request switch for that behavior.
- A `constraints` object describes bounds, such as how many phrase hints you can send. Groups and missing paths have no role.

An experimental `x_*` feature can omit the role. If the engine marks it as requestable, follow that plugin's instructions for [engine-specific parameters](./request-options.md#provider-options).

## Switch without reusing the previous settings {#switch}

Pass the new key where you make the engine. Keep the code that consumes the result. This example accepts either a different preset or a different engine.

```python
from typing import Any

from standard_asr import AudioPath, TranscriptionResult, finalize_result
from standard_asr.audio.negotiation import can_accept


def transcribe_file(model_key: str, filename: str, **settings: Any) -> TranscriptionResult:
    selected = registry.create(model_key, **settings)
    if not selected.supports("batch"):
        raise ValueError(f"{model_key} cannot transcribe in batch mode.")
    audio = AudioPath(filename)
    if not can_accept(audio, selected.properties.accepted_input):
        raise ValueError(f"{model_key} cannot accept a local file.")
    return finalize_result(selected.transcribe(audio))


result = transcribe_file(key, "speech.wav", device="cpu")
print(result.text)
```

To try `faster-whisper/base`, [check its files](./model-files.md) first and pass that key to `transcribe_file`. It has its own weights. A different engine may need credentials or send audio to a remote service. Check those requirements before switching, especially for private recordings.

`can_accept()` checks for a conversion path. It cannot tell whether a file exists or a decoder understands its contents. See [audio inputs](./audio.md) for other ways to supply audio. `finalize_result()` checks the result even when the engine implements the protocol directly. Read [results and subtitles](./results.md) for what to do with diagnostics.
