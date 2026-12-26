---
title: Project goals
description: What an application can rely on, what an engine author supplies, and which parts of Standard ASR are still planned.
---

# Project goals {#project-goals}

We want to make it practical to [choose a different recognizer without changing applications](./mission.md). These goals describe what that takes. The links point to what you can use in the development version. The [roadmap](https://github.com/standard-voice/standard_asr/issues/27) tracks work that remains.

## G.1 Use one interface across engines {#g1-establish-a-universal-interface}

### G.1.1 Make the same calls {#g-1-1}

Keep the core small enough to use without a particular model or inference framework. Python applications use [`StandardASR.transcribe()`](./reference/interface.md#StandardASR.transcribe) for a recording or [`transcribe_async()`](./reference/interface.md#StandardASR.transcribe_async) to await the result. For live audio, check streaming support before calling [`start_transcription()`](./reference/interface.md#StandardASR.start_transcription). Even a batch engine exposes that method.

### G.1.2 Adapt the audio and keep the same result type {#g-1-2}

An application supplies an [audio input](./app-developers/audio.md). The library identifies the `AudioInput` variant, chooses a conversion by rule, reports losses in diagnostics, and fails if it has no conversion path. The [`TranscriptionResult` schema](./app-developers/results.md) stays the same when you change engines or options. Some fields may be empty or unavailable.

### G.1.3 Let applications inspect an engine {#g-1-3}

An [engine class](./engine-authors/adapt-an-asr-system.md#minimal-batch-engine) declares its identity and audio requirements in `properties`. Its `declared_capabilities` describe the features it offers. Its `declared_metadata` describes operational requirements such as whether it manages model files. Its `config_type` tells the application how to ask for settings when the engine needs them.

### G.1.4 Make optional features predictable {#g-1-4}

Use common [request options](./app-developers/request-options.md) and result fields for features such as word times, speaker labels, and phrase hints. Check [`supports()`](./app-developers/discover-and-use.md#5-check-capabilities-before-relying-on-a-feature) on the selected instance before offering a feature. An absent declaration gives a negative answer.

### G.1.5 Give live updates a shared meaning {#g-1-5}

One caption display should work whether the engine adds words, revises a guess, or splits a sentence it already sent. The [streaming protocol](./specification/streaming.md) defines `partial`, `final`, `supersede`, `progress`, `done`, and `error`. It specifies what can still change at each step. [Replay a correction](./app-developers/caption-updates.md) to see why a final segment can still disappear.

## G.2 Give plugin authors tools they can use immediately {#g2-provide-a-developer-toolkit}

### G.2.1 Check a plugin with one command {#g-2-1}

Run `standard-asr compliance run` to check declarations and exercise parts of the implementation. [See what a pass means](./engine-authors/compliance.md). You still need to test recognition with real audio on the devices you support.

### G.2.2 Use a plugin outside your application {#g-2-2}

The [CLI](./tools/command-line.md) lists models and transcribes files. The FastAPI reference server accepts [HTTP](./tools/http.md) and [WebSocket](./tools/websocket.md) requests. To check whether two installed plugins can share a NumPy version, [read a `standard-asr doctor` report](./installation.md#conflicts).

### G.2.3 Provide a starter project {#g-2-3}

A starter template is planned. Today you can [build a working test plugin](./engine-authors/adapt-an-asr-system.md) by copying two files or [install the PocketSphinx example](./two-engines.md#english) to see a working recognizer.

## G.3 Discover plugins without application configuration {#g3-zero-config-operation}

### G.3.1 Generate forms from the engine's declarations {#g-3-1}

An engine should describe its settings and request options with Pydantic models. Applications can [build a form from JSON Schema](./app-developers/settings.md) before constructing the engine. The plugin must [mark secrets](./engine-authors/configuration.md#credentials) so a form can hide them. The application still has to collect credentials and decide how to store them.

### G.3.2 Find newly installed models {#g-3-2}

[`discover_models()`](./reference/discovery.md) reads the entry points of installed packages. A plugin can add a model to the list without an edit to the application. The engine may still require [model files](./app-developers/model-files.md), particular hardware, or an account.

## G.4 Let authors ship plugins independently {#g4-extensible-plugin-ecosystem}

### G.4.1 Separate the core from each recognizer {#g-4-1}

The core depends directly on NumPy and Pydantic. Each plugin has its own distribution, dependencies, release schedule, and license. [Check the plugin and the model terms](./choose-a-plugin.md) before you use or redistribute them.

### G.4.2 Keep one plugin's requirements from affecting another {#g-4-2}

Separate packages let you install only the engines you need. Plugins in one environment still share dependencies. If two plugins need [incompatible versions](./specification/dependencies.md#dep-4), the operator can run them in separate environments and processes. Each must still work with the core in its own environment. Check the license terms for each deployment.

### G.4.3 Help people find a compatible plugin {#g-4-3}

A public directory of plugins, their capabilities, compliance results, and licenses is planned. For now, check the [installation guide](./installation.md#install-an-engine-plugin) and the plugin author's documentation. Discovery only lists packages you have installed.

## G.5 Support applications in other languages {#g5-cross-language-wire-protocol}

### G.5.1 Version the wire protocol independently {#g-5-1}

The [HTTP](./specification/server-api.md) and [WebSocket](./specification/websocket.md) specifications define the messages. The Python server implements them. [Try both from JavaScript](./tools/javascript.md).

The [wire version](./specification/server-api.md#wire-version) `/v1` supports engine protocol `0.2.x`. The two versions can change independently. Today this project publishes the wire specification with the documentation. The release workflow packages only the Python library. The [roadmap](https://github.com/standard-voice/standard_asr/issues/27) calls for a formal OpenAPI contract.

### G.5.2 Keep the two interfaces in step {#g-5-2}

A change to either interface must have a corresponding expression in the other. The two share a capability model, declared metadata, the result schema, and the meaning of events. When a client [lists models](./specification/server-api.md#32-get-v1models), the server can respond without importing any plugins. It loads a plugin when the client asks for a particular model's metadata.

The transports differ. Network clients can send [portable request options](./specification/server-api.md#portable-options). HTTP returns a result. A WebSocket client receives events and diagnostics and [assembles the transcript](./specification/websocket.md) itself.
