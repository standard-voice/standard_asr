<!-- SPDX-FileCopyrightText: The Standard ASR Authors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Terminology

Contributors and AI agents must use these terms in code, messages, documentation, and project discussions. [STYLE.md](STYLE.md) covers how to write for each audience.

For example, the command `standard-asr transcribe faster-whisper/tiny speech.wav` selects a **model**, runs an **engine** supplied by a **plugin**, and prints the **transcript**. An application that calls `transcribe()` gets a **result** that also holds diagnostics and other data.

Some words have several approved meanings. Use only the senses listed here and make the intended one clear. Do not use a discouraged synonym for the concept it appears under. For example, “backend” is appropriate for an audio decoder.

## Spelling

Use American English in prose. Write “normalize”, “behavior”, “initialize”, “serialize”, “analyze”, “color”, “canceled”, “canceling”, and “modeling”. Keep identifiers verbatim, as in “The canceled task raises `CancelledError`.”

## Core terms

### Installing and choosing a recognizer

**Engine.** A recognizer that implements `StandardASR` and identifies itself with `properties.engine_id`. Use “engine class” for the class a caller inspects with `ModelRegistry.engine_class()`. Use “engine” or “engine instance” for the constructed object. An engine author can wrap an existing speech library, SDK, or service. Call it an engine only once it implements the protocol. Avoid “model”, “backend”, and “provider” for the engine.

**Plugin.** The pip-installable package that implements one or more engines and registers their models in the `standard_asr.models` entry point group. Use “distribution” when the packaging identity matters. Avoid “extension”, “driver”, and “module” for the package. Tests can inject entry points with `eps=` and no distribution. Such entries do not constitute an installed plugin.

**Model.** Choose among four meanings.

1. A preset that discovery lists under a model key such as `faster-whisper/large-v3`. The key has the form `engine_id/model_name`. An application selects the preset to create an engine.
2. A data model, usually a Pydantic class. Use “event data model” or “Pydantic model” where “model” alone could suggest a preset.
3. Part of the fixed expressions “trust model” and “threat model”.
4. The recognition system an engine wraps or an author builds, as in “map the parameters to the model's native arguments”.

Reserve “engine” for the class and instance. For the trained files, use “weights”, “model weights”, or “checkpoint”.

**Registry.** The `ModelRegistry` that `discover_models()` builds in memory. It holds the discovered presets. Avoid “catalog” and “index” for this object.

**Adapter.** The work of making a recognizer speak the protocol. Use the term for an integration task, an author's obligation, or a defect in the integration. Historically, an application might have needed its own adapter for each recognizer. Refer to a class, a method, or running state as belonging to the engine. The package is a plugin. Pydantic's `TypeAdapter` and references to that object, such as “the adapter below”, keep their own meaning.

**Provider.** The party or system on the other side of an integration. Use this in “provider params” (`provider_params`), “provider-native option”, “provider-native alias”, “provider formats”, and “provider storage URI”. Use the more specific engine, plugin, or distribution when discussing local software.

**Reference server.** The HTTP and WebSocket implementation available with the `server` extra. Another implementation can follow the same [wire specification](docs/content/specification/server-api.md). Say “FastAPI server” when a framework detail matters. Avoid `Web API server` and “web server” as names for the reference server.

### Files and setup

**Inference artifact.** Persistent material an engine manages for inference. Examples include weights, checkpoints, tokenizers, compiled graphs, and installed operating system assets. The term says nothing about where the process runs, network use, or billing. Use a specific name when possible. Avoid “model artifact” and “downloaded model”.

**Artifact status.** Read-only inspection and the resulting `ArtifactReport`. Inspection can examine local state. It cannot acquire artifacts, load weights, initialize an accelerator, or run inference. Avoid “cache status” and “download status”.

**Artifact state.** The observation for one `ArtifactRequirement`. For example, a tokenizer can be `missing`. Refer to the individual value as its state.

**Artifact readiness.** The combined verdict for a request, derived from the required items. With a required tokenizer missing, readiness is `unavailable`. Use “readiness” for the aggregate, “state” for one item, and “status” for the operation or report.

**Artifact acquisition.** Making an artifact persistently available without transcribing audio. The engine can copy, extract, convert, verify, run a native installer, or download. Reserve “download” for a network transfer. “Warm-up” and “preparation” refer to a separate operation.

**Pull.** The CLI command for explicit acquisition. `standard-asr pull --refresh` also resolves mutable sources again. Keep “prepare”, “warm up”, and “update” distinct from “pull”. See the [artifact lifecycle](docs/content/specification/artifact-lifecycle.md).

### Audio and requests

**Backend.** The library used for decoding or resampling audio, such as `wave`, `soundfile`, FFmpeg, SciPy, or the NumPy fallback. Avoid this word for a speech recognizer.

**Negotiation.** Matching the application's audio input to a form the engine accepts. [The rules](src/standard_asr/audio/negotiation.py) select a conversion deterministically. Call a match that needs no conversion a “passthrough”.

**Gating.** The standard layer checks request parameters against effective capabilities and applies the engine's policy. It can reject a parameter, drop it, or use a supported alternative. Use “parameter gating” for this step. Avoid “filtering”.

**Strict and best effort.** With `strict`, an unsupported request generally raises an exception. With `best_effort`, the standard layer can drop or truncate input or make an assumption, with a diagnostic. Keep two exceptions in mind.

- Passing `provider_params` of the wrong engine's type always raises.
- During automatic language detection, a mode without candidate language support ignores a nonempty list. The effective value is `None`, with one diagnostic, even in strict mode. See [LANG R3](https://standard-voice.github.io/standard_asr/docs/specification/language-selection/#lang-r3).

### Describing support

**Capability.** An ability the engine describes in the `Capabilities` tree. Use “feature” for something an application wants. Write “capability node” for the corresponding object in the tree. A capability node states `supported` or `mode`. It can have children, so avoid “leaf node”.

A node's **shape** determines how it reports support. The shapes are flag, bounded, and enum/mode. A node's **role** says what it is for. Avoid “archetype” for a shape and “kind” for a role.

- A `requestable` node corresponds to a field in `RuntimeParams`, such as `diarization`.
- A `trait` node describes a property, behavior, or promise that no standard request field selects, such as `streaming_input` or `batch.diarization.always_on`. Use “trait node” in place of “behavior node”.

Each standard capability node declares its role. A **constraints** submodel has role `constraints`. It holds the bounds of one requestable feature. For example, the capability dot-path `batch.guidance.phrase_hints` leads to a node whose `constraints.max_terms` limits the number of terms. Use “feature level” for the node's own `supported` flag. The constraints submodel does not count as a capability node.

A **container** groups nodes and has no role. Examples include the root, the mode domains `batch` and `streaming`, and `batch.language`.

**Declared capabilities** describe the class. **Effective capabilities** describe the configured instance. They must be a subset of the declaration. Compliance reports a violation as `effective_widens_declared`. Gating uses the effective set. See the [capability rules](docs/content/specification/capabilities.md).

### Live audio and events

**Session.** The object that manages a streaming transcription, `TranscriptionSession` for async use or `SyncSession` for synchronous use. A connection carries data. A stream is a sequence of events. Reserve “session” for the handle and its lifecycle.

**Streaming.** The mode for incremental input or output, and the subsystem in [`runtime/streaming.py`](src/standard_asr/runtime/streaming.py). The engine-wide flags `streaming_input` and `streaming_output` describe how audio and results can travel. Supporting either requires a `streaming` domain in the capability tree.

**Chunk.** A variable amount of input audio that the application passes to `send_audio()` or supplies through `feed()`. Use “chunk” for this unit.

**Frame.** Specify which of these three senses you mean.

1. A transport message, such as a WebSocket configuration frame or an audio frame.
2. Bare PCM in the streaming wire format set by `start_transcription(audio_format=...)`. The engine constrains PCM frames through `wire_encodings` and its sample rate properties.
3. One sample per channel when a container or codec API uses that unit. For example, a WAV header declares a number of frames.

**Stable text.** The beginning of the segment that a `partial` or `final` reports in `stable_text`. Ordinary revisions preserve it. A `closed` final can reformat it once. A `supersede` withdraws it with the segment. Avoid “frozen prefix”, “frozen text”, “stable prefix”, and “committed text”.

### Reading the result

**Transcript.** The recognized text in `result.text`. Use “result” for the whole object.

**Result.** A `TranscriptionResult` from `transcribe()` or `session.result()`, or a `ChannelResult` for one channel. Use “response” for the wire response, such as `TranscribeResponse`, which contains a result.

**Output.** Use this for a stream such as standard output, a capability such as `streaming_output`, or a rendering or decoding grid or buffer. Avoid “output” for the result object.

**Segment.** A part of the transcript represented by `Segment` in batch and streaming results. Its times can be unknown. A chunk is input audio.

**Word.** A unit represented by `Word` with start and end times. Use “token” only for an actual token.

### Reporting problems

**Diagnostic.** A structured, nonfatal report attached to a result or session. A `Diagnostic` has a level, code, and message. It can also name a parameter and give the supplied and effective values. It can describe a conversion, an assumption, a change in handling, or a protocol deviation. Avoid “warning”, “note”, and “notice” for the object. A warning is one possible level.

**Compliance.** The engine checks in [`compliance.py`](src/standard_asr/compliance.py). They report `ComplianceIssue` entries in a `ComplianceReport`. Say “check” for this step. Use “validation” for Pydantic inputs. Reserve `conformance` for cross-language wire conformance. The verb “conform” is appropriate when an implementation conforms to the specification.

**Failure terms.** Use only the following terms and their grammatical forms.

- **Fail loudly** or **fail-loud** means surfacing the problem as an exception or diagnostic.
- **Fail-fast** means rejecting a request before expensive work.
- **Fail-closed** means treating an absent, unknown, or unreadable declaration as unsupported or disabled. This is the default. Avoid `fail-safe`.
- **Fail-open** means treating an absent declaration as support. Use the term only for a bug or an explicitly documented exception.

## Two level scales (do not unify)

These are separate vocabularies. Update these two excerpts with their declarations.

- [`Diagnostic.level`](src/standard_asr/contract/results.py) accepts `"info"` and `"warning"`. A failed call can raise an exception. A streaming session can also report an `error` event. Neither is a diagnostic level.
- [`ComplianceIssue.level`](src/standard_asr/compliance.py) accepts `"error"` and `"warning"`. An error makes the report fail.

## Controlled code vocabularies (single source of truth)

Add or rename a member in the code that defines it. Paths below are relative to [`src/standard_asr/`](src/standard_asr/).

### Codes

- The standard `DIAG_*` constants live in `contract/results.py`, `contract/language.py`, `runtime/gating.py`, `audio/conversion.py`, and `runtime/streaming.py`. The streaming module also defines `DIAGNOSTICS_TRUNCATED_CODE`. Use `snake_case` and match the family. Most codes give the subject followed by a past-tense verb, such as `prompt_truncated`. The `lifecycle_*` and `supersede_*` families name the transition or replacement.
- `compliance.py` and `toolchain/cli.py` assign compliance codes, including CLI findings such as `unknown_model`. Use the same spelling convention. `check_event_sequence` shares the codes in `runtime/streaming.py`'s `CAPABILITY_DIAGNOSTIC_CODES` with the session.
- `contract/artifacts.py` defines `ARTIFACT_*` and `ARTIFACTS_*` for states, readiness, blockers, required actions, progress phases, and units.

### Enums and literal types

| Source | Names |
| --- | --- |
| `audio/input.py` | `InputKind` |
| `audio/negotiation.py` | `ConversionOp` |
| `audio/resampling.py` | `ResampleBackend` |
| `contract/capabilities.py` | `ModeName`, `CapabilityRole`, `WordTimestampGranularityName` |
| `contract/params.py` | `WordTimestampGranularity` |
| `renderers.py` | `UnrenderablePolicy` |
| `runtime/streaming.py` | `EventType` |
| `toolchain/doctor.py` | `Satisfiability` |

`runtime/gating.py` re-exports `ModeName` as `Mode`.

### Public names and exceptions

[`__init__.py`](src/standard_asr/__init__.py) lists application imports in `__all__`. [`engine.py`](src/standard_asr/engine.py) lists the engine author imports. `StandardASRError` and its subclasses live in `contract/exceptions.py`, with `UnsafeAudioUrlError` defined in `audio/negotiation.py`.
