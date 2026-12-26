---
title: Troubleshooting
description: Find out why a model failed to load, a recording failed, or the transcript lacks a feature you requested.
---

# Troubleshoot a transcription {#errors--diagnostics}

If you got a result, [read its diagnostics](#diagnostics-non-fatal) first. An empty transcript can mean the engine found no speech. Play the recording and check the input device, channel, and sample rate. For live audio, also check [how the session ended](#stream-failure).

If a call raised an exception, start with the operation that failed.

## The model is missing or fails to load {#when-each-exception-fires}

Run `standard-asr list` from the [environment running your application](../installation.md#verify). If the key is missing, check the plugin installation and any discovery warnings. Use the full key, including the slash.

- `EntrypointValidationError` can mean an unknown key. During strict discovery it can also mean a malformed declaration or two packages claiming one engine ID.
- `FactoryLoadError` means Python could not load the plugin or resolve its entry point as required. Run `standard-asr show` followed by the failing key. Run [`standard-asr doctor`](../specification/cli.md#standard-asr-doctor) to check for dependency conflicts.
- `ProtocolCompatibilityError` means the core cannot use the plugin's declared protocol or a feature needs a newer version. Check `error.protocol_version` and the [version requirements](../specification/protocol-version.md). A model can appear in the list before this check runs.

`EntrypointValidationError` and `FactoryLoadError` both inherit from `DiscoveryError`. If you get `EngineContractError`, the plugin broke the interface. For example, its synchronous method returned a coroutine. Report the operation, model key, and package versions to the plugin author. Remove credentials and private data from the report.

## The engine needs a setting or a file {#setup}

Catch `ConfigurationRequiredError` before its parent `ConfigError`. The first means required configuration is missing. Supply the missing setting, such as a credential, when you create the engine or through the plugin's documented environment variable. Other configuration errors can mean a value is invalid. If `error.param` names a field, compare it with the [configuration schema](./discover-and-use.md#inspect-declarations).

Some engines check credentials only on the first request. On the reference server the operator supplies credentials. Sending them in a transcription request cannot fix the deployment.

If the problem concerns model files, [check the report](./model-files.md#inspect) before retrying.

- `ArtifactStatusError` means the engine could not inspect the files. Check access to the cache. A successful inspection can also report `unknown`.
- `ArtifactUnavailableError` means the engine lacks something required for inference. Read `error.reason` and `error.report`.
- `ArtifactAcquisitionError` means acquisition was blocked or failed. Look for `required_actions`, a possible `report`, and any suggested delay in `retriable_after`. Some files may already be ready.
- `ArtifactProgressCallbackError` means the operation succeeded but your progress callback failed. Use `error.report` and fix the callback.

## The engine rejects an option {#structured-error-context}

When you catch `UnsupportedFeatureError`, check `error.param` and `error.mode`. A model may support an option only for recordings or limit the values it accepts. Asking for an unsupported way to stream audio or an unsupported wire format fails even with `strict=False`.

This example needs speaker labels. The plugin from the [first transcription](../quickstart.md) does not support this option, so the application explains why it cannot continue. Other failures still reach the caller.

```python
from standard_asr import DIARIZE, RuntimeParams, UnsupportedFeatureError, discover_models

key = "faster-whisper/tiny"
registry = discover_models()
engine = registry.create(key, device="cpu", strict=True)
request = RuntimeParams(diarization=DIARIZE)

try:
    labeled = engine.transcribe("speech.wav", request)
except UnsupportedFeatureError as error:
    if error.param != "diarization" or error.mode != "batch":
        raise
    print("Choose a model that can identify speakers in recordings.")
else:
    print(labeled.text)
```

If you see `InvalidProviderParamError` after switching engines, remove the previous plugin's `provider_params` or construct the new plugin's type. Changing `strict` has no effect on this error. See [request options](./request-options.md).

## The audio decoder failed {#audio}

`AudioProcessingError` covers input, size, and conversion failures. Check that the file is readable, contains audio, and fits the [input limits](./audio.md#local-files). For a waveform, supply the actual sample rate. The more specific errors give you a place to start.

- `IncompatibleAudioInputError` reports the supplied kind in `provided` and what the engine accepts in `accepted`. For example, an engine that accepts only arrays cannot fetch a URL.
- `UnsafeAudioUrlError` is a subtype of that error. Check the HTTPS address and whether the host resolves to a public address. Keep the [URL checks](./audio.md#remote-audio) in place for user input. The error can contain the full URL, including a signature.
- `FFmpegNotFoundError` or `FFprobeNotFoundError` means the decoder needs an external program. Install the missing tool and check `PATH` in the process running your application. See [audio dependencies](../installation.md#audio-extra).

### A WAV file ends early {#short-wav}

An empty file or an incomplete header can raise `EOFError` in Python's WAV reader. If the header is intact but the file ends early, the reader can return just the samples it found. Even a successful transcription can then omit the end of the recording.

When you know the expected duration, [decode the file at its original rate](../reference/audio.md#decode_audio) and compare `len(samples) / rate` with that duration. If the file is short, get a complete copy before retrying.

## The engine failed during transcription {#inference}

A batch engine reports inference or service failures as `TranscriptionError`. This can also happen if the engine builds an invalid result or session. Inspect `error.retriable`. A value of `True` suggests a retry might work. Check whether repeating the job could incur a second charge. `None` means the engine gave no advice. Avoid retrying automatically in that case.

## The stream stopped or lost audio {#stream-failure}

An error before the session opens can raise an exception. Once the session is running, read the events. An `error` event with `recoverable=True` means you can keep reading. For `content_lost`, mark a gap in the transcript. A nonrecoverable error ends the session. See [stream error codes](../specification/streaming-sessions.md#st-6-2).

`StreamClosedError` can mean you sent audio after the end of input or after a terminal event. Stop sending. `InvalidSessionUseError` means a calling sequence is invalid. Choose either `feed()` or manual input, call `feed()` at most once, and use one event reader. The [synchronous bridge](./session-control.md#synchronous-bridge) can also raise a built-in `TimeoutError`.

## Subtitles are missing or differ from the text {#subtitle-errors}

`SubtitleRenderingError` gives you the `unrenderable` count and the `total` number of segments with visible text. Check for missing times or a span shorter than the output can represent. If rendering succeeded, check for empty segments and `text_segments_mismatch`. See [subtitle export](./results.md#subtitles).

## An option had no effect {#diagnostics-non-fatal}

If you can use the transcript without speaker labels, create an engine with `strict=False`. With the variables from the [strict example](#structured-error-context), the same request now succeeds on this model when the audio and weights are available.

```python
optional = registry.create(key, device="cpu", strict=False)
result = optional.transcribe("speech.wav", request)

for notice in result.diagnostics:
    if notice.code == "unsupported_parameter_ignored" and notice.param == "diarization":
        print("The transcript has no speaker labels.")
    else:
        print(notice.level, notice.code)
```

Branch on `code`. For example, `prompt_truncated` means the engine received a shorter prompt. `audio_conversion` records an audio conversion. The wording of `message` can change. Review `provided` and `effective` locally to compare values. They may contain private input.

In a live session, check `session.diagnostics()` for changes to the request, reports from the engine, and problems in the event sequence. Check `session.result().diagnostics` for problems assembling the result. Handle `error` events separately.

## Decide what to catch {#exception-hierarchy}

Catch specific exceptions first, then `StandardASRError` for the remaining library errors. Subclasses of `StructuredError` have optional `param`, `hint`, and `details` fields. A wrapped configuration error can include validation details. Avoid logging whole exceptions, chained causes, or raw form values.

### Failures outside the library hierarchy {#what-standardasrerror-does-not-catch}

Constructing `RuntimeParams(language="english")` or `RuntimeParams(candidate_languages=["auto"])` raises Pydantic's `ValidationError` before the engine receives anything. Catch it around the constructor to show a form error.

`ValidationError` is a `ValueError`. Passing both `audio` and `audio_format` to `start_transcription()` also raises `ValueError`. Several library errors, including `ConfigError`, inherit from both `StandardASRError` and `ValueError`, so a broad `except ValueError` can mask their meaning. A wrong input type can raise `TypeError`. Fix the calling code.

### Look up a specific failure {#further-reading}

See [Python exceptions](../reference/exceptions.md), [command exit codes](../specification/cli.md#exit-codes), and [HTTP errors](../specification/server-api.md#37-error--http-status-mapping).
