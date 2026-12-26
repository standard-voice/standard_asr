---
title: HTTP API
description: List models, read declarations, submit audio, and interpret responses from the reference server.
---

# Reference server API {#server-specification-http--websocket-api}

The [reference server](./cli.md#standard-asr-serve) accepts one recording per HTTP request. Choose a key from [`GET /v1/models`](#32-get-v1models), then send a [file upload](#33-post-v1transcribe-multipart-form) or [Base64 audio](#34-post-v1transcribejson-json-body). To send audio as it arrives, use the [WebSocket protocol](./websocket.md).

This page, [server limits and error details](./server-safety.md), and the WebSocket protocol define the wire API. Implementation notes refer to the FastAPI server in `standard_asr.toolchain.server`, available with the `server` extra. Start it with `standard-asr serve` or `standard_asr.toolchain.server.run()`.

For complete clients, see [HTTP and WebSocket in JavaScript](../tools/javascript.md) or [upload a recording with curl](../tools/http.md#form).

## 1. Security and limits {#1-security--limits}

The server accepts unauthenticated requests, including requests to transcribe audio. Before allowing access beyond localhost, operators MUST use a reverse proxy with authentication and rate limiting. See [access requirements](./server-safety.md#access), [byte limits](./server-safety.md#byte-limits), and [operator logs](./server-safety.md#operator-logs).

### Wire version {#wire-version}

`/v1` identifies the message format. It supports **exactly the `0.2.x` engine protocol**. An engine declares that version in `properties.protocol_version`. The wire version and engine protocol version change independently.

Every wire revision must say which engine protocol generations it can represent. To add an incompatible generation under `/v1`, revise this declaration and specify how clients distinguish the generations. Without such a design, an incompatible generation requires a new wire version.

At the [protocol freeze](./protocol-version.md#version-freeze), the same release must update this declaration. If the wire representation stays the same, add `1.0.x` to the versions supported by `/v1`. If it changes, open a new wire version.

### Generating an HTTP client {#openapi}

FastAPI exposes `/docs` and `/openapi.json` by default. Use the version in the URL to select the wire format. The OpenAPI document's `info.version` comes from FastAPI's app settings. It does not identify the engine protocol, wire format, or installed package.

If `/openapi.json` returns 500 while `/v1/health` succeeds, see [API definition errors](../reference/server.md#openapi-error).

The generated description covers the HTTP routes. It omits the WebSocket exchange and some [error responses](#37-error--http-status-mapping). Its schema for `POST /v1/transcribe:json` allows any object in `options`. The server applies a second check against the [portable options](#portable-options). For example, a generated client may let you set `options` to `{"provider_params": {}}`. The server returns 422.

## 2. Audio and options {#2-audio-is-not-pre-decoded}

The server passes the upload to the engine without decoding the audio. The standard layer chooses a conversion using the engine's `accepted_input` declaration. A file in a form becomes `AudioBytes`. A string in a JSON body becomes `AudioBase64`.

For both inputs, the standard layer prefers `encoded_bytes`, then `array`. An engine that accepts only file paths, URLs, or storage URIs has no conversion path from these uploads. Such a model can appear in the list and still return HTTP 400 on transcription. See [AI R3](./audio-input.md#ai-r3).

An engine can require an exact sample rate. [AI R7.1](./audio-input.md#ai-r7-1) requires the standard layer to resample when the rate differs. The current Python implementation does this on the waveform path. When it passes encoded bytes through, it leaves the sample rate unchecked. For an engine that accepts bytes and requires a specific rate, prepare the recording at that rate before sending it.

### 2.1 Portable request options (D5) {#portable-options}

Both HTTP uploads and the WebSocket configuration accept the same `options` object. Omit it or use `null` for the engine's defaults. All fields are optional. Every field except `on_unsupported` also accepts `null`.

Read the model's [capabilities](#35-get-v1capabilitiesmodel) for the relevant mode. The paths below start inside `batch` for HTTP and `streaming` for WebSocket. For example, to let someone choose a language for a recording, check `batch.language.runtime_override.supported`.

| Field | JSON value | Capability within the mode |
| --- | --- | --- |
| `language` | A BCP-47 tag such as `"en"`, or `"auto"` | `language.runtime_override` |
| `candidate_languages` | An ordered array of tags for language detection | `language.candidate_languages` |
| `word_timestamps` | `"word"`, `"char"`, or `"segment"` | `word_timestamps` |
| `diarization` | `{}` to request speaker labels | `diarization` |
| `prompt` | A string giving the recognizer context | `guidance.prompt` |
| `phrase_hints` | An array of terms to favor | `guidance.phrase_hints` |
| `on_unsupported` | `"fail"` (default) or `"degrade_to_prompt"` | No capability |

For `word_timestamps`, check both `supported` and `granularities`. An engine that lists only `"segment"` cannot give a time for each word. [TR.3](./transcription-result.md#tr-3) reserves `"char"` for character timings. There is no separate character result format.

For `diarization`, omitting the field or setting it to `null` makes no request. An engine may label speakers anyway. Any key inside the marker object is invalid.

`WireRuntimeParams` rejects every other field. The server converts a valid object to `RuntimeParams`. For example, sending `provider_params`, even with a null value, fails with HTTP 422 or WebSocket `bad_request`. A client can read the [parameter schema](#36-get-v1params-schemamodel). Sending engine-specific parameters requires a typed object in the Python API. Validation against a discovered schema over the wire is deferred.

### 2.2 Which options take effect? {#effective-options}

An invalid value gives HTTP 422 or WebSocket `bad_request`. A valid option the engine cannot honor can give HTTP 422 or WebSocket `unsupported`. The engine can also proceed with a change. Check `result.diagnostics` on an upload and [diagnostics frames](./websocket.md#ws-4-1-2) on a stream.

#### Choosing a language {#language-options}

Suppose the model detects English and Spanish, and the operator has limited detection to English. With `"language": "auto"`, omitting `candidate_languages` or sending `null` keeps that limit. Sending `[]` clears it for this request. Sending `["es", "en"]` asks the model to consider Spanish first. A fixed language such as `"es"` makes the list irrelevant, but the server still rejects a malformed tag or `"auto"` in the list.

An engine that offers English as `"en"` can accept `"en-US"` as a more specific language choice. Detection candidates must match the detectable tags exactly after normalization. Ask the operator for both lists. The [model response](#32-get-v1models) omits them.

During automatic detection, a model without candidate support ignores a nonempty list and reports `candidate_languages_ignored` even in strict mode. If you rely on the restriction, check for that diagnostic before accepting the result. See [LANG R3](./language-selection.md#lang-r3) and [LANG R4](./language-selection.md#lang-r4).

#### Providing context {#guidance-options}

With `"phrase_hints": []` you clear the terms. An empty or whitespace-only term inside the array makes the request invalid. An empty `prompt` string still requests prompt support.

`on_unsupported` controls only the conversion of unsupported hints into a prompt. With `"fail"`, the standard layer skips this conversion. A strict engine rejects unsupported hints. In best-effort mode the engine can drop them and report `unsupported_parameter_ignored`.

With `"degrade_to_prompt"`, a model that accepts prompts can receive `["Acme"]` as `"Relevant terms: Acme."` instead. That wording comes from the Python implementation. The combined prompt must still fit the model's limit. Look for `guidance_degraded_to_prompt` if at least one full term survives, or `guidance_degrade_phrase_hints_dropped` if truncation removes them all. See the [guidance rules](./runtime-parameters.md#rt-3-3).

## 3. Endpoints {#3-rest-endpoints}

Success returns HTTP 200 and JSON. In a path, replace `{model}` with the complete key from `GET /v1/models`, including the slash. For example, `example/english` gives `/v1/metadata/example/english`. A default preset has a trailing slash, as in `example/`.

Encode each part of the key as a URL path component. Keep the slash between them. A literal `%` in a preset name is part of its name. For example, `example/v%31` needs the path `/v1/metadata/example/v%2531`. Sending `v%31` in a URL would select `v1`. This rule also applies to [WebSocket URLs](./websocket.md). In form and JSON bodies, send the original key.

The four per-model GET requests load the selected engine class and check its protocol version without constructing the engine. The responses describe declarations. They cannot tell you which credentials the operator supplied, which files are present, or which features an instance enables.

### 3.1 `GET /v1/health` {#31-get-v1health}

Returns `{"status":"ok"}`. A healthy process can have no models or a broken plugin.

### 3.2 `GET /v1/models` {#32-get-v1models}

Returns an array of `ModelInfo` records sorted by key. An empty registry yields `[]`.

```json
[
  {"key": "example/", "engine_id": "example", "model_name": ""},
  {"key": "example/english", "engine_id": "example", "model_name": "english"}
]
```

The server reads installed entry point names without importing the plugins or checking their protocol versions. The Python server selects a registry once when creating the app. Restart it after installing a plugin.

To build a model picker, use `key` in the per-model paths below. Ask for [capabilities](#35-get-v1capabilitiesmodel) to decide which options to show and [metadata](#321-get-v1metadatamodel) to see which file operations the plugin declares.

There are no standard response fields for `selectable_languages` or accepted audio formats. A model can accept a language option without accepting a particular language. For a language menu or a microphone setup, get these details from the operator. There is no endpoint to check file status or start an explicit download. A transcription request can still trigger a download when the plugin and [download policy](./download-policy.md) allow it.

### 3.2.1 `GET /v1/metadata/{model}` {#321-get-v1metadatamodel}

Returns `DeclaredEngineMetadata.to_protocol_dict()`. Its [artifact declaration](./artifact-lifecycle.md#ar-section-3-2) says whether the engine uses separately managed files, whether it supports explicit acquisition, and whether it may acquire files during inference. For example, this model needs the operator to supply files.

```json
{
  "artifacts": {
    "applicable": true,
    "supports_explicit_acquisition": false,
    "may_acquire_during_inference": false
  }
}
```

A missing or invalid declaration gives 500. The server must never substitute `NO_ARTIFACT_LIFECYCLE` for a model whose protocol it cannot interpret.

### 3.3 `POST /v1/transcribe` (multipart form) {#33-post-v1transcribe-multipart-form}

Send a `multipart/form-data` body with a `model` text field and a `file` part containing the encoded audio. The optional `options` field is text containing the JSON object in [§2.1](#portable-options). For example, use `{"language":"en"}` only if the engine allows a language override.

Malformed JSON in that field gives 400. Valid JSON with invalid options gives 422. The Python server treats an empty field or the text `null` like an omitted field. It ignores unrecognized form fields. Check the spelling of `options` carefully. A misspelled key *inside* that object always fails validation.

### 3.4 `POST /v1/transcribe:json` (JSON body) {#34-post-v1transcribejson-json-body}

Send `application/json` with two required strings, `model` and `audio`, and optional `options`. This example contains a WAV file with one millisecond of silence. Replace the key and recording to get speech.

```json
{
  "model": "example/english",
  "audio": "UklGRkQAAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YSAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA==",
  "options": null
}
```

Use standard Base64 without line breaks or a data URI such as `data:audio/wav;base64,` followed by the same payload. Python accepts any case for `data:` and requires the literal marker `;base64,`. Invalid Base64 or a missing marker gives 400 during audio processing.

Malformed request JSON, unknown top-level fields, and invalid options give 422. The server validates the request and options before looking up the model. It processes the audio after constructing the engine.

### Reading either transcription response {#transcription-response}

Both POST endpoints construct the engine with `registry.create(model)` and call `transcribe`. The server supplies no configuration arguments. Each successful `TranscribeResponse` contains the submitted `model` string and the finalized `result`. Even when the registry accepts an alias, the response retains the key as submitted.

For a spoken direction, an engine that reports only text might return this response.

```json
{
  "model": "example/english",
  "result": {
    "text": "go forward ten meters",
    "detected_language": null,
    "language_confidence": null,
    "duration": null,
    "segments": null,
    "words": null,
    "channels": null,
    "diagnostics": [],
    "extra": {}
  }
}
```

Read `result.diagnostics` even on success. A warning can explain why a requested setting changed. See [JSON results and events](./wire-values.md#result) for a response with timing and speaker labels. [TR.1](./transcription-result.md#tr-1) defines the result fields.

In each segment, `start` and `end` are seconds or `null`. Both can be unknown. A start alone is valid. An end without a start is invalid. Use these fields directly. No key in `Segment.extra` has a reserved timing meaning. See [TR.2](./transcription-result.md#tr-2).

### 3.5 `GET /v1/capabilities/{model}` {#35-get-v1capabilitiesmodel}

Returns the class's declared capability tree from `Capabilities.to_protocol_dict()`. Use the [capability rules in C R6](./capabilities.md#c-r6) to read it.

For example, to offer a speaker-label option for uploads, look for `batch.diarization`. Its `role` must be `"requestable"` and `supported` must be true. A child such as `always_on` has role `"trait"`. It describes behavior and has no corresponding request field. A `constraints` object gives limits such as `guidance.phrase_hints.constraints.max_terms`, the maximum number of terms a client can supply.

- A flag or bounded feature supplies its own `supported` value. A node with a `mode` derives false for `"none"` and `"unsupported"` and true for other modes.
- A present standard group such as `batch.language` has `supported: true` and no role, even if none of its children is supported. An absent mode such as `streaming` is `null`. The root has neither field.
- Every standard capability node has a role. Constraints have `role: "constraints"` and no `supported`. An experimental `x_*` node has a role only if the vendor specifies one.

A model with no declared capabilities gives 404. An engine instance can narrow its declaration, so a request can still fail after this check.

### 3.6 `GET /v1/params-schema/{model}` {#36-get-v1params-schemamodel}

Returns the JSON Schema of the engine's `provider_params_type` or `{}` if none is declared. A settings editor can use it to prepare [Python requests](./runtime-parameters.md#rt-3-2). Neither HTTP nor WebSocket accepts this parameter.

### 3.6.1 `GET /v1/config-schema/{model}` {#361-get-v1config-schemamodel}

Returns the JSON Schema of the engine's `config_type` or `{}` if none is declared. The schema can include declared defaults. It never reports the configuration of a running instance. Treat fields with `format: password` and `writeOnly: true` as secrets.

As described in [G.3.1](../goals.md#g-3-1), an operator can build a form from this schema before constructing an engine that requires credentials. The operator's process consumes the settings, for example with `registry.create(key, **values)`. The reference server has no endpoint for submitting them.

### 3.7 Error responses {#37-error--http-status-mapping}

For the two transcription endpoints, read the status first, then the JSON `detail` field. The order of checks matters. Invalid options can give 422 even when the model key is also unknown.

| Status | Cause |
| --- | --- |
| 400 | Invalid `Content-Length`, malformed JSON in a form's `options` field, or `AudioProcessingError` during transcription |
| 404 | An invalid or unknown model key (`EntrypointValidationError`) |
| 413 | The declared or received HTTP body exceeds the [limit](./server-safety.md#http-limits) |
| 422 | Request validation fails or the engine rejects a requested feature during transcription |
| 500 | A registered plugin fails to load, the engine violates its contract, or the server encounters another unexpected fault |
| 503 | The server lacks required configuration or cannot provide required inference artifacts |

A missing model can give the submitted or normalized key and a list of available models. A plugin that fails to load (`FactoryLoadError`) gives 500 even if the caller found its key in `GET /v1/models`.

#### The two 422 responses {#validation-responses}

When Pydantic rejects client input, `detail` is an array. Each entry has an error type, a location, and a message. This example rejects a Python-only parameter.

```json
{
  "detail": [
    {
      "type": "extra_forbidden",
      "loc": ["options", "provider_params"],
      "msg": "Extra inputs are not permitted"
    }
  ]
}
```

FastAPI locations in a `RequestValidationError` typically start with `"body"`. For example, an array where the JSON body requires an `options` object gives `["body", "options"]`. Validation of the portable fields happens separately. Those errors always start with `"options"` on both endpoints. The same [redaction rules](./server-safety.md#validation-errors) apply to both.

When the engine raises `UnsupportedFeatureError` during transcription, `detail` is a string written for the caller. For example, a strict engine may reject a language it cannot select or a request for speaker labels.

```json
{
  "detail": "Parameter 'diarization' is not supported in batch mode (capability 'batch.diarization' not supported)."
}
```

#### Server faults and availability {#server-faults}

The caller controls the key, audio, and portable options. Construction gets no client-supplied settings. Apply the following rules at construction and during transcription, including checks deferred until the first call.

- `ConfigurationRequiredError` gives 503. The operator needs to supply a setting. `ArtifactUnavailableError` and `ArtifactAcquisitionError` also give 503. Return a stable generic message. Withhold field names, reports, paths, actions, source URLs, and native errors.
- Other construction failures give 500. A failure inside the engine from `ConfigError`, `EngineContractError`, `InvalidProviderParamError`, or Pydantic `ValidationError` also gives 500. A client cannot fix a missing `default_language` declaration or pass an invalid engine-specific parameter through this API.
- Unexpected failures, including a result the server cannot serialize as JSON, give 500. The server logs details under the [operator rules](./server-safety.md#operator-logs). The response uses a stable generic message such as `Internal transcription error. See server logs for details.` The construction stage uses `Internal model construction error. See server logs for details.`

#### Failures while reading a declaration {#metadata-faults}

All four per-model GET endpoints MUST protect the entire operation in one error handler. Start at resolution of the model key. Loading a plugin, checking the class, reading a descriptor, and generating a protocol document or JSON Schema can all execute plugin code. The handler MUST finish checking the JSON representation, including rejecting infinities and NaN, before returning the response.

An invalid or unknown key gives 404. Preserve deliberate endpoint responses such as the 404 for missing capabilities. For all other exceptions, log the failure under the operator rules and send a generic 500. This includes a protocol version that is too old or too new. In Python, catch `Exception` and let exceptions such as `KeyboardInterrupt` pass through.

The current Python handler also passes through FastAPI `HTTPException` raised by a plugin during projection. Plugin authors should use Standard ASR exceptions and keep internal details out of HTTP responses.

## 4. WebSocket endpoint {#websocket}

See the [WebSocket protocol](./websocket.md) for incremental input, event delivery, diagnostics, and error frames.
