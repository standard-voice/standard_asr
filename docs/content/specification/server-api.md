---
title: Server API
---

# Server specification (HTTP / WebSocket API)

Standard ASR ships an optional FastAPI server (`standard-asr[server]`) that exposes any discovered, compliant engine over HTTP, plus a WebSocket endpoint for incremental streaming. This document is the authoritative contract for that server; the implementation in `standard_asr.toolchain.server` conforms to it (any divergence is a bug in the implementation, not the spec).

Launch with `standard-asr serve` or `standard_asr.toolchain.server.run(...)`.

## 1. Security & limits

- **No per-endpoint authentication.** The server targets localhost / trusted-LAN use. Transcription is CPU/GPU-expensive and there is no quota or rate limiting. Before exposing beyond localhost, operators **MUST** front the server with a reverse proxy providing authentication and rate limiting.
- The declared-metadata, capability, and schema endpoints are deliberately readable without authentication. They expose declarations, not configured values or artifact status.
- **Validation errors never echo request input VALUES.** Every REST **422** that originates from a pydantic validation failure of the CLIENT's own request material — the global `RequestValidationError` handler **and** the standalone-`ValidationError` path for the `options` build — returns the **same** structured body and strips the offending `input` value (which FastAPI / pydantic echo by default) and **redacts credential-looking fields** (`api_key`, `token`, `secret`, `password`, `authorization`, …). This prevents a mis-placed secret (for example, an API key put in the JSON body or `options`) from being reflected back into the client, an intermediary proxy, or a copied bug report. **`loc` carries caller text too** — a rejected `extra_forbidden` key, a `dict[str, T]` field's mapping key, a non-string key's `repr` — so every component is filtered: one shaped like a field name (an identifier-ish token of ≤ 32 chars) or a pydantic structural marker (`[key]`) survives; anything longer or non-identifier-shaped — the structural signature of pasted credential MATERIAL (real key formats run 40+ characters or carry base64 padding) — becomes `[redacted-key]`. Naming a surviving key is deliberate DX on the **caller** surface (this 422 body, the WS `bad_request` message, CLI stderr): it points at a typo (`"optinos"`) or a mis-placed credential FIELD (`"api_key"`, whose name is not the secret; the value is stripped), and the sender already has whatever they sent. **Operator** surfaces (server/CI logs, compliance reports, `ConfigError` text) drop a rejected unknown key entirely even when it is field-name-shaped: the operator did not send it, cannot act on it, and those are the sinks IC.3 names. The body is

  ```json
  { "detail": [ { "type": "...", "loc": [ ... ], "msg": "..." }, ... ] }
  ```

  The safe structured fields (`type`, `loc`, `msg`) are preserved so the caller can still fix the request (and branch on the machine-readable `type`, for example, `extra_forbidden` for a rejected `provider_params` key). A standalone error's `loc` is anchored under the request field it came from (`["options", ...]` for the wire options). Keeping **one body shape per validation 422** means a cross-language client parses a single structure rather than discriminating string-vs-list per code. (A pydantic `ValidationError` from ENGINE construction or engine-side re-validation is **not** a 422 at all — the client cannot cause it, so §3.7 maps it to a scrubbed 500.)

  > A 422 that instead carries an engine-/standard-**authored** semantic message (`UnsupportedFeatureError` — the only caller-fixable semantic rejection; see §3.7, where `ConfigError` / `InvalidProviderParamError` map to a scrubbed 500 because no wire request can cause them) has no pydantic `loc`/`type` to expose and returns the string form `{ "detail": "<authored message>" }`. These messages are written for the caller (never a raw `input` echo). The two 422 forms are disjoint by cause: **pydantic validation → list**, **authored semantic error → string**.
- **Request-body cap.** `DEFAULT_MAX_BODY_BYTES` = `16 * 1024 * 1024` (16 MiB), overridable per app via `create_app(max_body_bytes=...)`. Enforced by a pure-ASGI middleware in two layers, *before* the body is parsed:
  - **Declared size (early).** A non-integer `Content-Length` → **400**; a `Content-Length` over the cap → **413**, before any body is read.
  - **Actual size (true cap).** `Content-Length` is advisory — a chunked / streamed request may omit or under-state it. The middleware therefore counts body bytes off the ASGI receive channel and aborts with **413** the moment the cumulative total exceeds the cap, so an oversize body is never fully buffered or parsed downstream (no Content-Length-bypass gap).
  - The body-size middleware covers the **HTTP scope only**; the WebSocket surface (`/v1/stream`) is byte-bounded separately (see §4.4).
- **WebSocket frame / session caps.** The streaming bridge bounds bytes directly:
  - `DEFAULT_MAX_WS_FRAME_BYTES` (16 MiB) — maximum size of a single frame; it applies to both binary **audio** frames and the JSON **config/handshake** frame; overridable via `create_app(max_ws_frame_bytes=...)`.
  - `DEFAULT_MAX_WS_SESSION_BYTES` (256 MiB) — cumulative cap on total audio bytes ingested over one session; overridable via `create_app(max_ws_session_bytes=...)`.
  - Exceeding any of these closes the socket with a `payload_too_large` policy error frame (see §4.4) and logs the violation.
  - The WebSocket **transport** also imposes its own `ws_max_size` (uvicorn's default is 16 MiB), so the effective per-frame bound is `min(max_ws_frame_bytes, transport ws_max_size)`. `run()` passes `ws_max_size=max_ws_frame_bytes` so the app cap and transport cap match; behind another ASGI server the config-frame check still enforces the app cap.

## 2. Audio is **not** pre-decoded

The server **does not decode audio**. The upload is forwarded as an `AudioInput` (`AudioBytes` for multipart, `AudioBase64` for JSON) directly into the engine's own negotiation. The standard layer then decodes/resamples per the engine's `accepted_input`, so per-engine sample-rate requirements are honored and encoded-only / URL-only engines remain servable. The upload's true sample rate is never silently overridden.

### 2.1 Runtime params: portable-only over the wire (D5)

Over the wire the server accepts **only** the portable standard `RuntimeParams` set, modeled by `WireRuntimeParams` (the portable fields, `extra="forbid"`). The portable set is exactly the fields in [protocol.md §3.1](./protocol.md) — `language`, `candidate_languages`, `word_timestamps`, `diarization`, `prompt`, `phrase_hints`, and the `on_unsupported` guidance-degradation policy field — so a cross-language client can express the opt-in `on_unsupported="degrade_to_prompt"` over the wire. `diarization` follows the three-way wire mapping of protocol.md §RT 3.4: `{"diarization": {}}` requests diarization, `null` or an absent key means not requested, and any nested key inside the marker object is rejected with a 422 (REST) / `bad_request` (WS). The engine-specific `provider_params` escape hatch is **discover-only, not sendable**:

- It can be **discovered** — its JSON Schema is published at §3.6 for UI generation and tooling.
- It **cannot be sent.** It is not constructible from untyped wire JSON without the engine's params type, and accepting a raw object would let it reach the engine untyped and unvalidated. A request whose `options` (REST) or config `options` (WebSocket) include a `provider_params` key is therefore **rejected with a clear 422** (REST) / `bad_request` (WS) rather than silently dropped or mis-routed.

> The long-term JSON-Schema-over-wire path (validating `provider_params` against the discovered schema) is **deferred**; today the escape hatch is in-process only (pass it to `transcribe(...)` / `start_transcription(...)` directly).

## 3. REST endpoints

### 3.1 `GET /v1/health`
Returns `{"status": "ok"}`.

### 3.2 `GET /v1/models`
Returns a list of `ModelInfo`: `{"key": "<engine/model>", "engine_id": "...", "model_name": "..."}`.

This bulk endpoint reads entry-point identity only. It does not import every installed plugin and does not include declared metadata or artifact status.

### 3.2.1 `GET /v1/metadata/{model}`

Returns the engine class's `DeclaredEngineMetadata` as the metadata JSON document (`DeclaredEngineMetadata.to_protocol_dict()`). The endpoint loads only the selected model's engine class and does not instantiate it. The initial `artifacts` section exposes three independent static upper bounds: artifact-lifecycle applicability, explicit-acquisition support, and possible acquisition during inference.

An unknown model key returns **404**. A registered plugin that cannot load, an invalid declaration, or a protocol line this core does not support (older or newer) is a deployment fault and returns a scrubbed **500**. The endpoint never fabricates `NO_ARTIFACT_LIFECYCLE` for an engine on an unsupported line. The same protocol gate guards every per-model class-metadata endpoint -- `/v1/capabilities`, `/v1/params-schema`, and `/v1/config-schema` map an unsupported line to the same scrubbed 500: a mismatched declaration is not safely interpretable under this core's semantics. Only `/v1/models` (import-free inventory) is ungated.

The `/v1` path component versions the HTTP transport envelope; `properties.protocol_version` versions the application-to-engine semantic contract. Neither number derives from the other. A wire-API revision must state which semantic protocol generations it can faithfully project, and that declaration is normative -- without it, `/v1` would silently mean "whatever contract the installed core happens to implement," re-coupling the two axes.

**Wire API `/v1` projects exactly the semantic protocol `0.2` line.** Moving the core to a semantically incompatible protocol line under the same `/v1` envelope requires a revision of this declaration that names the new set together with a design for how a wire client tells the generations apart; absent that design, an incompatible generation requires a new wire revision. The stable freeze revises this declaration in the same release: when the wire representation is unchanged, `/v1` adds the `1.0.x` line to its declared set (the freeze promotes the contract's semantics verbatim, so this is the expected outcome); otherwise the core opens a new wire revision.

### 3.3 `POST /v1/transcribe` (multipart form)
Transcribe an uploaded file.

| Field | Type | Required | Meaning |
|---|---|---|---|
| `model` | form string | yes | Model key in `engine/model` format. |
| `file` | file upload | yes | Encoded audio payload (forwarded as `AudioBytes`). |
| `options` | form string | no | JSON object mapping onto the portable `WireRuntimeParams` set (§2.1). |

Returns a `TranscribeResponse`: `{"model": "<engine/model>", "result": <TranscriptionResult>}`.

Wire note on segment timing: `result.segments[*].start`/`end` are **number-or-null** (spec TR.2): `null` means the engine measured no such time (`(start, null)` = start-only; `(null, null)` = unavailable; `(null, number)` never occurs — it is construction-rejected). There is no reserved `Segment.extra` key on the wire; the nullable values are the timing truth.

Un-parseable `options` JSON (malformed syntax) → **400**. A *semantically* invalid `options` object — a bad value, an unknown key, or a non-portable `provider_params` key (§2.1) — → **422**, before transcription.

### 3.4 `POST /v1/transcribe:json` (JSON body)
Transcribe a base64 / data-URI payload.

```json
{
  "model": "engine/model",
  "audio": "<base64 or data: URI>",
  "options": { "language": "en" }
}
```

- `audio` is forwarded as `AudioBase64`; decode failures surface as `AudioProcessingError` → **400** (see §3.7).
- `options` may be `null`. It is validated against the portable `WireRuntimeParams` set (§2.1); unknown keys and a non-portable `provider_params` key are rejected (`extra="forbid"`).
- A semantically invalid `options` object → **422** before transcription.

Returns a `TranscribeResponse` (same shape as §3.3).

### 3.5 `GET /v1/capabilities/{model}`
Returns the capability JSON document: the engine's declared capability tree as `Capabilities.to_protocol_dict()` builds it, read from the engine **class** without instantiation. The tree holds capability nodes, which state `supported` or `mode` and may carry children such as `always_on` and `constraints`, and containers, which only group nodes: the root, the mode domains `batch` and `streaming`, and groups such as `language`. Every capability node and every present container below the root carries a derived `supported` field. For a flag or bounded node it is the node's own `supported`; for an enum/mode node it is `false` exactly when `mode` is `"none"` or `"unsupported"`; for a container it is `true`. An absent mode domain is `null`. Every standard capability node also carries its `role`, which says what the node is for. `requestable` marks a feature a client can ask for in a request through one `RuntimeParams` field, a key of `options` (§2.1), such as `diarization` or `word_timestamps`. `trait` marks a property, a behavior, or a promise of the engine that no standard `RuntimeParams` field requests, such as `streaming_input` (the engine accepts incremental audio), `streaming.emits_partials` (it sends interim results), `streaming.finality_level` (a promise about `final` events), or `diarization.always_on` (it applies diarization to every request). Every `constraints` submodel carries `role: "constraints"` and no `supported`: it holds the machine-checkable bounds of one requestable feature, such as `guidance.phrase_hints.constraints.max_terms`, the most terms a request may list. An `x_*` node, a vendor's experimental capability, carries a `role` only when its declaration writes one. Containers carry no `role`, and the root carries neither field ([capabilities R6](./protocol.md#capabilities)). **404** if the model key is unknown or declares no capabilities; a registered model whose plugin fails to LOAD is an engine/deployment fault → scrubbed **500** (§3.7), never a caller-blaming 404.

### 3.6 `GET /v1/params-schema/{model}`
Returns the JSON Schema of the engine's `provider_params` (read from the engine class, for discovery / UI generation), or `{}` if the engine declares none. **404** if the model key is unknown (a plugin that fails to load → scrubbed **500**, §3.7). Note these params cannot yet be sent over the transcribe endpoints (§2).

### 3.6.1 `GET /v1/config-schema/{model}`
Returns the JSON Schema of the engine's **init config** (read from the engine class's `config_type`, without instantiation), or `{}` if the engine declares no `config_type`. **404** if the model key is unknown (a plugin that fails to load → scrubbed **500**, §3.7).

This is the wire-side discovery path for settings UIs (G.3.1): a client can render an engine's configuration form **before** the engine is constructed — construction may require the very values (credentials, `default_language`) the form collects. Secret fields carry `format: password` / `writeOnly: true` markers, so schema-driven UIs render them safely. The schema describes field *shapes* only and never contains configured values, so — like capabilities and params-schema — it is deliberately readable without authentication. Note that the server itself does not accept engine construction over the wire; the collected config is consumed by the operator-side process that constructs the engine (for example, `registry.create(key, **values)`).

> The `{model}` path segment matches the full `engine/model` key (it may contain a slash).

### 3.7 Error → HTTP status mapping

The transcribe endpoints map errors from **both** engine construction (`model_registry.create`) and the `transcribe` call as follows:

| Condition | Status |
|---|---|
| Unknown / unparseable model key (`EntrypointValidationError` — the caller's key does not exist or is malformed) | **404** (authored detail: the caller's own key + available keys) |
| Registered model whose plugin fails to load/resolve (`FactoryLoadError` — the key resolved, a server-installed plugin is broken) | **500** (scrubbed generic detail; plugin import/annotation internals are safe-logged only — a 404 would blame the caller for a fault it cannot fix) |
| Required configuration absent from the SERVER environment (`ConfigurationRequiredError` — for example, a credential env var not set), at construction OR discovered lazily at call time | **503** (stable generic detail; the absent field names are deployment detail, safe-logged only) |
| Required inference artifacts are unavailable (`ArtifactUnavailableError`) or their acquisition failed (`ArtifactAcquisitionError`) | **503** (stable generic detail; reports, paths, actions, source URLs, and native error text are deployment detail) |
| Any other construction failure (`ConfigError`, `InvalidProviderParamError`, `ValidationError`, anything unexpected) | **500** (scrubbed) |
| Engine config/contract fault during transcription (`ConfigError` — for example, a bad `default_language` value; `EngineContractError` — for example, a malformed declared language tag or a missing IC.6 `default_language`; `InvalidProviderParamError`; a bare engine-side `ValidationError`) | **500** (scrubbed) |
| Unsupported standard feature / non-selectable language requested, strict mode (`UnsupportedFeatureError`) | **422** |
| Audio decode/processing failure (`AudioProcessingError`) | **400** |
| Un-parseable `options` JSON syntax (multipart, before transcription) | **400** |
| Semantically invalid `options` / non-portable `provider_params` (`WireRuntimeParams` build, before transcription) | **422** |
| Any other / unexpected error during transcription | **500** |

**Fault ownership (normative).** The wire surface gives the client exactly two inputs: the model key and the portable request (`options` + audio). Engine construction is `registry.create(model)` — **zero-arg** — and `provider_params` never crosses the wire (`WireRuntimeParams` rejects it), so `ConfigError` and `InvalidProviderParamError` are UNREACHABLE from a request: wherever they surface (construction, transcription, session establishment) they are engine/deployment faults, mirroring the compliance suite's classification of the same states. Absent required config (`ConfigurationRequiredError`, the state compliance *skips*) and an inference-artifact failure are operator-side availability states → **503**, whether hit at construction or lazily at call time. Every other `ConfigError`/`EngineContractError`/ `InvalidProviderParamError` (the states compliance *fails*) → scrubbed **500**. Client-caused rejections each have their own type and status: `UnsupportedFeatureError` → 422, request-model `ValidationError` → 422, `AudioProcessingError` → 400. Engine faults never return field names, authored config detail, or validation detail to the caller — those are safe-logged for the operator.

**422 body shape (§1).** The 422 rows above split by cause into two disjoint body forms: a pydantic `ValidationError` from the client's own request material (the `options` build, the request models) returns the **structured list** `{ "detail": [ { "type", "loc", "msg" }, ... ] }` (with the offending `input` stripped and credential fields redacted; `loc` anchored under `["options"]`), while the authored `UnsupportedFeatureError` returns the **string** form `{ "detail": "<authored message>" }`. The string-form messages are written for the caller and carry no `input` echo. (An engine-side `ValidationError` is never a 422: it maps to the scrubbed 500 above.)

The **500** response is non-leaking: it returns a stable generic message (`"Internal transcription error. See server logs for details."` for the transcribe path, `"Internal model construction error. ..."` for construction); the raw exception text is logged server-side only, never returned (avoids leaking internal paths or upstream/credential material).

**Metadata fault boundary (normative).** The discovery endpoints (`/v1/metadata/{model}`, `/v1/capabilities/{model}`, `/v1/params-schema/{model}`, `/v1/config-schema/{model}`) MUST wrap the WHOLE operation — class resolution, the descriptor read, `to_protocol_dict()` / `model_json_schema()`, and the JSON projection — in ONE fault boundary, starting from the model key. Resolution itself is third-party code: loading the entry-point target imports the plugin, and the duck-type checks (`_is_protocol`, `transcribe`) are metaclass/descriptor reads that dispatch plugin machinery; then the attribute read dispatches whatever descriptor (or metaclass property) the plugin installed, the projection methods are the plugin's, and a custom `__get_pydantic_json_schema__` runs inside the latter. A fault raised *during resolution* that is neither of the mapped `EntrypointValidationError`/`FactoryLoadError` shapes (a metaclass property carrying a `ValidationError`, say) would otherwise escape BEFORE the boundary ever began — and any raise in the whole stretch that escapes to the ASGI server yields an undocumented plain 500 **and** — the reason this is a security rule — bypasses the operator-log redaction below, letting the server's native traceback logger render a `ValidationError`'s input echo. Mapping: an unknown/unparseable model key → **404**; the endpoint's own deliberate verdict (for example, "no capabilities declared") → passed through unchanged; everything else → safe-logged scrubbed **500**. `BaseException` is not caught. The projection MUST also be completed inside the boundary (encoded eagerly, non-finite numbers rejected — they are not JSON), so a plugin returning an unencodable payload is a scrubbed 500 rather than a crash after the endpoint returned. These endpoints are unauthenticated discovery surfaces, so "a plugin descriptor does not usually fail" is not a boundary.

**Operator-log redaction (normative).** The server-side log is itself a transport: it lands in CI logs, aggregators, and copy-pasted bug reports. Generic exception TEXT is operator-log OK (an operator debugging a plugin fault needs the real message), but a pydantic `ValidationError`'s input echo is **NEVER** logged — not as the active exception, and not through the `__cause__`/`__context__` chain: a plain `logger.exception` traceback re-renders every link's raw message, `input_value=...` echo included, and the standard layer deliberately chains the raw error under sanitized wrappers (for example, `raise TranscriptionError(...) from exc`), so the chain is the echo's normal road into the log.

The rule (reference implementation `standard_asr.runtime.redaction.log_exception_safely`): walk the `cause`/`context` chain — following `__cause__` when set, else `__context__`, bounded and cycle-safe (`raise ... from None` only suppresses the *display*; the suppressed error is still in `__context__`, and its text may already be copied into the wrapper's message). A chain with no `ValidationError` link logs the native traceback unchanged — the operator keeps every frame. A chain carrying one logs a scrubbed one-line summary instead (`standard_asr.runtime.redaction.safe_exception_summary`): each link renders as `TypeName: text`, where a `ValidationError` link's text is its sanitized loc/msg form (fields named, values never — the same entry rules as the 422 body above) and any other link's text is its own `str()` — except that a link whose message contains a line of a chained `ValidationError`'s text byte-for-byte has its message withheld: a wrapper built as `raise RuntimeError(f"engine failed: {exc}") from exc` (the common honest mistake) copied the echo into its own message, and the verbatim copy is caught by plain substring comparison.

The summary is bounded and line-safe: the chain walk is link-capped, each link's text is whitespace-collapsed to a single line (a multi-line message MUST NOT be able to forge a second record in a line-oriented log — the collapse splits on every `str.splitlines` boundary, NEL and `U+2028`/`U+2029` included) and length-capped, and a link whose own `str()` raises degrades to a placeholder — the containment layer doing the logging never crashes.

**Accepted limits (per the AGENTS.md trust model).** This is an accident rule, not a prover: a paraphrased or re-encoded echo, a wrapper that copies the error's text and then discards the chain, or a wrapper whose explicit benign `__cause__` hides a `ValidationError` left in `__context__`, can still reach the log. Those residuals are accepted — closing them means proving properties of third-party code and introspecting pydantic/CPython internals, which is out of budget by design (plugins are trusted code, and the machinery that once tried produced more defects than the residuals it closed). If a residual bites in practice, the answer is a targeted rule in `runtime.redaction`, not a prover. This is the operator-log half of IC.3's "plaintext credentials MUST NEVER be logged".

## 4. WebSocket endpoint {#websocket}

See [the WebSocket protocol](./websocket.md) for incremental audio, event delivery, diagnostics, and failure handling.
