---
title: WebSocket protocol
description: How to open a streaming session, send audio, read events, and handle errors.
---

# 4. WebSocket endpoint `/v1/stream/{model}` {#ws-4}

Bridges a WebSocket to an engine streaming session (the incremental `audio_format` path). The `{model}` segment is the full `engine/model` key.

## 4.1 Frame protocol {#ws-4-1}

1. **Config frame (client → server).** After the socket is accepted, the client sends exactly one JSON **text** frame:
   ```json
   {
     "audio_format": { "encoding": "pcm_s16le", "sample_rate": 16000, "channels": 1 },
     "options": { "language": "en" }
   }
   ```
   - `audio_format.encoding` MUST be one of the engine's `wire_encodings`; `sample_rate` is in Hz (> 0); `channels` is optional and defaults to `1`.
   - `options` maps onto the portable `RuntimeParams` set, or may be `null`.
   - The config frame is a **closed object**: `audio_format` and `options` are its only legal top-level keys, and an unknown key is a loud `bad_request` naming the offending key — never silently ignored (a client typo like `"optinos"` MUST NOT start the session on defaults while the client believes its options were applied). A key shaped like credential material (long / non-identifier) is named as `[redacted-key]` instead ([§1](./server-api.md#1-security--limits)).
   - Only caller-fixable handshake failures map to `bad_request` (non-text first frame, unparseable JSON, request validation — with pydantic detail sanitized); any other failure during the handshake is an internal fault: scrubbed `internal_error`, specifics safe-logged.
   - The config frame MUST be a **text** frame. A binary first frame is a malformed handshake — **binary** frames are reserved for raw audio (§4.1.3), so the first-frame type is the sole discriminator between config and audio — and is rejected with a `bad_request` policy frame (§4.2), then the socket closes. (A conformant server does **not** parse a binary first frame as config; relying on that leniency breaks against strict implementations.)

2. **Initial diagnostics frame (server → client).** Immediately after `start_transcription` returns — *before* the bridge enters the session, and *before* any audio is sent — the server forwards the standard-layer diagnostics attached at session establishment (best-effort parameter degrade, language resolution, audio conversion), so the client learns **why** a parameter was dropped or changed (the REST path returns these on the result). Sent as a single JSON **text** frame, and **only when** the session has establishment-time diagnostics:
   ```json
   { "type": "diagnostics", "diagnostics": [ { "level": "...", "code": "...", "message": "...", "param": "...", "provided": ..., "effective": ... } ] }
   ```
   These messages are standard-layer-authored (not raw exception text), so they are forwarded verbatim. A client with no degradations never receives this frame. Building this frame MUST sit inside a fault boundary like every other stage: it runs after session establishment has returned and before the forward loop's own catch begins, so an unprojectable diagnostic otherwise killed the route with an unhandled exception — bypassing the operator-log redaction on the way out. It fails LOUDLY (a scrubbed `internal_error` frame, then close) rather than dropping the frame and streaming on: diagnostics are the channel that tells a client something degraded, so silently omitting them hides exactly what the client needs.

   Further `diagnostics` frames arrive **mid-stream** as the session accrues them (an engine's `emit_diagnostic`, a lifecycle suppression, an event that goes beyond the engine's streaming capabilities), so the WS view converges on the same set the in-process/REST layers report (G.5.2). Entries **append**, with one exception the client MUST honor: the `diagnostics_truncated` overflow summary is a **singleton**. The session's diagnostic channel is bounded; past the cap the standard layer keeps a single aggregated summary and updates its per-code tally in place, so a later `diagnostics_truncated` entry **supersedes** the one already delivered rather than sitting beside it. (Without that rule the wire view would freeze on the counts from the first overflow while the Python view converged on the final ones.) The final tally is always delivered: the bridge takes one last delta after the terminal event.

3. **Audio frames (client → server).** Subsequent **binary** frames are raw PCM chunks, fed to the session via `send_audio`. **Any text frame** OR a disconnect signals end-of-audio (`end_audio`); after that, no further audio is accepted.

4. **Event frames (server → client).** The server streams each `TranscriptionEvent` back as a JSON text frame (`event.model_dump(mode="json")`) until a terminal event, then closes the socket. Event `type` is one of `"partial" | "final" | "supersede" | "progress" | "done" | "error"`. A client that disconnects mid-stream simply ends the session (remaining events are dropped).

   A client builds the display text by concatenating the latest `text` of every live segment in reading order, with no separator ([streaming protocol §5.2](./protocol.md#streaming)). Each segment's text carries the spaces and punctuation that join it to its neighbors ([result model TR.1](./protocol.md#transcription-result)), so the client adds no space and strips none.

   A `partial` or `final` frame always carries `stable_text` as a string: the start of `text` that does not change while the segment lives, except that a `closed` final may reformat it once ([streaming protocol §4.2](./protocol.md#streaming)). On a `partial` it is `""` when nothing is stable; on a `final` it equals `text`. The server sends the resolved value on every such frame, so a client reads the field and applies no default. On every other event type the field is `null`. Keeping it `null` there is the engine's obligation; neither the session nor the server checks it.

   `text` starts with `stable_text` code point for code point, without case folding, trimming, or Unicode normalization. A client that splits `text` into the stable text and the rest MUST remove exactly the code point sequence in `stable_text` and keep everything after it. It may work on Unicode code points, or on the code units or bytes of one encoding used for both strings. It MUST NOT locate the split only by counting user-perceived characters in `stable_text`.

   Ending stable text between two user-perceived characters is the engine's obligation, and the standard layer checks it only in part. A client that needs whole user-perceived characters, for example to style the stable part on its own, can check the boundary itself and treat less of the text as stable ([streaming protocol §4.2](./protocol.md#streaming) names the splits the check misses).

## 4.2 Two distinct error shapes — both possible {#ws-4-2}

Client authors MUST handle **both**:

- **Pre-bridge error** (before streaming starts: bad config frame, unknown model, an unavailable/unconstructable engine, an unsupported feature, or an internal fault). Sent as a single frame, then the socket closes (the frame's `code` is the sole verdict channel — no WS close-code semantics are defined):
  ```json
  { "type": "error", "code": "bad_request" | "unknown_model" | "service_unavailable" | "unsupported" | "internal_error", "message": "..." }
  ```
  - `bad_request`: malformed config frame / invalid `audio_format` / invalid `options` — that is, the client's own request material failed validation.
  - `unknown_model`: the caller's model key does not exist or is malformed (`EntrypointValidationError` only — a registered model whose plugin fails to LOAD is an engine/deployment fault and maps to the scrubbed `internal_error` frame, mirroring the REST 404/500 split).
  - `service_unavailable`: required configuration is absent from the server environment, or an inference-artifact failure prevents session establishment. Establishment covers session OPEN as well: an engine that acquires artifacts or checks credentials when the session opens (the `_open` hook) reaches the client through this same frame. On that one path the client may already hold the §4.1.2 diagnostics frame, because establishment succeeded and attached its diagnostics before the open failed: both facts are true and both are delivered. "Sent as a single frame" describes the error's own shape, not a promise that it is the first frame on the socket, so a client MUST dispatch on `type` rather than treat frame one as the verdict. Every earlier pre-bridge failure returns before the diagnostics frame is built, so there the error is the only frame. The open failure reaches the client here because no event channel exists yet. This is the WebSocket twin of the REST 503 (§3.7): an operator-side state with a stable generic `message`, never field names, artifact reports, paths, actions, URLs, or native error text.
  - `unsupported`: engine cannot start a streaming session for this request (`UnsupportedFeatureError` — the only caller-fixable establishment rejection; by establishment every client input is already validated, so a bare `ValueError` is never mapped here).
  - `internal_error`: an engine/deployment fault — any other construction failure, an engine config/contract fault at establishment (`ConfigError`, for example, a bad `default_language` value; `EngineContractError`, for example, a missing IC.6 `default_language`; `InvalidProviderParamError`, which no wire client can legally cause; an engine-side `ValidationError`; a bare `ValueError` surviving past request validation), or an unexpected establishment fault. The `message` is a stable generic string (the raw cause is logged server-side only, never sent — mirrors the REST scrubbed-500 contract, §3.7).

- **In-stream error** (a `TranscriptionEvent` with `type == "error"`, produced by the engine once streaming has begun). This shape is **different**: it has `code`, `recoverable`, and `retriable_after` — and **no** `message` field:
  ```json
  { "type": "error", "code": "session_timeout", "recoverable": false, "retriable_after": null, ... }
  ```
  (It carries the full `TranscriptionEvent` field set; other fields are `null` or defaults.)

  `artifact_unavailable` and `artifact_acquisition_failed` are distinct terminal codes when an inference-artifact failure occurs while the engine is producing events. Both set `recoverable=false`. `artifact_unavailable` has no retry delay; `artifact_acquisition_failed` can retain a nonnegative `retriable_after`, but the client must open a new session for a retry. A failure before the first event — construction, establishment, or session open — cannot use these event fields and remains the coarser `service_unavailable` shape above.

  > **Non-leak (mirrors the REST 500 contract, §3.7).** For `error` events the server **drops the `extra` payload** before sending (it is emptied to `{}`). The standard streaming layer stores a human-readable message under `extra["detail"]` — for the `engine_error` catch-all this is **already the input-echo-free summary** (`safe_exception_summary`), produced at the producer's catch site: by the time the server sees the event the exception chain no longer exists, so redaction cannot be deferred to the log layer. The summarized text may still name filesystem paths or upstream hosts (deliberate operator content), so it is never forwarded to the (unauthenticated) client; the server logs the dropped detail **as the opaque string it received** — it does not (and cannot) re-analyze a chain, and it renders nothing else: a value installed *past* the declared space (a mutated `extra` mapping, `model_construct`) reaches the log line before the drop, so the bridge logs it only when it is an exact `str` (a `ValidationError`'s `repr` echoes its input — the very echo the drop protects against); anything else is withheld as such. An `error` event an ENGINE constructs directly carries plugin-authored `extra` content: the standard cannot vet it, which is precisely why the drop-before-send applies to every `error` event regardless of origin (engine authors own the safety of what they log server-side themselves). The safe structured fields (`code`, `recoverable`, `retriable_after`, `segment_id`, and the gap/reconnect fields) are preserved. "Drop before send" is an ORDER, not an outcome: the field MUST be excluded from the serialization, not overwritten after it. Serializing first made the whole payload's fate depend on the very field being discarded — an `extra` value with no JSON form raised inside the dump, so the client lost every safe structured field above to a value that was never going to be sent.
  >
  > Non-`error` events keep their `extra` payload (it is forwarded verbatim): `extra` is the engine-specific, non-portable event slot defined in the in-process protocol (`protocol.md` §4.1). Only `error` events scrub it.

## 4.3 Scope limit {#ws-4-3}

The WebSocket surface supports **only** the incremental `audio_format` path (declare format, push raw PCM frames, receive live events). The **whole-input + streaming-output** path (`start_transcription(audio=...)`, OpenAI SSE style, spec §7.3) is **NOT** exposed over WebSocket. For those engines, use the batch REST endpoints (`POST /v1/transcribe` or `POST /v1/transcribe:json`).

## 4.4 Frame / session byte caps (DoS bound) {#ws-4-4}

The HTTP body-size guard (§1) does not cover the WebSocket scope, so the stream bridge enforces its own per-frame and per-session byte caps (§1, configurable via `create_app`):

- The **config/handshake frame** exceeding `max_ws_frame_bytes` (checked before it is parsed, so it is bounded by the app cap and not only the transport `ws_max_size`), **or**
- a single binary **audio** frame exceeding `max_ws_frame_bytes`, **or**
- a cumulative session total exceeding `max_ws_session_bytes`,

is rejected: a single policy frame is sent and the socket closes (the violation is also logged server-side; for audio caps the input is ended first):

```json
{ "type": "error", "code": "payload_too_large", "message": "..." }
```

This is distinct from the §4.2 in-stream `error` event (an engine-produced `TranscriptionEvent`); the policy frame is emitted by the **server**, not the engine, and carries a human-readable `message` (the cap that was exceeded; it contains no internal/engine detail). The effective per-frame bound is `min(max_ws_frame_bytes, transport ws_max_size)`; `run()` wires `ws_max_size=max_ws_frame_bytes` so they coincide (§1).

A failure on the audio-input pump (for example, a client protocol violation such as sending audio after the session ended) is likewise never swallowed silently: it is logged server-side and surfaced as a single generic, **non-leaking** frame before teardown:

```json
{ "type": "error", "code": "stream_input_error", "message": "Audio input failed. See server logs for details." }
```
