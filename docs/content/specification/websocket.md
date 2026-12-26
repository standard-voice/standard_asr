---
title: WebSocket protocol
description: Connect to /v1/stream, send audio, apply transcript updates, and distinguish server errors from engine events.
---

# 4. WebSocket protocol {#ws-4}

Connect to `/v1/stream/{model}`, [encoding the two parts of the model key](./server-api.md#3-rest-endpoints) and keeping the slash. For example, the path for `example/live` is `/v1/stream/example/live`. Each connection carries one transcription. The [server's access rules](./server-api.md#1-security--limits) and [protocol version](./server-api.md#wire-version) apply.

The client sends a text frame describing the audio, binary frames carrying the samples, then a text frame to end input. Read replies while sending. There is no required acknowledgment, so waiting for a reply before sending the first sample can stall both sides.

A frame here means one complete WebSocket message as seen by the application. The transport may split it into smaller pieces. For working clients, see [JavaScript](../tools/javascript.md) and [Python](../tools/websocket.md).

## 4.1 Frame protocol {#ws-4-1}

### 4.1.1 Describe the audio {#ws-4-1-1}

Once the socket opens, the client MUST send exactly one configuration frame as JSON text. Binary frames are reserved for audio. A binary first frame fails even if its bytes would decode to valid JSON.

```json
{
  "audio_format": {
    "encoding": "pcm_s16le",
    "sample_rate": 16000,
    "channels": 1
  },
  "options": null
}
```

This example describes signed 16-bit little-endian PCM at 16 kHz, with one channel. The client supplies the format of the actual bytes it sends. Both the top-level object and `audio_format` reject unknown keys. The server MUST NOT silently start with default options after a typo such as `optinos`.

- `audio_format` is required. Its `encoding` MUST be one of the engine's `wire_encodings`. The Python implementation trims and lowercases the name. An engine that omits its list leaves that check to the engine itself. The server always passes the format when opening a session. A plugin that [only accepts a call without a format](../engine-authors/compliance.md#managed-format) cannot stream through this endpoint.
- `sample_rate` is a required positive integer in Hz. `channels` is a positive integer that defaults to 1. The standard streaming interface accepts mono input. It neither mixes channels nor resamples chunks. An engine can require an exact rate. See [AI R7.2](./audio-input.md#ai-r7-2).
- `options` may be absent, `null`, or a [portable request object](./server-api.md#portable-options). Check the model's `streaming` declarations and read diagnostics to see [which options took effect](./server-api.md#effective-options). The settings apply to the whole session. Engine configuration and `provider_params` cannot be sent here.

A malformed format, such as a sample rate of zero, gives `bad_request`. A valid 8 kHz format sent to an engine that requires 16 kHz gives `unsupported`. The server validates the frame before resolving the model.

### 4.1.2 Read diagnostics {#ws-4-1-2}

All replies are JSON text. A client MUST dispatch on `type`. If `start_transcription()` returns a session with diagnostics, the server sends them in one `diagnostics` frame before entering the session or forwarding audio. Otherwise it sends no initial frame. Opening the session can still fail after the initial diagnostics.

A best-effort engine that drops a request for word timestamps can produce this frame.

```json
{
  "type": "diagnostics",
  "diagnostics": [
    {
      "level": "warning",
      "code": "unsupported_parameter_ignored",
      "message": "Ignored unsupported parameter 'word_timestamps' in streaming mode (capability 'streaming.word_timestamps' not supported).",
      "param": "word_timestamps",
      "provided": "word",
      "effective": null
    }
  ]
}
```

The server sends these fields verbatim. They can describe a change in language, an ignored setting, a conversion, or an issue the engine reports. The server MUST handle failures while building the initial frame. If it cannot build that frame, it reports `internal_error` and closes. Continuing without that diagnostic would hide how the request changed.

The server checks for new diagnostics after each event, including the terminal event. New diagnostics can describe suppressed updates or violations of the declared streaming capabilities. Append entries in arrival order, with one exception. The bounded session history has **one** `diagnostics_truncated` summary. A later summary MUST replace the previous one, since it carries updated counts for the same overflow. See [session diagnostics](./streaming-sessions.md#session-diagnostics).

Keep reading until the socket closes, even after `done` or a terminal error event. The last frame can contain diagnostics. The server forwards the session's diagnostics, including calls to `emit_diagnostic()`, as [G.5.2](../goals.md#g-5-2) describes. A WebSocket client does not receive a separate `TranscriptionResult` with any additional diagnostics computed while assembling that result.

### 4.1.3 Send audio and end input {#ws-4-1-3}

Send raw PCM samples in binary frames. For the format in §4.1.1, a 100 ms chunk holds 1,600 samples, or 3,200 bytes. Do not send the WAV header, Base64 text, or JSON around the samples. The server forwards each binary payload to `send_audio()`.

After the configuration, any text frame ends audio input by calling `end_audio()`. Sending `"end"` as text works. So does an empty text frame. The server does not parse a second configuration or accept more audio. An empty binary frame is still binary input.

A disconnect also signals end of input. A client that disconnects cannot receive the remaining results. To get all revisions, send the text frame and keep the connection open for replies.

### 4.1.4 Apply events in order {#ws-4-1-4}

The server serializes each `TranscriptionEvent` using `event.model_dump(mode="json")`, with the [error exception in §4.2](#event-errors). See a [complete partial message](./wire-values.md#event) with its default values. The event fields follow [ST §4.1](./streaming-events.md#event-fields). There are six event types.

| Type | Client action |
| --- | --- |
| `partial` | Replace the current text of `segment_id` with the complete new text. |
| `final` | Replace the text again. Check `finality` before assuming it can no longer change. |
| `supersede` | Remove the contiguous run of `old_ids` and reserve its place for `new_ids`, in the supplied order. |
| `progress` | Update progress or reconnect information without changing the text. |
| `error` | Use the [error shape](#ws-4-2) to decide whether the session can continue. |
| `done` | Inference ended normally. Discard any text left provisional. |

Place a new segment at its first position in reading order. A replacement can reserve a position before its text arrives. Concatenate all live text without a separator. Preserve leading spaces, trailing spaces, and punctuation. See [ST §5.2](./streaming-segments.md#st-5-2) and [TR.1](./transcription-result.md#tr-1).

On `partial` and `final` the server always sends `stable_text` as a string. On `partial` it can be empty. On `final` it equals `text`. Other events must carry `null` in that field. The engine is responsible for this last rule. The server and session do not enforce it.

Ordinary revisions preserve the stable text. A `closed` final can reformat it once. A `supersede` retires the whole segment, including its stable text. The [finality rules](./streaming-segments.md#st-5-3) distinguish an ordinary final from a closed one.

To display the remainder, a client MUST remove exactly the code point sequence of `stable_text` from the start of `text` and keep everything after it. Do not trim, fold case, or normalize. Counting code units or bytes works if both strings use the same encoding. The client MUST NOT use a count of perceived characters to find the split. Engines must choose a grapheme boundary. The standard layer [checks only some boundaries](./streaming-events.md#grapheme-gaps). A renderer can check the boundary itself and style a shorter prefix as stable.

## 4.2 Two kinds of error {#ws-4-2}

Clients MUST handle both forms of `type="error"`. Check whether the frame contains `message`. Do not infer the outcome from the frame number or WebSocket close code. A connection that closes without `done` or a reported failure gives no evidence of a complete transcript.

### Server errors have a message {#server-errors}

The server sends one error frame and closes. It can do this during setup, while receiving audio, or while forwarding events. The `code` is the machine-readable verdict. The protocol assigns no application meaning to the WebSocket close code.

```json
{
  "type": "error",
  "code": "stream_input_error",
  "message": "Audio input failed. See server logs for details."
}
```

| Code | When the server sends it |
| --- | --- |
| `bad_request` | The first frame is not text, the JSON is malformed, or the configuration, format, or options fail request validation. |
| `unknown_model` | The requested model key is malformed or unregistered (`EntrypointValidationError`). |
| `service_unavailable` | A required server setting is absent, an artifact is unavailable, or acquisition fails during construction, session establishment, or opening. |
| `unsupported` | `start_transcription()` rejects a request with `UnsupportedFeatureError`. |
| `internal_error` | Plugin loading, construction, session establishment, opening, diagnostic serialization, or event forwarding fails for another reason. |
| `payload_too_large` | The application detects a [byte limit violation](#ws-4-4). |
| `stream_input_error` | The server fails while passing incoming audio to the session or ending input. |

One cause of `stream_input_error` is a session that finishes before the client stops sending audio. A chunk already in transit can reach the closed session. The Python server can then report the input failure in place of a pending engine event. Stop sending on a terminal event. If the error recurs, ask the operator to check the server log for `StreamClosedError` and find out why the engine finished early.

The first frame is the error for a setup failure before diagnostics. In particular, validation errors name the affected fields with the [request redaction rules](./server-safety.md#validation-errors). A configuration can be valid on the wire and still fail because the installed engine cannot load. That gives `internal_error`. After validation, a bare `ValueError`, a Pydantic error inside the engine, `ConfigError` other than missing configuration, `EngineContractError`, and `InvalidProviderParamError` are all internal faults.

An error during `_open()` can follow initial diagnostics. As with [HTTP 503](./server-api.md#37-error--http-status-mapping), `service_unavailable` never includes a missing field name, artifact report, local path, action, source URL, or native error. Internal faults use a stable generic message. The server records details in the operator log.

### Error events carry a recovery decision {#event-errors}

An engine error during event production uses the full event record. It has no `message`. For example, a session that reaches its time limit can end with this event.

```json
{
  "type": "error",
  "segment_id": null,
  "text": null,
  "stable_text": null,
  "finality": "final",
  "words": null,
  "speaker": null,
  "start": null,
  "end": null,
  "audio_processed_until": null,
  "old_ids": [],
  "new_ids": [],
  "code": "session_timeout",
  "recoverable": false,
  "retriable_after": null,
  "reconnect": null,
  "gap_start": null,
  "gap_end": null,
  "detected_language": null,
  "extra": {}
}
```

If `recoverable` is true, report the problem and continue reading. For example, `content_lost` indicates a gap. A false value ends this transcription. A retry requires a new session. Treat any transcript so far as incomplete.

Only the JSON boolean `true` permits recovery. The Python server can forward `"recoverable": null` if a plugin [builds the error from a mapping other than a dictionary](./streaming-events.md#event-fields). The session can then send more text and even `done`. If the flag is missing or has the wrong type, close the connection and report a malformed event. You cannot rely on later messages to establish success.

During production, `artifact_unavailable` and `artifact_acquisition_failed` are distinct terminal codes. The first has no retry delay. The second can include a nonnegative `retriable_after` in seconds. The stage determines the shape, even if the first event is already a failure. See [ST §6.2](./streaming-sessions.md#st-6-2).

#### Which fields cross the connection {#error-details}

For every error event, the server MUST exclude `extra` from serialization and insert `"extra": {}` into the serialized record. Serializing first and clearing the field afterward could fail on a value with no JSON representation and lose the error code. This rule preserves fields such as `segment_id`, `recoverable`, the retry delay, and the reconnect and gap fields.

The Python session stores error details in `extra["detail"]`. For `engine_error` it summarizes the exception at the point of failure, while the exception chain is available. A sanitized summary can still name a path or host. The server logs the detail with escaping when its type is exactly `str`. It cannot reconstruct the exception. It withholds other values that could run plugin code when rendered. Engine authors must keep their own details safe for operator logs.

All other event types keep `extra`. Never put credentials or operator-only information in these fields or in a diagnostic.

## 4.3 Which engines can use this endpoint {#ws-4-3}

The server uses `start_transcription(audio_format=...)`, which requires `streaming_input`. For live captions, check `streaming_output` for results before transcription finishes and `streaming.emits_partials` for provisional text. [The capabilities endpoint](./server-api.md#35-get-v1capabilitiesmodel) lists these declarations. It does not list accepted encodings or sample rates. Agree on those with the operator before sending audio.

A model that only streams results for whole input requires [Python's `audio=` path](./streaming.md#st-7-3). Use the [HTTP transcription endpoints](./server-api.md#33-post-v1transcribe-multipart-form) for a single result if the engine also supports batch transcription and accepts uploads.

## 4.4 Byte limits {#ws-4-4}

`create_app` accepts two positive byte limits for WebSocket traffic. The HTTP body limit has no effect here.

- `max_ws_frame_bytes` defaults to 16 MiB. The server checks the UTF-8 size of the configuration before parsing it. It also checks each binary audio frame before forwarding it.
- `max_ws_session_bytes` defaults to 256 MiB. Count only binary audio bytes across the entire session.

Reaching a limit exactly is allowed. When the application detects an excess, it must log the violation, send a `payload_too_large` server error identifying the limit, then close. For an audio violation it ends input first. It can send pending diagnostics before the error. Other audio input failures are logged and reported as `stream_input_error`.

The Python server logs audio limit violations. The handler for an oversized configuration sends the error and closes without recording the required warning.

The transport also limits message size. The smaller of the application and transport limits wins. `standard_asr.toolchain.server.run()` gives Uvicorn the same `ws_max_size` as the application limit for one frame. Other hosts can differ. If the transport rejects a message before the application sees it, the client may see only a disconnect.
