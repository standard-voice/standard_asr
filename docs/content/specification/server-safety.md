---
title: Server limits and error details
description: Control access, set byte limits, and decide which error details a client or operator may see.
---

# Server limits and error details {#server-safety}

These rules apply to both [HTTP](./server-api.md) and [WebSocket](./websocket.md). They expand §1 of the server specification. Operators control access. The server limits the bytes it accepts and the information it returns on failure.

## 1.1 Access {#access}

The reference server has no authentication, quotas, or rate limiting. Anyone who can reach it can list models, read declarations and schemas, and start transcriptions. An engine might use the operator's paid account or download model files during inference.

Before exposing the server beyond localhost, the operator MUST put it behind a reverse proxy that authenticates clients and limits request rates. Protect the WebSocket route too. Keep direct access to the process private. The [CLI](./cli.md#standard-asr-serve) binds to `127.0.0.1` by default.

Review which plugins you install. They run in the server process and can read its environment. A schema can publish defaults, field descriptions, and examples. Keep credentials out of all three. [IC.3](./init-config.md#ic-3) covers secret fields in engine configuration.

## 1.2 Byte limits {#byte-limits}

Pass positive integers in bytes to [`standard_asr.toolchain.server.create_app`](../reference/server.md#create_app) or [`run`](../reference/server.md#run). A request of exactly 16 MiB fits the default HTTP limit.

| Argument | Default | What counts |
| --- | --- | --- |
| `max_body_bytes` | 16 MiB | One HTTP request body, including form boundaries or Base64 and JSON |
| `max_ws_frame_bytes` | 16 MiB | One WebSocket configuration message in UTF-8 or one binary audio message |
| `max_ws_session_bytes` | 256 MiB | All binary audio messages in one WebSocket session |

The defaults in `standard_asr.toolchain.server` are `DEFAULT_MAX_BODY_BYTES`, `DEFAULT_MAX_WS_FRAME_BYTES`, and `DEFAULT_MAX_WS_SESSION_BYTES`. One MiB is 1,048,576 bytes. These limits do not bound the size of decoded audio or the cost of transcription. A proxy, server, multipart parser, or engine can impose its own limits.

### Counting bytes in HTTP requests {#http-limits}

The server checks `Content-Length` before reading the body. A value it cannot parse as an integer gives HTTP 400. A declared length above the limit gives 413.

The server must also enforce the limit when the length is missing or too small. It counts bytes as the application reads the body. When the total exceeds the limit, the server responds with 413 and stops delivering data to the parser. This works for chunked uploads too. An incremental parser may have seen earlier chunks. The HTTP middleware never passes it the chunk that would cross the limit.

### WebSocket messages {#websocket-limits}

The HTTP check ends at the upgrade. The application checks configuration and audio messages separately and counts audio across the connection. An application limit violation ends the session with `payload_too_large`. The transport may close a connection before the application receives a message. See [§4.4](./websocket.md#ws-4-4) for the checks, logs, and Uvicorn settings.

## 1.3 Validation errors sent to clients {#validation-errors}

A client needs to know where a request failed, even if the field is misspelled. The HTTP response for a request validation error has a `detail` array. Each entry contains only `type`, `loc`, and `msg`. A WebSocket `bad_request` message and the CLI's validation messages use the same rules for names and values.

1. Omit the rejected `input`, the validation context, and the help URL. Client errors MUST NOT echo rejected input values.
2. Keep the location of the field. This can include a client-supplied key such as `optinos`. Test every string in the location. Keep names that match `[A-Za-z_][A-Za-z0-9_-]{0,31}` in full and structural markers such as `[key]` that match `\[[a-z_]+\]`. Replace other strings with `[redacted-key]`. Leave numeric positions and other non-string components alone.
3. Replace the message with `[redacted]` if the original location suggests a credential, or if the message repeats the rejected value. The Python check looks for a literal, nonempty string representation of the input in the message. For a dictionary it checks the values individually, even if a model-level error names no field.

For example, rejecting `api_key` leaves the name visible to its sender but hides both its value and the message. A long key pasted in place of a field name becomes `[redacted-key]`. The credential check looks for a substring in any location component, ignoring case. The Python list lives in `standard_asr.runtime.redaction` and includes `api_key`, `token`, `password`, and `authorization`.

For both kinds of HTTP 422 response and their location prefixes, see [§3.7](./server-api.md#validation-responses). Errors in the engine's own data follow the [server fault rules](./server-api.md#server-faults).

## 1.4 Operator logs {#operator-logs}

A log often ends up in a CI report or bug report. Plaintext credentials and the input values printed by a Pydantic `ValidationError` MUST NEVER reach it. Operator output, including compliance reports and `ConfigError` text, must also omit rejected unknown keys, even short ones. The operator did not submit them.

The reference algorithm is `log_exception_safely` in `standard_asr.runtime.redaction`. These rules also apply when an exception wraps another one.

1. Follow `__cause__` if set, otherwise `__context__`, including a context hidden by `raise ... from None`. Stop at a repeated exception or the chain limit.
2. If the chain has no `ValidationError`, keep the native traceback. Ordinary exception messages may help the operator locate the fault. Plugin authors must keep secrets out of those messages.
3. If any link is a `ValidationError`, use `safe_exception_summary` to log a one-line summary of the chain. Include each exception's type and message. Rebuild validation messages from sanitized locations and messages. A traceback would format the original input again.
4. Use `str()` for other links, with a placeholder if it fails. Withhold a message that copies any line of a validation error in the chain verbatim. For example, interpolating `exc` into `f"Engine failed. {exc}"` can copy the entire rejected input.
5. Bound the length of every link's text. A message MUST NOT start another log record. Collapse whitespace, including every `str.splitlines()` boundary such as NEL, `U+2028`, and `U+2029`.

A [WebSocket error event](./websocket.md#error-details) has already lost its exception chain. The producer must summarize an unexpected failure where it catches it. The server keeps that detail out of the response.

### Limits of the Python implementation {#log-limitations}

Python examines at most eight links. It checks for copied lines only when the line has at least 16 characters after trimming. It collapses ordinary messages and keeps up to 400 characters before a truncation marker.

Two gaps matter when sharing logs. The current code can retain a rejected key that looks like a short field name in operator output. Rebuilt validation messages can also span lines or exceed the length limit. Inspect the whole record before sharing it.

The algorithm assumes trusted plugins. It cannot reliably detect reworded or re-encoded copies, a wrapper that discards the chain after copying an error, or a separate explicit cause that hides a validation error in the context. Keep raw values out of custom exceptions and log arguments. See [IC.3 on exception chains](./init-config.md#credential-logs).
