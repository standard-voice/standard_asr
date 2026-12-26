---
title: Reference server
description: Build or run the FastAPI application, limit incoming audio, and validate the portable request options.
api_module: standard_asr.toolchain.server
---

# Reference server

Install the [server extra](../installation.md#server-extra) where the plugins run. Use [`run`](#run) for a local process or [`create_app`](#create_app) to supply the FastAPI application to a host. If you only need a client, start with [send a file](../tools/http.md) or [stream audio over WebSocket](../tools/websocket.md).

Anyone who can reach the service can use the installed engines. Before exposing it beyond localhost, [require authentication and rate limits](../specification/server-safety.md#access) on both protocols.

## Limit uploads in a deployment

Save this factory in `local_server.py`. It limits each HTTP body to 8 MiB, including any multipart boundaries or Base64 text. The [WebSocket limits](../specification/websocket.md#ws-4-4) stay at their defaults.

```python
from standard_asr import discover_models
from standard_asr.toolchain.server import create_app


def make_app():
    registry = discover_models(strict=True)
    return create_app(registry, max_body_bytes=8 * 1024 * 1024)
```

Run this command from the same directory. Strict discovery can stop startup if an installed plugin has an invalid key or two distributions claim an engine ID.

```bash
uvicorn --factory local_server:make_app --host 127.0.0.1 --port 8000
```

Visit `/docs` on that server to explore the HTTP requests. Before [generating a client](../specification/server-api.md#openapi), check which options and errors the schema leaves out. See the [WebSocket protocol](../specification/websocket.md) for message order.

### The browser cannot load the API definition {#openapi-error}

If `/docs` opens but `/openapi.json` returns 500, check `/v1/health` and the server log. FastAPI builds the schema for file uploads separately from handling those uploads. The server can still accept requests when schema generation fails.

If the log says `Config has no attribute 'val_json_bytes'`, run `python -m pip show fastapi pydantic` in the server environment. FastAPI 0.133.0 with Pydantic 2.7.0 reproduces this error. Pydantic 2.9.0 works with the same FastAPI release. If your plugin needs an older Pydantic, check its [dependency constraints](../installation.md#conflicts) before upgrading. Restart the server and request `/openapi.json` again.

## Check a JSON request before sending it

[`TranscribeJsonRequest`](#TranscribeJsonRequest) accepts a dictionary of options. It cannot tell you whether an option is portable. Use [`WireRuntimeParams`](./params.md#WireRuntimeParams) to check the options separately. For example, `provider_params` fails this check even when its value is `None`.

```python
from standard_asr.contract.params import WireRuntimeParams

options = WireRuntimeParams(language="en")
payload = options.model_dump(mode="json", exclude_unset=True)
assert payload == {"language": "en"}
```

Use `payload` as the value of `options` when [sending JSON](../specification/server-api.md#34-post-v1transcribejson-json-body). The model still needs to support the language you selected. Avoid putting credentials or settings in the request.
