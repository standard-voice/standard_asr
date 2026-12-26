---
title: Upload a recording over HTTP
description: Run the reference server on your machine, submit a file or a JSON request, and read the response.
---

# Transcribe an upload over HTTP {#http}

Use the reference server when your application and the recognizer run in different processes. The machine running the server needs the plugin, its configuration, and any model files. The client needs an HTTP library. These examples use two terminals on the same machine.

This page uses curl and Python with faster-whisper. To try the server with a model that comes with the software, [send a recording from JavaScript](./javascript.md).

## Start the server {#start}

In the first terminal, activate the environment from the [first transcription](../quickstart.md). Install the [`server` extra](../installation.md#server-extra) in that environment. Check the model and start the service.

```bash
standard-asr status faster-whisper/tiny --require-ready
```

If that fails, [check the files](../app-developers/model-files.md#terminal) before continuing. The next command uses Bash syntax and tells this plugin to use the CPU.

```bash
STANDARD_ASR_FASTER_WHISPER__DEVICE=cpu standard-asr serve
```

Leave the process running. It listens on `127.0.0.1:8000`. Requests cannot set the device or provide engine credentials. Supply settings in the server's environment before starting it. A new request can construct another engine and load the model again.

If the port is busy, add `--port 8001` and use that port in the client examples below. To change the [upload limit](../reference/server.md#limit-uploads-in-a-deployment), use the Python server API.

Anyone who can reach this service can run the installed engines. Before allowing access beyond localhost, [set up authentication and rate limits](../specification/server-safety.md#access). A local server can still call a remote recognition service if you select a remote engine.

## Check which models are available {#models}

In the second terminal, change to the directory containing `speech.wav`. These examples use curl 7.76 or later so an HTTP failure returns a nonzero exit code and still shows the response body.

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/health
curl --fail-with-body http://127.0.0.1:8000/v1/models
curl --fail-with-body http://127.0.0.1:8000/v1/capabilities/faster-whisper/tiny
```

Health returns `{"status":"ok"}` when the service responds. Find `faster-whisper/tiny` in the `key` field of a model record. When [building a URL](../specification/server-api.md#3-rest-endpoints), encode each part and keep the slash. The capabilities response describes the class. For this upload look for `batch.supported`. The first request that uses the model can still fail if the plugin cannot load it.

## Send a file {#form}

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/transcribe \
  -F 'model=faster-whisper/tiny' \
  -F 'file=@speech.wav'
```

The `@` asks curl to read the file on the client. The server receives its bytes. On success, read `result.text` in the JSON response. Look in `result.diagnostics` for changes to the audio or request. The `model` field repeats the key you sent.

To ask for segment times, add `-F 'options={"word_timestamps":"segment"}'` if the engine declares that unit. The form field contains JSON text. Spelling the field name incorrectly can leave you with the defaults. Check the [options](../specification/server-api.md#portable-options) and inspect the result.

## Send JSON from Python {#json}

For a small recording you can also put the complete encoded file in a Base64 string. The JSON endpoint ends in `:json`. This client only uses the Python standard library.

```python
import base64
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

audio = base64.b64encode(Path("speech.wav").read_bytes()).decode("ascii")
body = {"model": "faster-whisper/tiny", "audio": audio}
request = Request(
    "http://127.0.0.1:8000/v1/transcribe:json",
    data=json.dumps(body).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)

try:
    with urlopen(request, timeout=120) as response:
        reply = json.load(response)
except HTTPError as error:
    print("Transcription failed with HTTP", error.code)
    raise

result = reply["result"]
print(result["text"])
for notice in result["diagnostics"]:
    print(notice["level"], notice["code"])
```

Base64 adds about a third to the size of the file. The [request limit](../specification/server-safety.md#byte-limits) applies to the full body, including that overhead. A form saves space. If the audio is still arriving, [open a WebSocket](./websocket.md) instead.

## Find the cause of a failed upload {#errors}

Start with the HTTP status and the response's `detail`. For example, a 422 with a list of errors can point to a misspelled option. A 422 with a string can mean the engine understood the option but cannot honor it.

For a 400, check that the audio is valid and that the plugin accepts encoded bytes or a waveform. A path-only engine can handle a local file in Python but cannot take this upload. A 404 can mean the server has no such model. A 413 means the request is too large.

For a 500 or 503 on an upload, ask the operator to check the plugin, settings, and model files on the server. A 500 on [`/openapi.json`](../reference/server.md#openapi-error) can have a separate cause. See the [HTTP status reference](../specification/server-api.md#37-error--http-status-mapping) for each endpoint.

To stop the local server, press Ctrl+C in its terminal.
