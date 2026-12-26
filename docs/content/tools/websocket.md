---
title: Stream audio over WebSocket
description: Send a WAV recording in chunks, read updates while sending, and distinguish a completed transcript from a closed connection.
---

# Stream audio to the local server {#stream}

Use one connection per recording. Send the audio format as JSON text, the samples as binary messages, then `end` as text. Read replies while sending. The server can wait for audio before it sends its first reply.

If your server runs `standard-asr==0.1.1`, check [the event format change](../upgrade.md#events) before using this client. Both versions use `/v1`.

This client uses Python 3.11 or later, the `websockets` library from the `server` extra, and Standard ASR's helpers for handling caption updates. To build a client without Python, [try the Node.js example](./javascript.md).

[Start the local server](./http.md#start) in one terminal. In another, activate the same environment. Only the server loads the engine.

## Choose the format {#audio-format}

For `faster-whisper/tiny` use a short [16 kHz mono WAV recording](../app-developers/streaming.md#convert) with 16-bit PCM samples. For another engine, check `streaming_input.supported` in [its capabilities](./http.md#models). Ask the operator about the required sample rate and encoding. The capabilities response omits both.

Save both Python blocks below in order as `stream_client.py`. The first sends only the samples. Use `readframes` to skip the WAV header. Its size varies because WAV files can include extra information such as the name of the encoder.

```python
import asyncio
import json
import wave
from collections.abc import Awaitable, Callable

from websockets import connect
from websockets.exceptions import ConnectionClosed

from standard_asr import TranscriptionEvent
from standard_asr.runtime.streaming import StreamReducer, reduce_event


async def send_audio(
    send: Callable[[str | bytes], Awaitable[None]], source: wave.Wave_read
) -> bool:
    try:
        while chunk := source.readframes(1600):
            await send(chunk)
            await asyncio.sleep(0)  # Let the reader run between sends.
        await send("end")
        return source.tell() == source.getnframes()
    except ConnectionClosed:
        return False  # The reader checks why the connection ended.
```

The second block checks the format before opening the connection. The reader prints each temporary caption and uses `StreamReducer` to assemble the final result. The server sends events and diagnostics. It does not send a separate final result object.

```python
async def transcribe(filename: str):
    url = "ws://127.0.0.1:8000/v1/stream/faster-whisper/tiny"
    fmt = {"encoding": "pcm_s16le", "sample_rate": 16000, "channels": 1}
    order: list[str] = []
    texts: dict[str, str] = {}
    reducer = StreamReducer()
    done = False
    lost = False
    failure = None

    with wave.open(filename, "rb") as source:
        if source.getparams()[:3] != (1, 2, fmt["sample_rate"]):
            raise ValueError("Use 16 kHz mono WAV with 16-bit PCM samples.")

        async with connect(url) as socket:
            await socket.send(json.dumps({"audio_format": fmt}))
            async with asyncio.TaskGroup() as tasks:
                sender = tasks.create_task(send_audio(socket.send, source))
                async for message in socket:
                    frame = json.loads(message)
                    if frame["type"] == "diagnostics":
                        for notice in frame["diagnostics"]:
                            print(notice["level"], notice["code"])
                        continue
                    if failure is not None:
                        continue
                    if frame["type"] == "error":
                        if "message" in frame:
                            failure = frame["code"]
                            sender.cancel()
                            continue
                        if not isinstance(frame.get("recoverable"), bool):
                            failure = "Invalid recovery flag"
                            sender.cancel()
                            break

                    event = TranscriptionEvent.model_validate(frame)
                    reducer.add(event)
                    if event.is_content:
                        reduce_event(order, texts, event)
                        print("Caption", "".join(texts.get(key, "") for key in order))
                    elif event.type == "error":
                        if event.recoverable:
                            print("Stream warning", event.code)
                            lost |= event.code == "content_lost"
                        else:
                            failure = event.code
                    elif event.type == "done":
                        done = True
                    if event.is_terminal:
                        sender.cancel()

    if failure is not None:
        raise RuntimeError(f"Transcription failed ({failure}).")
    if not done:
        raise RuntimeError("The connection closed before transcription finished.")
    sent_all = not sender.cancelled() and sender.result()
    return reducer.result(), lost or not sent_all


if __name__ == "__main__":
    result, incomplete = asyncio.run(transcribe("speech.wav"))
    print("Incomplete" if incomplete else "Result", result.text)
    for notice in result.diagnostics:
        print(notice.level, notice.code)
```

Run `python stream_client.py`. The `Caption` lines show the full display after each update. Replace the display with the returned text at the end. In particular, the last partial may never become final. See [caption updates](../app-developers/caption-updates.md) for a replay that includes a `supersede`.

## Change the request {#options}

Include `options` in the first message. For example, if the model accepts a language override, send `{"audio_format": fmt, "options": {"language": "en"}}` through `json.dumps`. After that first message, **any text message ends input**. You cannot change options in the middle of a connection.

## Check how the connection ended {#end}

A normal socket close alone cannot tell you whether transcription succeeded. The script waits for `done` and keeps reading until the server closes because the last diagnostics can follow the terminal event. It prints diagnostics as they arrive. When storing diagnostics, replace any previous `diagnostics_truncated` summary with the newest one.

The server can finish while your client is still sending. The script prints `Incomplete` if the sender stops early, the WAV file contains fewer frames than its header declares, or the engine reports lost audio. Finishing the send confirms only what the client sent. The server does not acknowledge individual chunks.

A server error has `message` and `code`. For example, `unknown_model` means the server could not find that key. An engine error event has `recoverable`. The script checks for a boolean before the Python model can convert a string like `"true"` to `True` or fill in a missing value. A recoverable `content_lost` means the server can continue but some audio is missing. Keep the warning with the transcript. See both [error formats](../specification/websocket.md#ws-4-2).

For a long recording or a remote deployment, check the [server and transport limits](../specification/websocket.md#ws-4-4). Apply your own connection and job timeouts. Protect access to the [WebSocket route](../specification/server-safety.md#access) along with HTTP.
