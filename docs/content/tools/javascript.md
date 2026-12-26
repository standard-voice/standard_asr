---
title: Transcribe from JavaScript
description: Send a recording and a live stream to the same server from Node.js. Apply caption corrections and tell a failed stream from a finished one.
---

# Transcribe from JavaScript {#javascript}

Try the same recording two ways. Over HTTP you upload one WAV file and get a transcript. Over WebSocket you send the samples as they arrive and update a caption each time the recognizer revises it.

The two clients use Node.js 24 with no additional packages. Only the server needs Python. Both examples run on one machine and use the English model included with PocketSphinx.

## Start the server {#server}

Follow [Install the English example](../two-engines.md#english) and [Try a recording](../two-engines.md#sample). Download the file with the names of three cards as `speech.wav`. Stop before the model picker.

In the same terminal, with the virtual environment still active, install the server and audio extras from the checkout. Start the server and leave it running.

```bash
python -m pip install "./standard_asr[audio,server]"
standard-asr serve
```

Use a second terminal in the directory containing `speech.wav`. [Protect the service](../specification/server-safety.md#access) before allowing access beyond your machine.

If someone else runs the server, ask for its address, version, model keys, and accepted audio formats. Both 0.1.1 and the development version use `/v1`. Only the development version sends [`stable_text` in caption updates](../upgrade.md#events).

## Upload the WAV file {#upload}

Save this as `upload.mjs`. The first request lists the installed models. The second checks whether the selected model accepts live input. The last sends the entire file, including its WAV header, for a batch transcription.

```js
import { readFile } from "node:fs/promises";

const base = "http://127.0.0.1:8000/v1";
const model = process.argv[2] ?? "my-engine/live";

async function request(path, options) {
  const response = await fetch(base + path, options);
  if (!response.ok) {
    const error = await response.json();
    console.error(response.status, error.detail);
    process.exit(1);
  }
  return response.json();
}

const models = await request("/models");
console.log(models.map(item => item.key));

const path = model.split("/").map(encodeURIComponent).join("/");
const caps = await request("/capabilities/" + path);
console.log("Live input:", caps.streaming_input.supported);

const file = new Blob([await readFile("speech.wav")], { type: "audio/wav" });
const form = new FormData();
form.set("model", model);
form.set("file", file, "speech.wav");
const { result } = await request("/transcribe", { method: "POST", body: form });
console.log(result.text);
for (const notice of result.diagnostics) console.warn(notice.code);
```

```bash
node upload.mjs
node upload.mjs my-engine/english
```

Look for `eight of spades four of clubs seven of hearts` and an `audio_conversion` diagnostic. Both presets can transcribe a recording. Only `my-engine/live` prints `Live input: true`. For a caption display, also check `streaming_output.supported` for updates during recognition and `streaming.emits_partials.supported` for guesses. A model with no streaming declaration has `streaming: null`.

To display more than the text, inspect [the result fields](../specification/wire-values.md#result). Word and segment times can be unavailable even on a successful request.

The path encodes each part of the key separately. That [preserves a literal `%`](../specification/server-api.md#3-rest-endpoints) in a preset name. The form takes the original key.

Try `node upload.mjs my-engine/unknown`. The capabilities request returns 404, before the program reads the file. Check the printed keys and try again. For a 422, [inspect `detail`](../specification/server-api.md#validation-responses). The example prints errors for local testing. Avoid logging data from real users.

## Keep each caption in place {#captions}

The WebSocket takes raw samples. To simulate a microphone, use [FFmpeg](https://ffmpeg.org/) to extract them from the WAV file. If you send the WAV header too, the recognizer treats those bytes as audio.

```bash
ffmpeg -n -i speech.wav -ac 1 -ar 16000 -f s16le sample.raw
```

Save this block and the next one, in order, as `stream.mjs`. Each `partial` or `final` supplies the full text for one segment. Keep the most recent event for each segment in reading order.

```js
const parts = [];

function revise(event) {
  if (event.type === "supersede") {
    const first = parts.findIndex(p => p.segment_id === event.old_ids[0]);
    if (first < 0 || event.old_ids.some((id, i) => parts[first + i]?.segment_id !== id)) {
      throw new Error("Replacement does not match the displayed captions");
    }
    const slots = event.new_ids.map(segment_id => ({ segment_id }));
    parts.splice(first, event.old_ids.length, ...slots);
    return;
  }
  const index = parts.findIndex(p => p.segment_id === event.segment_id);
  if (index === -1) parts.push(event);
  else parts[index] = event;
}

function caption(finalOnly = false) {
  return parts
    .filter(p => !finalOnly || p.type === "final")
    .map(p => p.text ?? "")
    .join("");
}
```

This recognizer uses one segment. Another can split a sentence even after a `final`. With A, B, C on screen, replacing B with D and E reserves the order A, D, E, C. Even if E arrives first, the empty slot for D stays in place. Appending D and E would put them after C. Keep all spaces in the text.

For work you can cancel, such as translating the start of a sentence, use [`stable_text`](../specification/websocket.md#ws-4-1-4). To style the two parts of a `partial` differently, set `n` to `event.stable_text.length`. Display the stable text followed by `event.text.slice(n)`.

A replacement withdraws the entire segment, including its stable text. A final with `finality: "closed"` can reformat the text or correct the speaker one last time.

## Send the samples and read the replies {#stream}

Append this block to `stream.mjs`. The test recording has one channel of signed 16-bit little-endian PCM at 16 kHz. Each 3,200-byte chunk represents 100 ms of audio. Send the format once, then start sending binary messages without waiting for a reply.

```js
import { readFile } from "node:fs/promises";

const pcm = await readFile("sample.raw");
const model = process.argv[2] ?? "my-engine/live";
const path = model.split("/").map(encodeURIComponent).join("/");
const socket = new WebSocket("ws://127.0.0.1:8000/v1/stream/" + path);
let timer;
let offset = 0;
let done = false;
let lost = false;
let failure;

socket.onopen = () => {
  const audio_format = { encoding: "pcm_s16le", sample_rate: 16000, channels: 1 };
  socket.send(JSON.stringify({ audio_format }));
  timer = setInterval(() => {
    if (socket.readyState !== WebSocket.OPEN) return;
    const chunk = pcm.subarray(offset, offset + 3200);
    if (chunk.length) {
      socket.send(chunk);
      offset += chunk.length;
    } else {
      clearInterval(timer);
      socket.send("end");
    }
  }, 100);
};

socket.onmessage = ({ data }) => {
  const frame = JSON.parse(data);
  if (failure && frame.type !== "diagnostics") return;
  switch (frame.type) {
    case "diagnostics":
      for (const item of frame.diagnostics) console.warn(item.code);
      break;
    case "partial":
    case "final":
    case "supersede":
      revise(frame);
      console.log("Caption:", caption());
      break;
    case "progress":
      break;
    case "error":
      if ("message" in frame || frame.recoverable === false) {
        failure = frame.code || "Transcription failed";
        clearInterval(timer);
      } else if (frame.recoverable === true) {
        console.warn(frame.code);
        if (frame.code === "content_lost") lost = true;
      } else {
        failure = "Invalid recovery flag";
        socket.close();
      }
      break;
    case "done":
      done = true;
      clearInterval(timer);
  }
};

socket.onerror = () => {
  clearInterval(timer);
  failure ??= "Connection error";
};

socket.onclose = () => {
  clearInterval(timer);
  if (failure || !done) {
    console.error(failure ?? "Connection closed before done");
    process.exitCode = 1;
    return;
  }
  const incomplete = lost || offset < pcm.length;
  console.log(incomplete ? "Incomplete:" : "Result:", caption(true));
};
```

Run `node stream.mjs`. Watch the `Caption` lines change. The last line keeps only surviving finals. The streamed result may differ from the upload. In one run PocketSphinx got all three cards right in the upload but missed “four of clubs” in the stream.

The client prints `Incomplete` if it still had samples to send when recognition ended or if the engine reported `content_lost`. Even `Result` cannot tell you that the engine processed every sample. The server sends no receipt for individual chunks.

## Try a failed stream {#failure}

Run `node stream.mjs my-engine/english`. The server sends `unsupported` because this preset needs a complete recording. The socket can close with code 1000 in both runs. Only the successful transcription has a `done` event.

The client stops sending on a terminal event but keeps reading. [Diagnostics](../specification/websocket.md#ws-4-1-2) can follow `done`. The script prints their codes as they arrive. If you store the diagnostics, replace any previous `diagnostics_truncated` summary with the latest one. Adding their counts together would count the same problems twice.

The client closes the connection if the engine sends an error without a boolean recovery flag. See [both error formats](../specification/websocket.md#ws-4-2).

These programs assume a short clip and a responsive local server. For longer jobs, set timeouts, limit queued audio, and check [message and session limits](../specification/websocket.md#ws-4-4). For an actual microphone, send its samples as you capture them.
