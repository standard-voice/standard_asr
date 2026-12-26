---
title: Audio inputs
description: Send a file, encoded bytes, a waveform, or a remote reference and check whether an engine can use it.
---

# Pass audio to an engine {#audio-inputs}

If you have a recording on disk, pass the path directly. If you already have samples, pass the array and its actual sample rate. For microphone chunks, use a [streaming session](./streaming.md).

## Start with the file you have {#local-files}

Run these examples in order with the model from the [first transcription](../quickstart.md). Use a small mono 16-bit PCM WAV file named `speech.wav` to try them all.

```python
from pathlib import Path

from standard_asr import discover_models

engine = discover_models().create("faster-whisper/tiny", device="cpu")
recording = Path("speech.wav")
result = engine.transcribe(recording)
print(result.text)
for diagnostic in result.diagnostics:
    print(diagnostic.code, diagnostic.message)
```

A string or path object means a local file. The standard layer can pass the path to an engine that reads files, read the encoded bytes, or decode the file to a waveform. It prefers those routes in that order. Once it chooses a route, a decoding failure ends the request.

For large recordings, prefer the path. Converting to bytes or samples can still load the entire recording into memory. Check the engine's `properties.max_file_size` in bytes and `properties.max_audio_duration` in seconds. Either can be `None`. A small compressed file can expand to a large array.

## Check whether an engine accepts an upload {#can-accept}

An upload often arrives as the bytes of a complete file. An engine that accepts only paths cannot read those bytes directly. Standard ASR never creates a temporary file to make that work.

```python
from standard_asr import AudioBytes
from standard_asr.audio.negotiation import can_accept

payload = recording.read_bytes()
upload = AudioBytes(payload)
accepted = engine.properties.accepted_input
print("Accepts an upload:", can_accept(upload, accepted))
```

`can_accept()` checks the input type. It does not inspect the contents, check size or access, or test the available decoders. Use `negotiate()` from the same module if you need the conversion plan. [AI R3](../specification/audio-input.md#ai-r3) lists every route.

### Encoded bytes and Base64 {#encoded-audio}

In an application that receives an upload, use the payload you already have. For a service that supplies Base64, wrap the encoded string. Here is how to construct that input from the same recording.

```python
import base64

from standard_asr import AudioBase64

encoded = AudioBase64(base64.b64encode(payload).decode("ascii"))
```

Pass `upload` or `encoded` to `transcribe()`. Passing the bytes alone also works. For Base64, always use `AudioBase64`, including for a data URI such as `data:audio/wav;base64,` followed by the payload. A bare string is a path.

If the engine needs samples, even WAV bytes in memory can require [additional decoders](../installation.md#audio-extra). Passing encoded bytes straight to an engine avoids decoding in the standard layer. It also bypasses Python's sample rate check. If the engine requires a particular rate, check the source before sending it. See [AI R7.1](../specification/audio-input.md#ai-r7-1).

## Supply a waveform {#waveforms}

An array does not carry a sample rate. Give the rate in Hz, measured at the source. For example, passing 48,000 samples from a 48 kHz recording with the value `16000` would make one second look like three.

```python
from standard_asr import AudioArray
from standard_asr.audio.loader import decode_audio

samples, rate = decode_audio(recording)
waveform = AudioArray(samples, rate)
print(rate, samples.shape)
```

`decode_audio()` reads the native sample rate and mixes to mono by default. Use `target_channels=None` to keep the channels. If you need a specific output rate before calling an engine, `load_audio()` returns just the resampled array. See the [loader comparison](../reference/audio.md) and [decoding dependencies](../installation.md#audio-extra).

Pass `waveform` or the pair `(samples, rate)` to `transcribe()`. For an array without a rate, the default strict mode raises `AudioProcessingError`. In best-effort mode the library can assume 16 kHz and issue `assumed_sample_rate`. Fix the missing rate at the source.

Use normalized `float32` samples between −1 and 1. A mono waveform has shape `(frames,)`. For several channels, put channels last, as in `(frames, 2)` for stereo. Direct array input can preserve multiple channels. When converting an array to WAV bytes for an engine, the library mixes to mono and quantizes to 16 bits. Cast `float16` to `float32` first to avoid [a full-scale conversion error](../specification/audio-input.md#ai-r4).

### Raw PCM is a sequence of samples {#pcm}

The bytes from a microphone may contain no file header. For signed 16-bit little-endian mono PCM, decode the samples with `pcm16_decode()`. The following example gets the same kind of bytes by reading a PCM WAV file without its header.

```python
import wave

from standard_asr.audio.wire import pcm16_decode

with wave.open("speech.wav", "rb") as source:
    if source.getnchannels() != 1 or source.getsampwidth() != 2:
        raise ValueError("Use a mono 16-bit PCM WAV recording.")
    raw = source.readframes(source.getnframes())
    audio = AudioArray(pcm16_decode(raw), source.getframerate())
```

An integer array cannot go directly into `AudioArray`. If you already have a NumPy `int16` array, convert it with `values.astype("float32") / 32768.0`. For live audio, check the [wire format](./streaming.md#opening-a-session) and feed the bytes in that format.

## Give an engine a remote reference {#remote-audio}

There are two distinct ways to refer to remote audio. Check support without contacting either service.

```python
from standard_asr import AudioStorageUri, AudioUrl

url = AudioUrl("https://media.example.com/speech.wav")
obj = AudioStorageUri("s3://example-bucket/speech.wav")
print(can_accept(url, accepted), can_accept(obj, accepted))
```

For `AudioUrl`, the engine or its service fetches the recording. The standard layer checks the initial HTTPS URL and, by default, rejects hosts that resolve to private or other nonpublic addresses. The fetcher must also check redirects. See [URL restrictions](../specification/audio-input.md#ai-r5). Treat signed URLs as credentials.

For `AudioStorageUri`, the engine must support that storage service and have credentials to read the object. Construction checks the scheme. It cannot verify permission. See the [accepted storage schemes](../specification/audio-input.md#ai-r5-2).

If neither route is supported, supply local audio or choose another engine. The standard layer does not download the recording for you. An unavailable route raises `IncompatibleAudioInputError` with `provided`, `accepted`, and `hint`. See [troubleshooting](./errors.md).
