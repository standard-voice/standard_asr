# Standard ASR

[![PyPI](https://img.shields.io/pypi/v/standard-asr?label=PyPI)](https://pypi.org/project/standard-asr/) [![CI](https://github.com/standard-voice/standard_asr/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/standard-voice/standard_asr/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/standard-voice/standard_asr/blob/main/LICENSE)

<!-- Keep old headings reachable on GitHub (name) and PyPI (user-content- IDs). -->
<a name="the-problem"><span id="user-content-the-problem"></span></a>
<a name="why-build-on-standard-asr"><span id="user-content-why-build-on-standard-asr"></span></a>
<a name="who-benefits"><span id="user-content-who-benefits"></span></a>

Standard ASR gives speech recognizers a common interface. A recorder that ships with an English model can offer a Spanish option when someone installs a compatible multilingual plugin. The recorder keeps the same code for sending audio, reading results, and updating live captions.

[Try two engines in one Python application](https://standard-voice.github.io/standard_asr/docs/two-engines/). Run a short recording through PocketSphinx, install faster-whisper, and run the same model picker again. You can see which new models accept Spanish before downloading their weights.

Each [plugin](https://standard-voice.github.io/standard_asr/docs/choose-a-plugin/) supplies an engine and registers one or more presets. The core package contains no recognizer or weights. If you maintain a speech library or service, [write one plugin](https://standard-voice.github.io/standard_asr/docs/engine-authors/adapt-an-asr-system/) to reach Python applications, the CLI, and clients of the HTTP and WebSocket server.

<a name="project-status--design"><span id="user-content-project-status--design"></span></a>

This is an alpha project. The API can change before 1.0. These examples use the development version on `main`. The [installation guide](https://standard-voice.github.io/standard_asr/docs/installation/) explains how it differs from the release on PyPI.

[Documentation](https://standard-voice.github.io/standard_asr/docs/) · [Python API](https://standard-voice.github.io/standard_asr/docs/reference/) · [Specifications](https://standard-voice.github.io/standard_asr/docs/specification/protocol/)

## Quickstart

<a name="installation"><span id="user-content-installation"></span></a>

Use a fresh Python 3.12 virtual environment with Git on your path. Save a short recording as `speech.wav`. You can use [this English sample](https://raw.githubusercontent.com/cmusphinx/pocketsphinx/v5.1.1/test/data/cards/005.wav) of someone naming three playing cards.

This example runs [faster-whisper](https://github.com/standard-voice/std-faster-whisper) locally on the CPU. It needs internet access for installation and the initial model download. See [First transcription](https://standard-voice.github.io/standard_asr/docs/quickstart/) for setup on Windows, macOS, or Linux.

Install the plugin. It installs a compatible version of Standard ASR too.

```bash
python -m pip install "std-faster-whisper @ git+https://github.com/standard-voice/std-faster-whisper.git"
standard-asr list
```

<a name="check-and-acquire-inference-artifacts"><span id="user-content-check-and-acquire-inference-artifacts"></span></a>

Look for `faster-whisper/tiny` in the list. That model key selects the `tiny` preset. Check for the files it needs.

```bash
standard-asr status faster-whisper/tiny
```

If the files are missing, download them from Hugging Face and check again.

```bash
standard-asr pull faster-whisper/tiny
standard-asr status faster-whisper/tiny --require-ready
```

<a name="cli"><span id="user-content-cli"></span></a>
<a name="transcribe"><span id="user-content-transcribe"></span></a>

When `status` reports `ready`, run the recognizer.

```bash
standard-asr transcribe faster-whisper/tiny speech.wav --set device=cpu
```

If the key is missing, the download fails, or the transcript is empty, see [Troubleshooting](https://standard-voice.github.io/standard_asr/docs/app-developers/errors/).

## Python usage

Run this from the directory containing `speech.wav`. Keep the engine to transcribe more recordings with the same settings.

```python
from standard_asr import discover_models

registry = discover_models()
engine = registry.create("faster-whisper/tiny", device="cpu")
result = engine.transcribe("speech.wav")

print(result.text)
for diagnostic in result.diagnostics:
    print(diagnostic.code, diagnostic.message)
```

The result includes the transcript and any diagnostics, such as a change to the sample rate. If you need subtitles, check which timestamps you can request and [export SRT or WebVTT](https://standard-voice.github.io/standard_asr/docs/app-developers/results/).

<a name="discover-capabilities--configuration"><span id="user-content-discover-capabilities--configuration"></span></a>
<a name="faq"><span id="user-content-faq"></span></a>

### Choose another model

A model that works well for Spanish interviews on a newsroom workstation may be too slow on a reporter's laptop. Let reporters try the same clip with the models available to them.

Use `registry.names()` to populate a menu. For the engine you created above, check whether you can request word times and send audio in chunks.

```python
print(registry.names())
print(engine.supports("batch.word_timestamps"))
print(engine.supports("streaming_input"))
```

When the user picks another model, [check its settings](https://standard-voice.github.io/standard_asr/docs/app-developers/settings/) before calling `create()` again. Another plugin may need credentials, reject `device`, or only support recordings. Install only plugins you trust. They run with your application's permissions and may send audio to a service.

Run [`pick.py`](https://standard-voice.github.io/standard_asr/docs/two-engines/#picker) for a working example. The [recorded demo](https://github.com/user-attachments/assets/528f5545-4c79-4a5b-a7fd-562cbf833938) shows an earlier [terminal app](https://github.com/standard-voice/standard-asr-live/tree/339c6460add853b9ef6407ffad9600d1f0d1ded0) that uses an older Python API.

### Stream

One recognizer guesses “Meet at four” and changes it to “Meet at five.” Another waits for the whole sentence. Your caption display can handle both with the same events.

A `partial` updates a guess. A translator could start on `stable_text` (“Meet at ”) if it can undo that work. A `final` settles the segment against new audio. An engine can still replace it with `supersede` or edit it once more when it closes. [Replay a correction](https://standard-voice.github.io/standard_asr/#captions) or [build a live caption display](https://standard-voice.github.io/standard_asr/docs/app-developers/streaming/).

<a name="optional-extras"><span id="user-content-optional-extras"></span></a>
<a name="fastapi-server"><span id="user-content-fastapi-server"></span></a>

## Audio and server options

The core requires Python 3.10 or later, NumPy, and Pydantic. Plugins can have additional requirements. The [optional packages](https://standard-voice.github.io/standard_asr/docs/installation/#optional-extras) add audio decoding and resampling (`audio`) or the reference server (`server`).

Use [HTTP](https://standard-voice.github.io/standard_asr/docs/tools/http/) to send a recording from another process. Use [WebSocket](https://standard-voice.github.io/standard_asr/docs/tools/websocket/) to send live audio to an engine that accepts it. Keep the server on localhost until you have [set up access controls](https://standard-voice.github.io/standard_asr/docs/specification/server-safety/#access).

<a name="nice-idea--but-how-does-a-protocol-with-no-adopters-get-adopted"><span id="user-content-nice-idea--but-how-does-a-protocol-with-no-adopters-get-adopted"></span></a>

## Building an engine plugin

You can write a plugin for a library you already use without changing that library. The [PocketSphinx example](https://standard-voice.github.io/standard_asr/docs/engine-authors/batch/#example) passes samples to the existing decoder and wraps the text in a `TranscriptionResult`.

The [first plugin](https://standard-voice.github.io/standard_asr/docs/engine-authors/adapt-an-asr-system/) fits in two files. It returns a fixed string so you can verify installation and discovery. Next, connect [a batch recognizer](https://standard-voice.github.io/standard_asr/docs/engine-authors/batch/) or [a streaming recognizer](https://standard-voice.github.io/standard_asr/docs/engine-authors/streaming/) and declare the features it supports.

[Install the wheel in a clean environment](https://standard-voice.github.io/standard_asr/docs/engine-authors/plugin-entry-points/) and [run the compliance checks](https://standard-voice.github.io/standard_asr/docs/engine-authors/compliance/). Use real recordings to check recognition quality.

<a name="communication"><span id="user-content-communication"></span></a>

## Contributing

Read the [project goals](https://standard-voice.github.io/standard_asr/docs/goals/), [roadmap](https://github.com/standard-voice/standard_asr/issues/27), and [contribution guide](https://github.com/standard-voice/standard_asr/blob/main/CONTRIBUTING.md). Join the [Zulip discussion](https://standard-voice.zulipchat.com) or [report a problem](https://github.com/standard-voice/standard_asr/issues).

## License

Standard ASR uses the [Apache License 2.0](https://github.com/standard-voice/standard_asr/blob/main/LICENSE). Check the licenses of the plugin and model weights you choose.
