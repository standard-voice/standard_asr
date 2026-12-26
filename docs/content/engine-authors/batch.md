---
title: Connect a batch recognizer
description: Add a second preset to the test plugin, give it a waveform, and return a transcript that applications can use.
---

# Connect a batch recognizer {#batch}

A batch engine receives a recording in one call and returns one `TranscriptionResult`. Implement the synchronous `_transcribe` method. Keep the public `transcribe` method from `EngineBase` so the core can check options, convert audio, and attach diagnostics.

## Try a local recognizer {#example}

Start with the [two files from the first plugin](./adapt-an-asr-system.md). Leave the test preset in place and add `my-engine/english`. It uses the American English model that ships with [PocketSphinx](https://github.com/cmusphinx/pocketsphinx). This example runs locally and needs no separate model download.

For the complete implementation, see [`my_engine.py`](https://github.com/standard-voice/standard_asr/blob/main/docs/examples/pocketsphinx/my_engine.py). That version removes the fixed response and combines the batch and [live](./streaming.md#live-example) presets. You can [run it in a model picker](../two-engines.md) without copying the code.

Use CPython 3.13 on a platform with a wheel for PocketSphinx 5.1.1, such as Linux on x86-64. If pip reports no matching distribution, check the Python version and the [available wheels](https://pypi.org/project/pocketsphinx/5.1.1/#files). If you already have a recognizer, skip to [the input you receive](#audio-you-receive).

In `pyproject.toml`, replace the `dependencies` line in `[project]` with this one.

```toml
dependencies = ["standard-asr>=0.2.0.dev0,<0.3", "pocketsphinx==5.1.1"]
```

Add the second key under `[project.entry-points."standard_asr.models"]`.

```toml
"my-engine/english" = "my_engine:English"
```

Append these classes to `my_engine.py`. This recognizer has a fixed language. Remove automatic detection and the language override from its declarations.

```python
class EnglishProps(MyProps):
    model_name: str = "english"
    selectable_languages: list[str] = ["en"]
    detectable_languages: list[str] = []


class English(MyEngine):
    properties: ClassVar[BaseProperties] = EnglishProps()
    declared_capabilities: ClassVar[Capabilities] = Capabilities(batch=BatchCapabilities())

    def _transcribe(self, prepared: PreparedAudio, params: RuntimeParams) -> TranscriptionResult:
        from standard_asr import AudioProcessingError, TranscriptionError
        from standard_asr.audio.wire import pcm16_encode

        samples = prepared.array
        if samples is None or prepared.sample_rate != 16000:
            raise EngineContractError("Expected a 16 kHz waveform.")
        if samples.ndim != 1:
            raise AudioProcessingError("Pass a mono waveform with shape (frames,).")
        if samples.size == 0:
            return TranscriptionResult(text="", duration=0.0)
        pcm = pcm16_encode(samples)
        try:
            from pocketsphinx import Decoder

            decoder = Decoder()
            decoder.start_utt()
            decoder.process_raw(pcm, full_utt=True)
            decoder.end_utt()
            hypothesis = decoder.hyp()
        except Exception as exc:
            raise TranscriptionError("PocketSphinx could not decode the recording.") from exc

        return TranscriptionResult(
            text=hypothesis.hypstr if hypothesis is not None else "",
            duration=len(samples) / prepared.sample_rate,
        )
```

In the same virtual environment, reinstall the package. Save a [short test recording](../two-engines.md#sample) as `speech.wav`. You can also use your own mono 16 kHz, 16-bit PCM recording.

```bash
python -m pip install --only-binary=pocketsphinx .
standard-asr compliance run my-engine/english
standard-asr transcribe my-engine/english speech.wav
```

Compare the transcript with the recording. An empty waveform returns empty text without invoking the decoder. A nonempty recording can also yield an empty string if the decoder finds no words. It supplies no segments or timestamps. If you still see `example_fixed_text`, check the selected key and the target of the new entry point.

PocketSphinx 5.1.1 provides `Decoder` in a compiled extension without type information. If a strict type checker reports an unknown type, run `python -c "from pocketsphinx import Decoder"` in the same environment to check that Python can load it.

If the transcript looks wrong, run the same clip through the recognizer directly. Keep the model, language, and decoding settings the same. If the two results differ, compare the actual samples, sample rate, channel order, and any padding passed to the decoder. If both miss the same words, try a second recording with a known transcript before changing the plugin.

The example creates a decoder per call. If you reuse one, decide how to isolate concurrent requests and reset state after a failure. Keep model loading out of `__init__`. [IC.9 and IC.11](../specification/init-config.md#ic-9) explain when to load and warm up.

## Read prepared audio {#audio-you-receive}

Declare the formats you can consume in `properties.accepted_input`. Use `prepared.kind` to select the payload if you accept several.

| `InputKind` | Field on `PreparedAudio` |
| --- | --- |
| `ARRAY` | `array` of `float32` samples and `sample_rate` in Hz |
| `ENCODED_FILE` | `path` to a file |
| `ENCODED_BYTES` | `data` with an optional `container` hint |
| `FETCHABLE_URL` | `url` for the recipient to fetch |
| `STORAGE_URI` | `storage_uri` to resolve with your provider |

The core can convert inputs when it knows a path between formats. It [forwards remote references](../app-developers/audio.md#remote-audio) without fetching them. An engine that accepts a file directly must decode it or pass it to a recognizer that can.

A waveform can have shape `(frames, channels)` when the application supplies an array. Check the shape before sending bytes to a mono decoder. Interleaving two channels would double the apparent duration. `pcm16_encode` clips and rounds the waveform to signed 16-bit little-endian PCM.

Keep errors specific. Check the input before calling the recognizer. Wrap failures of the model or its service in `TranscriptionError` and keep the cause with `raise ... from exc`. Report an absent required model through the [artifact API](../reference/artifacts.md). Returning empty text for a failed call makes it look like silence.

## Assemble segments and words {#segment-text-and-whitespace}

If you return segments, build `text` by joining their texts in reading order with no separator. Keep a needed space inside one of the segments. For example, `["Hello", ",", " world", "!"]` gives `"Hello, world!"`. In Chinese, `["今天", "天气", "很好。"]` needs no spaces. Trimming every segment breaks languages that need them.

Keep each space on the channel that needs it. If channel 0 says `"Hello"` and `" world."` around channel 1's `" Yes."`, the conversation reads `"Hello Yes. world."`. Moving the space before `"world."` to the end of `" Yes."` preserves the conversation but leaves channel 0 with `"Helloworld."`. Test both views. Each channel uses the same segment values and order as its part of the full recording.

If any segment has a `words` list, even `[]`, also provide the flat list on the result. Copy those words in segment order with their original speaker labels. Apply the same rule to each channel. When you cannot place words reliably in segments, supply only the flat list. The words need not join to the transcript. See [TR.3 and TR.4](../specification/transcription-result.md#tr-3) for timing and ordering.

Check for `text_segments_mismatch` and `flat_words_missing` in `result.diagnostics`. The base reports these problems and can fill some missing lists. It cannot detect a missing space or a wrong word in a list you supplied. Run `check_transcription_result` on recorded results and compare with expected text. [CLI compliance checks](../specification/cli.md#probe-honesty) alone have no recording to inspect.

## Add data an application can read {#wire-visible-values-extra-diagnostics}

Use `extra` for provider details and diagnostics for changes or limitations the caller should know about. Keep credentials and decoder objects out of both. Every value must fit in JSON, including finite numbers and objects with string keys. This also applies to segments, words, and streaming events.

```python
from standard_asr.engine import TranscriptionResult, to_json_value

alternatives = ["turn left", "turn right"]
result = TranscriptionResult(
    text=alternatives[0], extra={"alternatives": to_json_value(alternatives)}
)
```

`to_json_value` converts a Pydantic model to its JSON representation. It also lets a type checker accept a typed list here. The receiving model still validates the value. For diagnostics, `emit_diagnostic` already handles a model in `provided` or `effective`. See [TR.1](../specification/transcription-result.md#result-json) for the exact limits.
