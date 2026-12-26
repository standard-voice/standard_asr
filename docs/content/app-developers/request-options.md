---
title: Request options
description: Choose a language, ask for timing or speaker labels, and give the recognizer names it might miss.
---

# Choose options for one recording {#request-options}

Pass a `RuntimeParams` object with the audio. The next call on the same engine uses its usual settings again. This example uses the model and file from the [first transcription](../quickstart.md). It assumes you know the recording is in English.

```python
from standard_asr import RuntimeParams, discover_models

registry = discover_models()
key = "faster-whisper/tiny"
engine = registry.create(key, device="cpu")

request = RuntimeParams(language="en")
result = engine.transcribe("speech.wav", request)
print(result.text)
```

You can also pass `request` to `await engine.transcribe_async("speech.wav", request)`. For [live audio](./streaming.md), pass `params=request` when opening the session. Check the `streaming.` capabilities in that case. The `batch.` capabilities below apply to recordings.

## Choose a language or let the engine detect it {#language}

Omit `language` to use the engine's default. To set it for one recording, check `engine.supports("batch.language.runtime_override")` first. Even setting it to the same value as the default counts as an override.

Pick from `engine.properties.selectable_languages`. An empty list means the engine has no language setting. A request can be more specific than a listed language. For example, `"en-US"` can match `"en"`. The engine receives the full tag, so check the plugin's documentation before relying on regional differences.

If the list includes `"auto"`, you can ask the engine to detect the language. Some engines also let you narrow the search.

```python
from standard_asr.contract.capabilities import CandidateLanguagesCapability

choices = ["en", "es"]
path = "batch.language.candidate_languages"
candidates = engine.declared_capabilities.node_at(path)
can_limit = (
    engine.supports("batch.language.runtime_override")
    and "auto" in engine.properties.selectable_languages
    and engine.supports(path)
    and isinstance(candidates, CandidateLanguagesCapability)
    and (candidates.constraints is None or len(choices) <= candidates.constraints.max)
    and set(choices).issubset(engine.properties.detectable_languages)
)
if can_limit:
    request = RuntimeParams(language="auto", candidate_languages=choices)
else:
    print("This model cannot restrict detection to English and Spanish.")
```

Candidates must match detectable languages exactly after normalization. The instance can set a lower [limit on the number of candidates](../specification/language-selection.md#lang-r3) than the class declares. Pass `[]` to clear a configured list for this request. Candidates have no effect with a fixed language. During detection, an unsupported list can produce `candidate_languages_ignored` even in strict mode. If the restriction matters, check for that diagnostic before accepting the result.

## Get word or segment times {#timestamps}

The field is called `word_timestamps` even when you want one time span per segment. Check the available units. A model that times segments may have no way to time individual words.

```python
from standard_asr import WordTimestampGranularity
from standard_asr.contract.capabilities import WordTimestampsCapability

path = "batch.word_timestamps"
timing = engine.declared_capabilities.node_at(path)
if (
    engine.supports(path)
    and isinstance(timing, WordTimestampsCapability)
    and "word" in timing.granularities
):
    timed = RuntimeParams(word_timestamps=WordTimestampGranularity.WORD)
    timed_result = engine.transcribe("speech.wav", timed)
    if timed_result.words is None:
        print("No word times returned. Check the diagnostics.")
    else:
        for word in timed_result.words:
            print(word.start, word.end, word.text)
else:
    print("Choose a different model for word times.")
```

The class declaration gives an upper bound. An instance can accept fewer units. Engines that inherit from `EngineBase` expose that narrower list through `engine.effective_capabilities`. Be prepared for `UnsupportedFeatureError` when you send the request.

For [subtitles](./results.md#subtitles), look for `"segment"` and use `WordTimestampGranularity.SEGMENT`. This request leaves `words` unset. The protocol reserves `"char"` but defines no separate character result.

## Find out who spoke {#speakers}

Diarization assigns labels to speakers. If your application can display a transcript without those labels, say when they are unavailable.

```python
from standard_asr import DIARIZE

if engine.supports("batch.diarization"):
    request = RuntimeParams(diarization=DIARIZE)
else:
    print("Speaker labels are unavailable. Showing the transcript only.")
    request = RuntimeParams()
```

`DIARIZE` is a ready-made `DiarizationRequest()`. It takes no speaker count. Omitting the request still allows an engine that always labels speakers to return labels. A particular word can lack a label even when you asked for one. See [how to read speaker labels](./results.md#speakers).

## Help the recognizer with names {#guidance}

A `prompt` gives context. Use `phrase_hints` for specific names or terms. Check `batch.guidance.prompt` and `batch.guidance.phrase_hints` separately. This model accepts both.

```python
meeting = RuntimeParams(
    prompt="The team is reviewing the Acme account.",
    phrase_hints=["Acme", "Riverton"],
)
```

A hint can improve recognition. The engine can still miss the name. To clear hints, use `phrase_hints=[]`. An empty `prompt=""` still asks for prompt support.

If an engine accepts prompts but cannot use a list, you can allow `on_unsupported="degrade_to_prompt"`. The runtime adds the terms to the prompt and reports the change. The combined text still has to fit the [prompt limit](../specification/runtime-parameters.md#prompt-length). The default, `"fail"`, disables this conversion.

## Decide when to continue {#strict}

By default, an unsupported option such as a request for speaker labels raises `UnsupportedFeatureError`. Keep that behavior if a missing feature would make the result unusable.

For optional features, you can create the engine with `registry.create(key, device="cpu", strict=False)`. It can then drop an option or shorten a list and return a transcript. Check `result.diagnostics` for what changed, even with `on_unsupported="fail"`. Malformed input, such as a blank phrase hint, still fails validation. See [errors and diagnostics](./errors.md).

## Use an option specific to one plugin {#provider-options}

Use the plugin's own parameter type. For example, import `FasterWhisperParams` from `std_faster_whisper` and pass `RuntimeParams(provider_params=FasterWhisperParams(beam_size=3))`. This changes how many alternatives the decoder considers.

Remove that object when you switch engines. Passing the wrong type raises `InvalidProviderParamError` even with `strict=False`. Use the normal constructor so Pydantic can check the values before the call. The [HTTP](../specification/server-api.md#portable-options) and [WebSocket](../specification/websocket.md) interfaces reject `provider_params`.
