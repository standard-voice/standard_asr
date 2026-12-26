---
title: Language selection
description: Normalize tags, choose the request language, and limit automatic detection.
api_module: standard_asr.contract.language
---

# Language selection

Set [`RuntimeParams.language`](./params.md#RuntimeParams.language) to choose a language for one call. To build a language menu, list the engine's [`selectable_languages`](./properties.md#BaseProperties.selectable_languages). A second list, [`detectable_languages`](./properties.md#BaseProperties.detectable_languages), tells you what the engine can recognize when the selection is `"auto"`.

## Check a list of candidates

[`RuntimeParams.candidate_languages`](./params.md#RuntimeParams.candidate_languages) can restrict automatic detection. With `None`, the request inherits the configured list. An empty list clears that restriction for this request. Supplying candidates alone never turns on detection.

```python
from standard_asr.contract.language import effective_candidate_languages


def resolve(candidates: list[str] | None, *, supported: bool = True):
    return effective_candidate_languages(
        "auto",
        candidates,
        default_candidates=["ja"],
        candidate_supported=supported,
        detectable_languages=["ja", "en-US"],
        max_count=2,
        strict=True,
    )


assert resolve(None) == (["ja"], [])
assert resolve([]) == (None, [])
assert resolve(["EN_us", "ja", "en-US"]) == (["en-US", "ja"], [])

languages, changes = resolve(["en-US"], supported=False)
assert languages is None
assert [change.code for change in changes] == ["candidate_languages_ignored"]
```

Even in strict mode, the last call leaves detection unrestricted. If your application must limit detection, check `engine.supports("batch.language.candidate_languages")` before the call. For a live session, use the `streaming.` prefix. See [LANG R3](../specification/language-selection.md#lang-r3) for the order of checks.

The runtime can accept a more specific requested language than the engine lists, such as `en-US` when `en` is selectable. This [lookup rule](../specification/language-selection.md#lang-r4) applies to language selection. Candidate tags have to match the detectable list after normalization.
