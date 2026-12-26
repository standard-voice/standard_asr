---
title: Settings and request options
description: Decide which choices belong to the preset, the engine instance, or a single recording. Read credentials and map validated options to a recognizer.
---

# Configure an engine and handle requests {#configuration}

Choose the model with the [entry point](./plugin-entry-points.md#naming-rules). Put choices that last for the engine's lifetime in its configuration. Put choices that can change from one recording to the next in `RuntimeParams`.

For example, a device and an API key belong to the instance. An application can set a default language when it creates that instance and request a different language for one recording. The engine must declare whether it accepts that override.

## Read settings once {#settings}

Give each engine a `BaseConfig` subclass. Match the `engine` field to its normalized engine ID. Set the engine class's `config_type` to that subclass so applications can [build a form](../app-developers/settings.md) before they have credentials.

If you omit `config_type`, the registry returns `None` from `config_schema()`. The server returns `{}` and compliance reports `missing_config_type`. The engine instance still needs [its own validated settings](./compliance.md#configuration) in `self.config`.

This standalone example uses a fake key and a private mapping in place of the process environment.

```python
from typing import Literal

from pydantic import SecretStr

from standard_asr.engine import BaseConfig, secret_field


class ServiceConfig(BaseConfig[Literal["my-service"]]):
    engine: Literal["my-service"] = "my-service"
    api_key: SecretStr = secret_field(default=...)
    region: str = "east"
    tags: list[str] = []


environment = {
    "STANDARD_ASR_MY_SERVICE__API_KEY": "example only",
    "STANDARD_ASR_MY_SERVICE__REGION": "north",
    "STANDARD_ASR_MY_SERVICE__TAGS": '["interviews", "calls"]',
}
config = ServiceConfig.from_env("my-service", environ=environment, region="west")
assert config.region == "west"
assert config.tags == ["interviews", "calls"]
assert config.public_dump()["api_key"] != "example only"
```

In a constructor that accepts `**settings`, use `self.config = ServiceConfig.from_env("my-service", **settings)`. Defer file access, device initialization, and network calls until the [appropriate operation](../specification/init-config.md#ic-9).

An explicit value wins, even `None`. Leave out the key to try the environment, then the field default. `from_env` raises `ConfigurationRequiredError` when the only problems are missing required top-level settings that the environment can supply. Other validation failures raise `ConfigError`. A malformed explicit value never falls back to a default.

The variable name has two underscores between the normalized engine ID and the field name. Use the field name even if the constructor accepts an alias. `engine` comes from the preset. Neither `strict` nor `allow_private_urls` reads the environment.

- Scalars receive the raw string. Use JSON for lists, mappings, and nested models. A field such as `str | list[str]` is ambiguous and fails at class definition.
- Use string aliases or `AliasChoices` of strings. A nested `AliasPath` cannot map to a single field. For structured input, declare a submodel.
- Reject unknown fields at every level. A nested Pydantic model needs `model_config = ConfigDict(extra="forbid")`. A plain dataclass or `TypedDict` can inherit this policy. A Pydantic dataclass needs its own configuration.

See [IC.4](../specification/init-config.md#ic-4) for normalization, collisions, and JSON parsing.

## Keep credentials out of reports {#credentials}

Declare each credential as a top-level `SecretStr` or `SecretBytes` field with `secret_field`. For an optional key, use `api_key: SecretStr | None = secret_field()`. Keep a public address or region in a plain field.

Use `public_dump()` for a JSON representation with secrets masked. A saved mask cannot restore the original key. Ask for it again or omit the field so `from_env` can read it. The default Python `model_dump()` can still contain secret objects that expose the value through `get_secret_value()`.

Use `reveal_dump()` only at the call to a library that needs the raw credentials. Never log it or `env_overrides()`. Keep secrets out of other fields, exception messages, and diagnostics. If a validator copies the key to a plain string, the mask on the original field cannot protect the copy.

The schema must describe all the data a dump can emit. Declare concrete types throughout. Use a normal property for a derived value. The config class rejects computed fields, custom serializers, `SerializeAsAny`, untyped containers, `Any`, `object`, and excluded fields, including in nested models. [IC.3](../specification/init-config.md#ic-3) describes the checks and the limits of redaction.

## Match declarations to behavior {#capabilities}

Declare the maximum the preset can deliver in `declared_capabilities`. Set `batch` and `streaming` separately. If the instance can do less, override the [`effective_capabilities` property](../reference/engine-base.md#EngineBase.effective_capabilities). Return a narrower tree. Leave the class declaration intact for other instances.

For example, suppose a model can time segments on its own and needs an aligner to time words. Declare both units on the class. Without the aligner, keep `batch.word_timestamps.supported=True` and set `granularities=["segment"]` on the instance. An [application that checks the units](../app-developers/request-options.md#timestamps) can still offer subtitles. Verify `engine.declared_capabilities.covers(engine.effective_capabilities)` in each configuration.

Use the class specified for each node, such as `LanguageOverrideCapability` for `language.runtime_override`. It supplies the role automatically. A caller can request a feature such as `diarization`. A trait such as `streaming_input` describes behavior. Constraints describe limits, such as the number of phrases. See the [complete list of paths and roles](../specification/capabilities.md#c-3-2).

If `selectable_languages` is nonempty, supply a `default_language` from that list, even for a single language. `LanguageConfigMixin` supplies the field. Set its value in your subclass or require one from the caller. Add the [device, download, or credential fields](../specification/init-config.md#ic-5) only if they apply to your engine.

## Pass request options to the recognizer {#request-params}

`EngineBase` checks the request against the instance's capabilities before calling `_transcribe` or `_start_transcription`. Use the parameters the hook receives. Reading the original request again could restore an option the core dropped or miss a replacement prompt.

- For a declared language selection, use the resolved `language` and `candidate_languages`. If you implement the protocol directly, follow [LANG R1–R4](../specification/language-selection.md#lang-r1) for both modes.
- Apply `prompt` and `phrase_hints` as separate inputs. [RT R4](../specification/runtime-parameters.md#rt-r4) explains when the core can turn hints into a prompt.
- Enable speaker labeling when `params.diarization is not None`. If the recognizer always labels speakers, also declare `diarization.always_on`.
- Declare every timestamp granularity you can deliver. An engine that always returns segment times supports `segment` even if it has no switch for that. Run word alignment only for `word`. Leave `words=None` on a `segment` request.

The core checks what you declared. Test that each accepted option changes the native call or that the model already supplies what the application requested.

## Publish an engine-specific option {#provider-params}

For a choice with no standard field, publish your own concrete `ProviderParams` subclass. This example maps a search width to the decoder's `beam` argument.

```python
from pydantic import Field

from standard_asr import InvalidProviderParamError
from standard_asr.engine import ProviderParams, RuntimeParams


class SearchParams(ProviderParams):
    beam_size: int = Field(ge=1)


def decoder_options(params: RuntimeParams) -> dict[str, int]:
    options = params.provider_params
    if options is None:
        return {}
    if type(options) is not SearchParams:
        raise InvalidProviderParamError("Expected SearchParams.")
    return {"beam": options.beam_size}


request = RuntimeParams(provider_params=SearchParams(beam_size=3))
assert decoder_options(request) == {"beam": 3}
```

Set `provider_params_type: ClassVar[type[ProviderParams] | None] = SearchParams` on the engine and call `decoder_options(params)` in the hook. `EngineBase` already checks the exact type. Even a subclass or an object from another engine with identical fields fails with `InvalidProviderParamError`, including in best-effort mode. Keep `extra="forbid"` and never declare the base class itself.

Publish this type as part of your Python package. Applications can read its schema with `SearchParams.model_json_schema()` or `GET /v1/params-schema/{model}`. Only the Python interface accepts the object. If you advertise an experimental feature, use an [`x_<vendor>_<feature>` node](../specification/capabilities.md#c-r4) with an explicit role. Use `provider_params` to request it and check its limits in your plugin.
