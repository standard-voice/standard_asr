---
title: Engine configuration
description: Load engine settings from Python, JSON, or environment variables and export them without the credentials.
api_module: standard_asr.runtime.config
---

# Engine configuration

An engine keeps one configuration for its lifetime. To see which fields a preset accepts, call [`registry.config_schema(key)`](./discovery.md#ModelRegistry.config_schema). For options that can change between recordings, see [request parameters](./params.md).

## Two uses of `strict`

This engine takes a batch size at construction. The JSON document supplies `"2"` as a string. Pydantic normally converts the string to an integer. The document's `strict` field controls the engine's handling of unsupported requests.

```python
from typing import Literal

from pydantic import ValidationError
from standard_asr.engine import BaseConfig, CredentialsConfigMixin


class ServiceConfig(BaseConfig[Literal["demo"]], CredentialsConfigMixin):
    engine: Literal["demo"] = "demo"
    batch_size: int = 1


document = '{"batch_size": "2", "strict": false}'
config = ServiceConfig.model_validate_json(document)
assert config.batch_size == 2 and config.strict is False
```

Pass `strict=True` to the validation method itself to reject that conversion. A JSON number passes, and the engine can still accept unsupported options with a diagnostic.

```python
try:
    ServiceConfig.model_validate_json(document, strict=True)
except ValidationError as error:
    assert error.errors()[0]["loc"] == ("batch_size",)
else:
    raise AssertionError("The validator accepted a string as an integer.")

config = ServiceConfig.model_validate_json('{"batch_size": 2, "strict": false}', strict=True)
assert config.strict is False
```

## Read and export settings

An engine author can use [`from_env`](#BaseConfig.from_env) to read settings from the process environment. Pass a mapping to test the lookup in isolation. This example uses a fake key. The environment can supply a credential, but only the caller or the configuration class can set the request policy.

```python
from standard_asr.runtime.config import SECRET_MASK, env_var_name

values = {
    env_var_name("demo", "api_key"): " example ",
    env_var_name("demo", "strict"): "false",
}
config = ServiceConfig.from_env("demo", environ=values)
assert config.strict is True
assert config.api_key is not None
assert config.api_key.get_secret_value() == " example "
assert config.public_dump()["api_key"] == SECRET_MASK
```

Use [`public_dump()`](#BaseConfig.public_dump) for display. When restoring the configuration, remove the masked field first. Otherwise the mask can become the actual key, overriding the environment.

```python
saved = config.public_dump()
saved.pop("api_key")
restored = ServiceConfig.from_env("demo", environ=values, **saved)
assert restored.api_key == config.api_key
```

See [configure an engine](../engine-authors/configuration.md#settings) and the [credential rules](../specification/init-config.md#ic-3).
