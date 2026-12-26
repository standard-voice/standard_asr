---
title: Python exceptions
description: Choose an exception to catch, inspect its fields, and distinguish a missing setting from an invalid one.
api_module: standard_asr.contract.exceptions
---

# Python exceptions {#standard_asrcontractexceptions}

Import all the exceptions on this page from `standard_asr`. Catch the most specific type you can handle, then [`StandardASRError`](#StandardASRError) for the rest of this family. See [troubleshooting](../app-developers/errors.md) if you have a symptom or error message.

## Missing or invalid settings

[`ConfigurationRequiredError`](#ConfigurationRequiredError) is a subclass of [`ConfigError`](#ConfigError). A form can ask for a missing value or highlight a value that needs correction. Here the [configuration loader](./config.md#BaseConfig.from_env) receives an empty environment so you can see both outcomes.

```python
from typing import Literal

from standard_asr import ConfigError, ConfigurationRequiredError
from standard_asr.engine import BaseConfig


class WorkerConfig(BaseConfig[Literal["worker"]]):
    engine: Literal["worker"] = "worker"
    workers: int


def check_settings(**settings: object) -> str:
    try:
        WorkerConfig.from_env("worker", environ={}, **settings)
    except ConfigurationRequiredError:
        return "Supply the number of workers."
    except ConfigError as error:
        if error.details and error.details[0].get("loc") == ["workers"]:
            return "Enter an integer for workers."
        raise
    return "Ready"


assert check_settings() == "Supply the number of workers."
assert check_settings(workers="many") == "Enter an integer for workers."
assert check_settings(workers=2) == "Ready"
```

[`StructuredError`](#StructuredError) gives you optional `param`, `hint` and `details` fields. A wrapped validation error can have several entries in `details` and no single `param`. This example looks at the first entry because the form has one setting.

## Errors outside this hierarchy

Pydantic can raise `ValidationError` while your code builds a request. Passing mutually exclusive arguments can raise a built-in `ValueError`. If you also catch `ValueError`, put that handler last. It matches `ConfigError`, `ValidationError` and several other exceptions on this page.

A live session reports failures through [streaming events](../app-developers/session-control.md). The [CLI](../specification/cli.md#exit-codes), [HTTP API](../specification/server-api.md#37-error--http-status-mapping) and [WebSocket API](../specification/websocket.md) have their own error formats.
