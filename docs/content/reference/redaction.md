---
title: Validation errors and logs
description: Report rejected options to a client and log an exception without printing the raw validation input.
api_module: standard_asr.runtime.redaction
---

# Validation errors and logs

A Pydantic error can include the value that failed validation. If someone pastes an API key into a request, printing the exception may copy it to a log. For a client response, build structured details with [`sanitize_validation_errors`](#sanitize_validation_errors).

```python
from pydantic import ValidationError

from standard_asr.contract.params import WireRuntimeParams
from standard_asr.runtime.redaction import sanitize_validation_errors

try:
    WireRuntimeParams.model_validate({"api_key": "example only"})
except ValidationError as error:
    details = sanitize_validation_errors(error.errors(), loc_prefix=("options",))
    assert details == [
        {"loc": ["options", "api_key"], "type": "extra_forbidden", "msg": "[redacted]"}
    ]
else:
    raise AssertionError("The request accepted a configuration field.")
```

The sender sees which key to remove. The reference server expects credentials in the [engine configuration](./config.md). The client cannot supply them in `options`.

For an operator log, call [`log_exception_safely`](#log_exception_safely) inside the exception handler. Give it a message you control. Passing the exception as a formatting argument can print the original input again. When sharing a report, check for short unknown keys and messages that span several lines. See the [logging rules and current limits](../specification/server-safety.md#operator-logs).
