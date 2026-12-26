---
title: Ask for model settings
description: Build a form from a plugin’s JSON Schema, collect a credential without echoing it, and create an engine with the values the user provided.
---

# Ask for settings before loading a model {#settings}

An application can find a plugin that it has never seen before. How does it know whether to ask for a device, an API key, or neither?

Call [`registry.config_schema(key)`](../reference/discovery.md#ModelRegistry.config_schema) for the selected model. It imports the plugin and checks the engine protocol version. It can answer before you construct an engine, even if the constructor requires a credential.

The schema describes how to configure the engine. It cannot tell you which values the user has already supplied elsewhere or which features the configured instance supports. A [`FactoryLoadError`](./errors.md#when-each-exception-fires) here can mean the plugin declares a field that JSON Schema cannot describe.

## Try a terminal form {#example}

This program is for someone configuring a trusted plugin on their own computer. It keeps `engine`, `strict`, and `allow_private_urls` under application control. On a server, the operator should decide which settings a caller may change. In particular, a valid path in a schema does not give a remote user permission to choose files on the host.

Save this as `settings.py` in the environment from [First transcription](../quickstart.md) or [Try two engines](../two-engines.md).

```python
import json
import sys
import warnings
from getpass import GetPassWarning, getpass
from typing import Any

from standard_asr import ConfigError, ConfigurationRequiredError, StandardASR, discover_models


def ask(schema: dict[str, Any]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    required = schema.get("required", [])
    for name, field in schema.get("properties", {}).items():
        if name in {"engine", "strict", "allow_private_urls"}:
            continue
        label = name + (" *" if name in required else "")
        if field.get("secret") or field.get("writeOnly") or field.get("format") == "password":
            with warnings.catch_warnings():
                warnings.simplefilter("error", GetPassWarning)
                answer = getpass(f"{label} (hidden): ")
        else:
            types = {item.get("type") for item in field.get("anyOf", [field])}
            if "string" in types and types <= {"string", "null"}:
                answer = input(f"{label} (text): ")
            else:
                raw = input(f"{label} (JSON): ")
                if raw:
                    values[name] = json.loads(raw)
                continue
        if answer:
            values[name] = answer
    return values


def configure(key: str) -> StandardASR:
    registry = discover_models(strict=True)
    schema = registry.config_schema(key)
    if schema is None:
        print("This plugin has no settings schema. Trying its defaults.")
        return registry.create(key)
    values = ask(schema)
    return registry.create(key, **values)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Pass a model key from standard-asr list.")
    try:
        engine = configure(sys.argv[1])
    except GetPassWarning:
        raise SystemExit("Use a terminal that can hide password input.") from None
    except json.JSONDecodeError:
        raise SystemExit("Enter valid JSON or leave the field blank.") from None
    except ConfigurationRequiredError:
        raise SystemExit("Check for missing credentials or other required settings.") from None
    except ConfigError:
        raise SystemExit("Check the values and the plugin's configuration instructions.") from None
    print("Configured", engine.properties.model_id)
```

Run `python settings.py faster-whisper/tiny`. Enter `cpu` for `device`. Press Enter at the other prompts, including the optional `hf_token`. Expect `Configured faster-whisper/tiny`. If you installed the example plugin too, run `python settings.py my-engine/english`. It has no device or token prompt.

“Configured” means that you created an engine. A service can still need a key when you send the first recording. [Handle configuration errors](./errors.md#setup) on that call too.

The form takes ordinary text for string fields. For a JSON prompt, use a value such as `2` for `cpu_threads` or `true` for `local_files_only`. For a credential, the program asks for hidden input. It stops if the terminal would echo it.

## Decide what to submit {#values}

A star marks a field listed under `required` in the schema. A plugin that uses [`from_env()`](../reference/config.md#BaseConfig.from_env) can still fill a missing value from its environment. Pressing Enter omits the field, so the plugin can use its environment or default. Sending `None` explicitly could override both. This small form cannot enter a literal empty string or explicitly clear a text field.

For a graphical form, use `title` and `description` for labels and help. Show `enum` values as choices and handle nullable fields, arrays, and references such as `$ref`. Use the input names in the schema, including any aliases. Have the plugin validate the submitted values. [Check the instance](./discover-and-use.md#5-check-capabilities-before-relying-on-a-feature) before offering options for a recording.

## Keep credentials private {#secrets}

A [credential field](../specification/init-config.md#credential-output) declares `secret: true`, `writeOnly: true`, and `format: password`. Give it a blank password control. Never fill it with a masked value from `public_dump()`. The plugin could accept that mask as the new credential. Keep credentials in a separate secret store and supply them again when needed.

Do not log form values or a raw validation traceback. [Configuration errors](./errors.md#setup) can include rejected input in the exception chain. Use [`log_exception_safely()`](../reference/redaction.md#log_exception_safely) with a message that contains no user input.

An operator can also read the [configuration schema over HTTP](../specification/server-api.md#361-get-v1config-schemamodel). The reference server has no endpoint for submitting engine settings. Supply credentials on the server before starting it. The transcription endpoint accepts [request options](./request-options.md) for one recording.
