---
title: Model discovery
description: List presets, inspect a plugin, create an engine, and check model keys.
api_module:
  - standard_asr.plugins.discovery
  - standard_asr.contract.identifiers
---

# Model discovery

Start with [`discover_models()`](#discover_models). Each registry reflects one scan of the active Python environment. To choose a model in an application, follow [find and use a model](../app-developers/discover-and-use.md).

| Registry call | Imports the plugin | Calls the factory |
| --- | --- | --- |
| `names()`, `keys_by_engine()`, `spec()` | No | No |
| `get_factory()`, `engine_class()`, `config_schema()` | Yes | No |
| `create()` | Yes | Yes, if the initial checks pass |

An import can run code. Only install plugins you trust. Use [`config_schema`](#ModelRegistry.config_schema) to discover settings before constructing an engine. A plugin with an unreadable factory return annotation can fail this lookup even if [`create`](#ModelRegistry.create) succeeds.

## Check a key without installing a plugin

This example supplies entry points in memory. No module named `example` needs to exist. The two spellings of the engine ID normalize to the same key, so the duplicate policy selects one entry. Both point to the same provider in this test.

```python
from importlib.metadata import EntryPoint

from standard_asr import EntrypointValidationError, discover_models
from standard_asr.plugins.discovery import ENTRYPOINT_GROUP

entries = [
    EntryPoint(name=f"{name}/Base", value="example:Engine", group=ENTRYPOINT_GROUP)
    for name in ("my_engine", "my-engine")
]
registry = discover_models(entries, strict=True)
assert registry.names() == ["my-engine/Base"]
assert registry.spec("my-engine/Base").declared_engine_id == "my_engine"
assert registry.keys_by_engine("MY_ENGINE") == registry.names()
try:
    registry.spec("MY_ENGINE/Base")
except EntrypointValidationError:
    print("Use a lowercase engine ID in a model key.")
else:
    raise AssertionError("The uppercase key passed validation.")
```

A warning about the duplicate key is expected. Strict discovery rejects different providers claiming the same engine ID, even for different presets. For the declaration syntax and factory requirements, see [register a plugin](../engine-authors/plugin-entry-points.md).
