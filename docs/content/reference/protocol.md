---
title: Protocol checks
description: Validate an engine's protocol version or check the result of a synchronous method.
api_module:
  - standard_asr.contract.protocol_version
  - standard_asr.runtime.protocol_boundary
---

# Protocol checks

[Creating an engine through the registry](./discovery.md#ModelRegistry.create) checks compatibility. If you load an engine yourself, call [`standard_asr.require_engine_protocol(engine)`](./interface.md#require_engine_protocol) before using it. The functions here let you check a version string or inspect the result of one method.

## Check a version string

Use the protocol version declared in `engine.properties.protocol_version`. A plugin's package version follows its own release schedule. The version in an HTTP path identifies the wire API.

```python
from standard_asr import ProtocolCompatibilityError
from standard_asr.contract.protocol_version import (
    PROTOCOL_FEATURE_ARTIFACT_LIFECYCLE,
    parse_protocol_version,
    require_protocol_feature,
    require_supported_protocol,
)

assert parse_protocol_version("0.1.0") == (0, 1, 0)
try:
    require_supported_protocol("0.1.0")
except ProtocolCompatibilityError as exc:
    assert exc.protocol_version == "0.1.0"
else:
    raise AssertionError("This core accepted an incompatible engine.")

require_protocol_feature("0.2.0", PROTOCOL_FEATURE_ARTIFACT_LIFECYCLE)
```

The first version is well formed but the core requires a newer plugin. The second version includes the artifact methods. Check the [model's declaration](./properties.md#ArtifactDeclaration) to see whether the model uses those methods to manage any files. [AR.1](../specification/protocol-version.md#ar-1) defines compatibility and the order of the checks.

## Check a method's result

Use [`require_sync_result`](#require_sync_result) when your code calls a synchronous plugin method directly and relies on its return type. For instance, [`prepare()`](../specification/init-config.md#ic-11) returns `None`. With `expected_type=None` the check would accept a string here.

```python
from standard_asr import EngineContractError
from standard_asr.runtime.protocol_boundary import require_sync_result, sync_result_defect

require_sync_result(None, "prepare", expected_type=type(None))
try:
    require_sync_result("ready", "prepare", expected_type=type(None))
except EngineContractError as exc:
    print(exc)
else:
    raise AssertionError("prepare() returned a string.")

problem = sync_result_defect("no", expected_type=bool)
assert problem is not None and problem.kind == "wrong_type"
```

[`sync_result_defect`](#sync_result_defect) gives you a description you can include in a report. Choose one check per result. Both checks can close a coroutine.
