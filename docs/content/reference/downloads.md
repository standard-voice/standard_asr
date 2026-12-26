---
title: Downloads and cache directories
description: Check permission to fetch model files, choose a cache, and create it when needed.
api_module: standard_asr.runtime.downloads
---

# Downloads and cache directories

Engine authors use [`allow_downloads()`](#allow_downloads) before fetching files. Use [`resolve_download_root()`](#resolve_download_root) to choose a location. To inspect or acquire the files for a model from an application, see [artifact reports](./artifacts.md).

## Which directory wins?

An explicit relative path stays relative. A relative path in `STANDARD_ASR_MODEL_DIR` becomes absolute at lookup time. These examples temporarily set process variables in an isolated test. No directory is created.

```python
import os
from pathlib import Path
from unittest.mock import patch

from standard_asr.engine import allow_downloads, resolve_download_root

settings = {"STANDARD_ASR_MODEL_DIR": "models", "STANDARD_ASR_ALLOW_DOWNLOAD": "0"}
with patch.dict(os.environ, settings):
    assert not allow_downloads()
    assert resolve_download_root(Path("local")) == Path("local")
    assert resolve_download_root(has_library_default=True) == Path.cwd() / "models"

with patch.dict(os.environ, {"STANDARD_ASR_MODEL_DIR": ""}):
    assert resolve_download_root(has_library_default=True) is None
```

In the last case the engine can keep using the underlying library's cache. Call [`ensure_cache_dir()`](#ensure_cache_dir) only when you actually need the Standard ASR cache. Creating a directory during a status check would violate the [download policy](../specification/download-policy.md#2-expected-engine-behavior).
