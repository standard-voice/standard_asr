---
title: Download policy
description: When an engine may fetch files, how it chooses a cache, and what to check before running offline.
---

# Download policy and cache locations {#download-and-lazy-loading-policy}

Engines may download weights and other inference artifacts by default. To prevent an unexpected download on the first transcription, set `STANDARD_ASR_ALLOW_DOWNLOAD=0` in the process that runs the engine.

This setting covers network transfers for inference artifacts. An application can still fetch audio from a URL, and a remote engine can still send audio to a service. A deployment that requires network isolation must enforce it separately.

## 1. How the engine reads the setting {#1-environment-toggle}

`allow_downloads()` reads `STANDARD_ASR_ALLOW_DOWNLOAD` at each call. It strips leading and trailing whitespace and compares the value in lowercase.

| Value | May the engine download? |
| --- | --- |
| Variable absent | Yes |
| `1`, `true`, `yes` | Yes |
| `0`, `false`, `no` | No |
| Anything else, including `on`, a blank value, or an empty string | No. Each read logs a warning with the original value. |

An empty assignment such as `STANDARD_ASR_ALLOW_DOWNLOAD=` therefore disables downloads. Remove the variable or set it to `1` to allow them. An engine can have a stricter setting of its own, such as `local_files_only`.

## 2. What engines must do {#2-expected-engine-behavior}

Import the helpers on this page from `standard_asr.engine`. Before each network transfer, check `allow_downloads()` and any engine-specific restrictions. This includes requests a native library might make while loading a model. The core cannot intercept those requests.

The policy still allows local operations such as reading, copying, extracting, converting, verifying, and loading files. Which operations the engine may perform also depends on the call.

- Construction only captures and checks configuration. An engine must keep its constructor free of file access, network requests, and model loading. See [IC.9](./init-config.md#ic-9).
- `artifact_status()` may inspect local state. It must leave files untouched and avoid network requests, model loading, accelerator initialization, and inference. Report `unknown` when a cheap inspection cannot establish the state.
- `acquire_artifacts()` makes persistent resources available without transcribing audio. If a network restriction alone prevents an otherwise available acquisition, report the `downloads_disabled` blocker.
- `prepare()` warms up the current process. This optional hook must be synchronous and safe to repeat. It obeys the same download restrictions as transcription. An engine that acquires artifacts during inference must declare that behavior. See [IC.11](./init-config.md#ic-11) and [AR.9](./artifact-lifecycle.md#ar-9).

If a missing required artifact prevents warm-up or inference, raise `ArtifactUnavailableError`. If an allowed acquisition fails, raise `ArtifactAcquisitionError`. Reserve `DiscoveryError` for plugin discovery and factory loading. For reasons, reports, and streaming errors, see [AR.8](./artifact-lifecycle.md#ar-8).

### Refreshing a source that can change {#refresh-policy}

A name such as a branch or tag can point to a different revision tomorrow. Looking up the current revision requires a network request even if every file is already in the cache.

If downloads are disabled and any requirement has a mutable source, `acquire_artifacts(refresh=True)` raises `ArtifactAcquisitionError` with `reason="downloads_disabled"`. This check runs before the engine filters out blocked requirements. A request that only involves local, immutable sources can still proceed.

When downloads are allowed, refresh includes every target of an ordinary acquisition plus every unblocked mutable requirement, even one already marked `ready`. It does not force the engine to transfer identical files again. See [AR.4](./artifact-lifecycle.md#ar-4).

## 3. Where the engine looks for files {#3-cache-location}

Engines must choose the first applicable location in this order. `resolve_download_root()` implements the rule.

1. Use an explicit `download_root` from the engine configuration. The helper expands a leading `~` and leaves relative paths relative.
2. Use `STANDARD_ASR_MODEL_DIR`. The helper strips surrounding whitespace, expands a leading `~`, and makes a relative path absolute using the working directory at the time of the call. An empty or whitespace-only value skips this step.
3. Keep the native library's own cache if it has one. With `has_library_default=True` the helper returns `None` at this step. Forward that value to the library so it can reuse files it already has.
4. Use the Standard ASR cache. With no override, `resolve_cache_dir()` chooses the platform default below.

On macOS and Linux the default is `$XDG_CACHE_HOME/standard-asr` when `XDG_CACHE_HOME` is absolute. Otherwise it is `~/.cache/standard-asr`.

On Windows the default is `%LOCALAPPDATA%/standard-asr`. If `LOCALAPPDATA` is absent or empty, the helper uses `~/AppData/Local/standard-asr`. It avoids the roaming `%APPDATA%` profile so that large weights stay off the profile sync path.

`resolve_cache_dir()` also honors `STANDARD_ASR_MODEL_DIR`. It returns a path without creating anything. `ensure_cache_dir()` creates that directory and any missing parents. The CLI equivalents are `standard-asr cache` and `standard-asr cache --ensure`.

A cache path printed by the CLI tells you where the shared cache is. An engine can be using a different location under this policy. Check the engine's artifact report for locations it can disclose. The compliance suite cannot verify where a third-party library actually writes its files.

## 4. Before running offline {#4-operational-guidance}

Use the same model, configuration, cache location, and operating system account for setup and deployment. Replace `faster-whisper/tiny` with an installed model ID.

1. While connected, run `standard-asr pull faster-whisper/tiny`. If a requirement needs manual installation or permission, complete that step and check again.
2. Set `STANDARD_ASR_ALLOW_DOWNLOAD=0` for the application, server, or CI job. Use the same setting for the next check.
3. Run `standard-asr status faster-whisper/tiny --require-ready`. Exit 0 means the required artifacts are ready or the engine has no applicable artifact requirements. This check cannot tell you whether a remote service is reachable or the device can load the model.
4. Try a transcription in the deployment environment. If the application needs warm-up, call `prepare()` on the same instance you use for transcription. A separate `standard-asr prepare` process cannot keep that instance warm.

A later cache eviction can make a previously ready model unavailable. See [Inference artifacts](../app-developers/model-files.md) for the Python checks and [CLI exit codes](./cli.md#2-output-conventions) for script behavior.
