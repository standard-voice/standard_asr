<a name="lazy-loading--download-control"></a>

# Review when a plugin loads or downloads a model

A user can browse an installed model, run a compliance check, or ask for a transcription. Only some of those operations should start work that needs a network, a GPU, or disk space. When reviewing a plugin, identify the first operation that can incur each cost.

## Scope

Use this note to review changes to a plugin registered under `standard_asr.models`. [Construction and warm-up](../../content/specification/init-config.md), [artifact operations](../../content/specification/artifact-lifecycle.md), and the [download policy](../../content/specification/download-policy.md) define the contract. The [artifact design record](./model-management.md) explains why checking local state and acquiring a file are separate operations.

<a name="current-vs-target-behaviour"></a>

## What changed since the proposal

The original table, labeled “Feb 2025”, described plugins that might download weights during construction. It proposed skipping construction by default in compliance checks. The project instead requires constructors to avoid file access, model loading, accelerator setup, and network use. Callers can construct an engine and inspect its requirements before deciding whether to acquire files.

The old example checked download permission before trying to use cached files. That would reject a valid offline installation. It also used `DiscoveryError` for missing weights. See [the original draft](https://github.com/standard-voice/standard_asr/blob/4a70a91e54f23b2230e36dcab463e513631fee92/docs/internal/feat_plan/lazy-load.md) for the proposal as written.

## Environment toggle

Use `allow_downloads()` from `standard_asr.engine` before each network transfer for inference artifacts. The helper reads the environment on each call. An unset switch permits downloads. An empty value disables them with a warning. The [policy](../../content/specification/download-policy.md) lists every accepted spelling and explains which directory wins.

Setting `STANDARD_ASR_ALLOW_DOWNLOAD=0` leaves local work available. It cannot prevent a cloud service from receiving audio or an application from fetching a URL. A deployment that requires no outside connections needs a separate network policy.

## Plugin author checklist

- Listing model keys should work before importing your plugin. Importing the class to inspect its declarations should leave the model unloaded.
- Keep `__init__` free of side effects, even for an engine that has no credentials yet. Validate settings there. Leave filesystem inspection to `artifact_status()`.
- Inspect without acquiring or loading. If inspection would require inference or a remote query, preserve the uncertainty in the report.
- Keep downloads in the operation that requested them. Check native library options too. A library can contact its server to resolve a mutable revision even when the weights are cached.
- When converting an existing plugin, preserve entry point names. Document what used to happen in the constructor, what runs on the first request, and any change to installation or version requirements.

<a name="example-pattern-pseudocode"></a>

### Example with a local file

The [offline exercise](../../content/engine-authors/model-files.md) uses one small file. Run it with downloads disabled. The plugin can still create a local file during explicit acquisition. The example checks that the file was missing, becomes ready, and needs no further work. The temporary directory disappears when the block ends.

## Application developer guidance

Run `standard-asr compliance entrypoints --no-instantiate` to skip calls to the factories. The command still imports plugin code. Drop `--no-instantiate` to include construction. There is no `--instantiate` flag. A passing report alone cannot establish offline behavior.

For deployment, [acquire the required files](../../content/app-developers/model-files.md) under the account that runs the engine. Test with that account, configuration, and network policy. If the engine offers `prepare()`, call it in the process you want to warm up. A standalone CLI process cannot leave another process's GPU memory initialized.

## Operational notes

If a required file is missing and the engine cannot proceed with warm-up or inference, raise `ArtifactUnavailableError`. If an explicit acquisition cannot complete or an allowed implicit acquisition fails, raise `ArtifactAcquisitionError`. Before choosing a reason, check [which requirements are blocked](https://standard-voice.github.io/standard_asr/docs/specification/artifact-lifecycle/#ar-5). Keep `DiscoveryError` for problems with discovery and factory loading.

If you log the start or end of a transfer, identify the model and operation. Keep credentials and signed URLs out of log messages. Use progress callbacks for an application that displays progress.

## Testing expectations

Use a local fixture and a simulated transfer. Start with an empty directory. Record filesystem and network calls through discovery, import, and construction. Check that inspection reports the missing file without creating it.

With downloads disabled, try using a complete cache, an incomplete cache, and a missing file that only a network request can supply. Check for a blocked transfer and confirm that the native library made no requests. Test refresh separately for a mutable source.

Then permit downloads, count the simulated transfers, and check the final report. Repeat with a transfer failure and a failed final inspection. Confirm that the application can tell which step failed.

<a name="summary"></a>

## Record what the user can run offline

In the plugin README, name the first call that can download files and the first one that can send audio to a service. If the engine can use a local cache, explain how to populate it and how to recognize an incomplete installation.
