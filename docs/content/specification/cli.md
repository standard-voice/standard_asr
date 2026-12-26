---
title: CLI reference
description: Commands, flags, output streams, and exit codes for standard-asr.
---

# Command-line reference {#cli-specification}

Run `standard-asr` with no arguments to print help and exit 0. Use `-h` or `--help` after a command to see its syntax. Spell out long flags. The parser rejects abbreviations.

## 1. Commands {#1-commands}

Use a model key from `standard-asr list` wherever a command takes `MODEL`. A key such as `faster-whisper/tiny` selects one preset. Use lowercase in the engine ID. The CLI normalizes runs of dots, hyphens, and underscores in that ID to a single hyphen. The key `example/` selects an engine's default preset. You can also look it up as `example`. This only works when the plugin registered a default.

| Command | Flags |
| --- | --- |
| [`list`](#standard-asr-list) | `--strict-discovery`, `--on-conflict`, `--json` |
| [`show MODEL`](#standard-asr-show-enginemodel) | `--strict-discovery` |
| [`transcribe MODEL AUDIO`](#standard-asr-transcribe-enginemodel-audio) | `--strict-discovery`, `--config`, `--set`, `--options`, `--json` |
| [`status MODEL`](#standard-asr-status-enginemodel) | `--strict-discovery`, `--config`, `--set`, `--require-ready`, `--json` |
| [`pull MODEL`](#standard-asr-pull-enginemodel) | `--strict-discovery`, `--config`, `--set`, `--refresh`, `--json` |
| [`prepare MODEL`](#standard-asr-prepare-enginemodel) | `--strict-discovery`, `--config`, `--set` |
| [`cache`](#standard-asr-cache---ensure) | `--ensure` |
| [`serve`](#standard-asr-serve) | `--host`, `--port`, `--log-level` |
| [`doctor`](#standard-asr-doctor) | None |
| [`compliance entrypoints`](#standard-asr-compliance-entrypoints) | `--strict-discovery`, `--no-instantiate`, `--quiet` |
| [`compliance run [MODEL ...]`](#standard-asr-compliance-run-enginemodel-) | `--strict-discovery`, `--quiet`, `--include-bridge`, `--bridge-timeout` |

### Global flags {#global-flags}

Put `--debug` before the command, as in `standard-asr --debug show faster-whisper/tiny`. It prints a traceback to stderr when the command handles an exception, including failures handled inside a command such as missing server dependencies.

Argument errors are reported by the parser before a command runs. They print usage without a traceback. When an exception chain contains a Pydantic `ValidationError`, the CLI prints a sanitized summary in place of the traceback. This keeps Pydantic from repeating input values. A failed check or a nonzero status based on a report can have no exception to trace.

### Discovery and engine configuration {#shared-flags}

Discovery reads installed entry points. By default, it warns about invalid names and skips them. It also warns if two distributions claim the same engine ID. `--strict-discovery` rejects either problem, even when it affects a different model from the one you selected. See [IC.2](./init-config.md#ic-2) for the naming rules.

The four commands that take `--config` construct an engine. Supply a JSON object such as `--config '{"device":"cpu"}'`. Use `--set KEY=VALUE` to add or replace individual fields. The CLI applies all the `--set` values in order after reading `--config`, regardless of where the flags appear. The last value for a key wins.

`--set` splits at the first `=` and passes the value as a string. The engine's configuration can convert a string such as `"5"` to an integer. Use `--config` for arrays and objects. For example, `--set default_candidate_languages='["en","zh"]'` passes a single string and fails validation for a list field. The Python CLI treats an empty `--config ''` as omitted. Pass `{}` for an empty object.

Keep credentials out of shell history. For engines that read environment settings, use `STANDARD_ASR_<ENGINE>__<FIELD>`. Explicit fields take precedence. [IC.4](./init-config.md#ic-4) describes name conversion, which fields accept JSON, and which fields cannot come from the environment.

`--set strict=false` selects best-effort handling of unsupported request parameters. It has no effect on discovery. A bare `--strict` is invalid.

### `standard-asr list` {#standard-asr-list}

List model keys in sorted order without importing the plugins. A listing does not establish that the plugin loads, understands this version of the protocol, or has its weights.

For duplicate keys, `--on-conflict warn_keep_first` keeps the first entry found. This is the default. `--on-conflict replace` keeps the last. Both warn. The choice applies only to this listing. Resolve conflicts before selecting a model in another command.

`--json` prints the same array of `ModelInfo` records as [`GET /v1/models`](./server-api.md#32-get-v1models). Each record contains `key`, `engine_id`, and `model_name`. A default preset has `model_name` equal to `""`. An empty registry yields `[]` and exit 0.

### `standard-asr show MODEL` {#standard-asr-show-enginemodel}

Inspect the selected class without constructing the engine. The CLI prints the model key, engine ID, model name, module, attribute, and entry point value. It then prints three documents in order.

1. Declared capabilities, as returned by `Capabilities.to_protocol_dict()` and `GET /v1/capabilities/{model}`. Every present capability node and container below the root has a derived `supported` flag. The root and `constraints` have none. An absent mode is `null`. See [C R6](./capabilities.md#c-r6).
2. Declared metadata, as returned by `DeclaredEngineMetadata.to_protocol_dict()` and `GET /v1/metadata/{model}`.
3. The JSON Schema for `config_type`, as returned by `GET /v1/config-schema/{model}`. An engine without a configuration type gets an explicit notice.

If the class cannot load, `show` reports capabilities as unavailable, omits the rest, and exits 1. If the protocol version is incompatible, it stops after the identity lines and exits 2.

A missing declaration, capabilities supplied as a plain dictionary, invalid metadata, or an unavailable configuration schema can appear as a note in the corresponding section. The CLI continues with the remaining sections and can exit 0. Use `compliance entrypoints` to check declarations.

The CLI encodes each document before printing its heading. If a document contains a set, `NaN`, infinity, or anything else the JSON encoder rejects, the command names the failed document on stderr and exits 1. Earlier documents stay on stdout. The failed document and all later ones are absent.

### `standard-asr transcribe MODEL AUDIO` {#standard-asr-transcribe-enginemodel-audio}

Transcribe one local audio file in batch mode. `AUDIO` is a path. A URL string is also interpreted as a path. For other input types, use Python.

`--options` takes a JSON object for this request. For example, `--options '{"language":"en"}'` requires support for overriding the language at runtime. The CLI validates the object against `WireRuntimeParams`. Validation messages omit submitted values and mask details for credential fields. It rejects unknown fields, including `provider_params`, even if you set `strict=false`. For the accepted fields see [request parameters](./runtime-parameters.md#rt-3-1) and the [wire format](./server-api.md#portable-options).

The CLI constructs the engine and checks protocol compatibility before transcription. With valid options, it checks artifact status for the request. A Python call to `transcribe()` does not automatically make this extra check.

- When a required artifact is not ready and the engine can acquire it during inference, stderr points to `pull`.
- When readiness is `unknown` and a required artifact is not ready, the CLI also considers the class declaration. If either the requirement or the class allows acquisition during inference, the CLI warns that the request may acquire files.
- If this inspection raises `ArtifactStatusError`, the CLI warns with a sanitized summary and continues. Configuration errors, invalid input, contract violations, and incompatible protocol versions still stop the command.

The CLI finalizes the result, including any [diagnostics about inconsistent text and segments](./transcription-result.md#tr-1). It prints `result.text` by default. `--json` prints the full `TranscriptionResult`, including diagnostics. See [output and exit codes](#2-output-conventions) before processing the result in a script.

### `standard-asr status MODEL` {#standard-asr-status-enginemodel}

Inspect inference artifacts without acquiring them, loading weights, or transcribing. The engine uses its default artifact context, preferring batch mode when available. Use Python's `ArtifactContext` to check a specific mode or request.

A valid report exits 0, even if a required artifact is missing or its state is unknown. With `--require-ready` the command exits 0 only for `ready` or `not_applicable`. Any other readiness value gives exit 1. Both modes print the report.

`--json` prints the full `ArtifactReport`. Read `requirements` for individual states, locations the engine can disclose, blockers, and actions. See [Inference artifacts](../reference/artifacts.md).

### `standard-asr pull MODEL` {#standard-asr-pull-enginemodel}

For each artifact that is not ready, the command checks whether the configured engine can acquire it now. It attempts all eligible artifacts, including optional ones. The command never transcribes, accepts terms, signs in, or opens a browser for you. It prints any actions you need to take.

An ordinary `pull` does not check whether a ready branch or tag has changed. `--refresh` adds all unblocked mutable sources to the work, including ready ones. A pinned revision, digest, operator path, or installed asset needs no refresh. It can still be a target of ordinary acquisition. See the [download policy](./download-policy.md#refresh-policy).

`--json` prints the final `ArtifactReport` when the engine returns one. A raised error can leave stdout empty. Progress, warnings, and completion messages go to stderr in either format.

- Exit 0 means the operation succeeded and every required artifact is ready. Optional artifacts that remain unavailable produce warnings. An error during an attempted acquisition can still fail the operation, even for an optional artifact.
- Exit 2 covers required operator action and disabled downloads. It also covers `--refresh` with downloads disabled and any mutable source present.
- Exit 1 covers other unready required artifacts, a failed or busy acquisition, unsupported acquisition of a required artifact, and failures in status inspection or progress reporting.

### `standard-asr prepare MODEL` {#standard-asr-prepare-enginemodel}

Call the optional `prepare()` hook to check warm-up in the current process. Use `pull` to acquire persistent artifacts. No warmed-up instance survives the CLI process.

If the engine omits the hook or inherits the default `EngineBase` implementation, the command reports that there is nothing to warm up and exits 0. It never substitutes a transcription. A hook must be synchronous, take no required arguments, and return `None`. A non-callable hook, a coroutine, required parameters, or a wrong return value is an engine fault. See [IC.11](./init-config.md#ic-11).

### `standard-asr cache` {#standard-asr-cache---ensure}

Print the path to the Standard ASR cache. Add `--ensure` to create it if necessary. An engine can use its own directory or a native library's cache. See [cache selection](./download-policy.md#3-cache-location).

### `standard-asr serve` {#standard-asr-serve}

Start the FastAPI [reference server](./server-api.md). Install the `server` extra first. The defaults are `--host 127.0.0.1`, `--port 8000`, and `--log-level info` for Uvicorn.

If the port is in use, choose another with `--port` and update the client URL. On startup failure Uvicorn can exit the process with its own status. A script that launches the server should treat any nonzero exit as failure.

The server uses lenient discovery and accepts no discovery flags. It has no built-in authentication. Before exposing it beyond localhost, put it behind a reverse proxy that [authenticates clients and limits request rates](./server-safety.md#access).

### `standard-asr doctor` {#standard-asr-doctor}

Check whether the installed plugins and core can share a NumPy version. The command reads distribution metadata. It does not install packages, resolve a complete environment, or test binary compatibility. See [DEP.5](./dependencies.md#dep-5) and an [example report](../installation.md#compare-requirements).

The exact check uses `SpecifierSet.is_unsatisfiable()` in `packaging` 26.1 or later. With an older version the command can find a version that satisfies the constraints. Failing to find one leaves the question open.

Exit 0 means the analysis completed without a conflict or there are no plugins to check. Exit 1 means the tool reported a conflict or could not finish its analysis. Missing `packaging`, missing core metadata or an undecided version range can prevent a conclusion. Check the original declarations before reinstalling anything. In particular, the comparison of NumPy 1.x and 2.x can misread `!=2.*` as `<2`. See the [known limits](./dependencies.md#doctor-limitations) and the [Python report fields](../reference/cli.md#DoctorReport).

### `standard-asr compliance entrypoints` {#standard-asr-compliance-entrypoints}

Check the installed entry points, factories, class declarations, and, by default, instances. `--no-instantiate` skips construction and all instance checks. The command still imports plugin code.

Class checks include protocol compatibility, capabilities, the plugin's own metadata declaration, its artifact requirements, both synchronous artifact method signatures, and the necessary `EngineBase` overrides. The command never calls `artifact_status()` or `acquire_artifacts()`. See [AR.10](./artifact-lifecycle.md#ar-10).

By default the command calls factories that accept no arguments. For an engine with no streaming capability, it also calls `start_transcription()` without arguments. The engine must raise `UnsupportedFeatureError`. The check never enters a returned session.

An empty registry and a collision between distributions claiming one engine ID both fail compliance. With `--strict-discovery` this command records `entrypoint_invalid` on discovery failure and retries leniently to check the remaining entries. The report still fails with exit 1. `--quiet` hides report warnings.

### `standard-asr compliance run [MODEL ...]` {#standard-asr-compliance-run-enginemodel-}

Run the entry point checks and additional behavioral checks. Without model keys, check all discovered models. Selecting keys limits the engine checks. It does not suppress registry-wide issues. The command can construct the same engine once for each pass.

Use test credentials if a connection could incur charges. The default checks deliberately call public methods with requests a compliant engine can handle without loading weights or running inference. A defective plugin could run real inference, including a billable call.

#### What the checks exercise {#probe-honesty}

In addition to the batch-only refusal check above, the command tests two behaviors.

- It calls `transcribe()` with one silent sample and another engine's `provider_params` type. Both strict and best-effort engines must reject it with `InvalidProviderParamError`.
- For a streaming engine, the check looks for an unsupported request parameter or constraint. If it finds one, it tries `start_transcription()`. A strict engine must reject that parameter. A best-effort engine must disclose the change in session diagnostics. The check does not enter the session. It skips the call with `gating_probe_skipped_billable` on a best-effort engine that only streams results from whole audio, where the call could start inference.

The command names two checks you still need to run in Python. Use [`check_event_sequence`](../reference/compliance.md#check_event_sequence) on recorded streaming events and [`check_transcription_result`](../reference/compliance.md#check_transcription_result) on a batch result. The CLI has neither recording.

#### Testing the synchronous interface {#bridge-check}

`--include-bridge` also checks `SyncSession` for streaming engines. It can open a real, billable connection. The check establishes a session, opens it through the synchronous interface, ends input without sending audio, reads to a terminal event, and checks shutdown.

`--bridge-timeout SECONDS` requires `--include-bridge`. Supply a finite positive number. The default is 5.0 seconds. Session establishment and the subsequent synchronous run each get the full duration. It also limits each bridged lifecycle call. A timeout can mean slow setup or teardown. Try a larger value before diagnosing a deadlock. Python callers use `check_sync_bridge(..., timeout=...)`.

An unsupported session or an engine with neither incremental input nor a recommended format can yield a passing `sync_bridge_not_applicable` warning. An engine that claims incremental input but recommends no usable format fails the check.

When the engine recommends a format, the CLI passes it as `audio_format`. If an engine declares incremental input but rejects that call with `UnsupportedFeatureError`, the check fails with `sync_bridge_raised`. The CLI does not retry [without a format](../engine-authors/compliance.md#managed-format).

#### Reading a compliance report {#compliance-report}

A skip leaves behavior unverified. Factories with required arguments and factories that raise `ConfigurationRequiredError` because settings are absent skip instance checks. Other configuration failures fail compliance.

Both compliance commands report warnings and errors on stdout. `--quiet` hides report warnings and leaves errors, information, and the verdict visible. An unknown key supplied to `compliance run` gives an `unknown_model` issue. An error in any report gives exit 1. Unlike `compliance entrypoints`, `compliance run --strict-discovery` stops with exit 2 if discovery itself fails.

One model's failure must leave the others their checks. A factory failure can appear as `entrypoint_factory_failed` in the entry point pass and `engine_construction_failed` in the instance pass. An unexpected check failure appears as `engine_check_crashed` or `compliance_check_crashed`, respectively. The per-model handlers let `KeyboardInterrupt` and `SystemExit` propagate.

## 2. Output and exit codes {#2-output-conventions}

Text is the default. The CLI writes results to stdout and command errors to stderr. A compliance report is a result and includes its own failure details. Status markers are plain ASCII, such as `[OK]`, `[FAIL]`, `[WARN]`, and `[INFO]`.

Log records belong on stderr. The Python `serve` command has a known exception to this rule. With the default log level Uvicorn can write access logs to stdout. For example, a successful `GET /v1/health` can produce an access log line. Avoid parsing the server process's stdout as response data.

The CLI sets stdout and stderr to UTF-8 when the streams allow reconfiguration. A host that replaces or locks a stream must supply a suitable encoding. The CLI does not silently replace transcript characters.

In text mode, `transcribe`, `status`, and `pull` send result or report diagnostics to stderr. With `--json` the diagnostics appear once, inside the JSON on stdout. Separate progress and advisory messages can still appear on stderr.

### Interpreting failures {#exit-codes}

Check the command-specific rules above first, especially for compliance, `doctor`, and `status --require-ready`. For a command acting on a selected model, the general rules are as follows.

| Exit | Meaning | Examples |
| --- | --- | --- |
| `0` | The command completed successfully | A valid status report, a completed transcription |
| `1` | Execution or engine failure | A plugin that cannot load, an invalid return type, a transcription failure |
| `2` | A problem the caller can correct | Invalid flags, an unknown key, bad audio, unsupported options, incompatible protocol versions, missing credentials |

The CLI treats `ConfigError` as a configuration problem even if the engine defers validation until transcription. A server client does not supply that configuration, so [HTTP errors](./server-api.md#37-error--http-status-mapping) can differ.

A `ValueError` from parsing `--options` gives exit 2. A `ValueError` from engine execution gives exit 1. This includes failures while looking up a plugin attribute such as `prepare` or `declared_capabilities`, an internal validation failure, and `InvalidProviderParamError`, which a CLI user cannot cause through `--options`. An `EngineContractError`, `FactoryLoadError`, or `TranscriptionError` also gives exit 1.

An engine that reports an internal failure as `ConfigError` can mislead this classification. The registry also wraps a Pydantic validation error escaping a factory as a configuration error. Use compliance checks to find construction failures when no arguments are supplied.
