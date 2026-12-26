# Changelog

This file records changes to the `standard-asr` core package. Each plugin has its own release history. Dated entries follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and identify published versions. The [versioning policy](RELEASING.md#versioning-policy) allows breaking changes in a minor release before 1.0.

## [Unreleased]

If you use 0.1.1, [check your installed plugins and clients](https://standard-voice.github.io/standard_asr/docs/upgrade/) in a separate environment. Update plugins before relying on the new model file checks. Update both ends of a WebSocket connection together. The path still starts with `/v1`, but the messages have changed.

### Added

- Inspect the files a preset needs with `standard-asr status MODEL`. To acquire them without transcribing, run `standard-asr pull MODEL`. Use `--refresh` to check mutable sources again. In Python, `artifact_status()` and `acquire_artifacts()` report individual requirements, readiness, blockers, and actions. Acquisition supports progress updates. [Model files and downloads](https://standard-voice.github.io/standard_asr/docs/app-developers/model-files/) explains when inference can also fetch files.
- Run `standard-asr list --json` for the same sorted model records as `GET /v1/models`. Both can list registered presets without importing their engines. Use `GET /v1/metadata/{model}` for a specific declaration. This loads the engine class. A declaration cannot establish that the files are ready.
- Request speaker labels with `RuntimeParams(diarization=DIARIZE)` on engines that support them. Batch and streaming have separate capabilities. Segments, words, and streaming updates can identify speakers. A segment without its own label takes the most common speaker among its labeled words. If labels tie for first place, the earliest of those labels in reading order wins. See [speaker labels and channels](https://standard-voice.github.io/standard_asr/docs/app-developers/results/#speakers) and [#31](https://github.com/standard-voice/standard_asr/issues/31).
- Use `Capabilities.can_request(path)` to distinguish an option you can request from a supported trait. Each standard capability node declares a fixed `role`. A `constraints` submodel reports limits. A grouping such as `batch` has no role.

<a name="changed-breaking--pre-10-policy-long-term-design-over-compatibility"></a>

### Breaking changes

#### Engine plugins and imports

The development core accepts engine protocol `0.2.x`. Package and protocol versions advance independently. The first public distribution of a generation freezes its semantics. See the [version checks](https://standard-voice.github.io/standard_asr/docs/specification/protocol-version/).

- Use `standard_asr` for application imports and `standard_asr.engine` for engine definitions. The implementation now lives under `audio`, `contract`, `plugins`, `runtime`, and `toolchain`. Import `ModelInfo` from `standard_asr.plugins.discovery`. It lived in `standard_asr.server` in 0.1.1 and then in `standard_asr.toolchain.server` during development.
- Replace `DeclaredCapabilities` with `Capabilities` and `FlagCap` with `TraitFlagCapability`. For `language.runtime_override`, use `LanguageOverrideCapability`. Other `Cap` and `Caps` suffixes become `Capability` and `Capabilities`. Call `to_protocol_dict()` in place of `canonical_json()` on capabilities and declared engine metadata.
- Declare `declared_metadata.artifacts` even when there are no files to manage. Implement the [required hooks](https://standard-voice.github.io/standard_asr/docs/engine-authors/model-files/) for your declaration. Implementations independent of `EngineBase` also need to provide `recommended_wire_format()` and the artifact methods.
- Treat `StandardASR.config` as read-only. Keep all interface calls except `transcribe_async()` synchronous. `start_transcription()` returns a session directly. A batch-only engine must still implement it and raise `UnsupportedFeatureError`. Return a Python `bool` from `supports()`. An awaitable or an unexpected return type can raise `EngineContractError` even inside a base class hook.
- Replace free-form `TranscriptionResult.metadata` with plugin-specific `extra` entries. Use finite JSON values in extensions, diagnostics, and event data. Object keys at every depth must be plain strings. For example, accepting both `b"x"` and `"x"` would lose a value during encoding. `to_json_value()` can convert a Pydantic model. It cannot turn an arbitrary Python object into valid JSON.

#### Captions and results

`stable_text` replaces `stable_until`. Send a literal beginning of the segment on each partial. The default is `""`, so omitting the field after promising stable text attempts to retract that promise. A final carries the whole text. A closed final can reformat it once. Declare `streaming.emits_partials` and, for nonempty stable text on partials, `streaming.partial_stability`. Rename `streaming.word_stability` explicitly. A stale JSON key can be accepted as an extension without enabling the trait.

A `supersede` withdraws the old segments, including their stable text. Replace a contiguous range at its original position. Use the order of `new_ids` even if their updates arrive in reverse. Stop relying on text from retired segments. [Replay a replacement](https://standard-voice.github.io/standard_asr/docs/app-developers/caption-updates/) to test the display.

Update event tests and diagnostic filters. The corresponding `DIAG_*` constants follow the new diagnostic spellings.

| Previous name | Replacement |
| --- | --- |
| `validate_stable_until` | `validate_stable_text` |
| `assert_prefix_invariant` | `assert_stable_text_invariant` |
| `EventBufferOverflow` | `EventBufferOverflowError` |
| `stream_exceeds_word_stability` | `stream_exceeds_partial_stability` |
| `frozen_prefix_rewritten` | `stable_text_rewritten` |
| `stable_until_clamped` | `stable_text_clamped` |
| `frozen_speaker_rewritten` | `locked_speaker_rewritten` |

The old checks across replacements and their codes `supersede_deletes_frozen_text`, `frozen_prefix_rewritten_supersede`, and `supersede_obligation_unfulfilled` are gone. `stable_text_abandoned` reports an open segment with stable text at `done`. Only finalized segments enter the result. With `strict_lifecycle=True`, this violation ends the session with `engine_error`.

- Preserve spaces when joining segment text. Concatenate in reading order with no separator. When segments are present, inconsistent text gives a `text_segments_mismatch` diagnostic. The same rule applies within each channel.
- Supply all words in the result's `words` list and keep segment and channel views consistent. A session collects words from retained segments. Without any word lists it returns `words=None`. Batch finalization can fill an omitted list and report `flat_words_missing`. It leaves an explicit list intact, even `[]`. See [the rules for a missing channel list](https://standard-voice.github.io/standard_asr/docs/reference/results/).
- `Segment.start` and `end` remain required. Use `None` for both missing times or for an unknown end. An end alone or a backwards span is invalid. Use `timestamp_status`. The old `SEGMENT_EXTRA_TIMESTAMP_PLACEHOLDER` marker is gone. The aggregate diagnostic `segment_timestamps_unavailable` remains.
- `to_srt()` and `to_vtt()` raise `SubtitleRenderingError` by default for visible segment text with no usable span, including spans that round to zero milliseconds. Inspect `unrenderable` and `total`. Choose `on_unrenderable="omit"` to skip affected cues or `"collapse"` for a single cue. [Subtitle policies](https://standard-voice.github.io/standard_asr/docs/reference/subtitles/) also cover results with no segment list.

#### Configuration and credentials

Check existing `BaseConfig` subclasses against [the configuration rules](https://standard-voice.github.io/standard_asr/docs/specification/init-config/). A class can now fail during import if an input or serialization rule would silently lose a setting or expose credentials.

- Accept mappings and reject unknown fields, including in nested models, typed dictionaries, and dataclasses. Use explicit types. Avoid untyped containers, `Any`, `object`, `SerializeAsAny`, computed fields, custom serializers, and excluded fields. Keep derived values in a property or the engine.
- Use `secret_field` with a single supported secret type. Check the defaults. Keep credentials at the top level. Use `public_dump()` to export masked settings and reserve `reveal_dump()` for trusted code that needs the original values.
- Use string input aliases or `AliasChoices` of strings. Each input name must belong to a single field. A serialization-only alias cannot populate the field. `AliasPath` is unsupported. An explicit value, even `None` or a value supplied by alias, takes precedence over the environment.
- `from_env()` uses the Pydantic schema to distinguish JSON collections from scalars. It passes `Json[T]` the original string. Split ambiguous unions such as `str | list[str]`. Credentials retain surrounding whitespace, including when supplied in JSON.

#### Commands and servers

Use `--strict-discovery` in scripts. The CLI rejects `--strict` and other abbreviated flags. `--set strict=false` still selects best-effort request handling. Under automatic language detection, a mode without candidate support ignores a nonempty list with a diagnostic even in strict mode. For a mode that accepts candidates, strict rejection of an undetectable candidate or an excessive count raises `UnsupportedFeatureError`. Malformed candidates and `auto` remain invalid input.

Review [HTTP error handling](https://standard-voice.github.io/standard_asr/docs/specification/server-api/#37-error--http-status-mapping) and [WebSocket failures](https://standard-voice.github.io/standard_asr/docs/specification/websocket/). An unknown model key gives HTTP 404. A registered plugin that cannot load gives 500. Missing server configuration can give 503. A validation failure inside transcription is a server fault. The WebSocket configuration rejects unknown fields, and a bare `ValueError` from the engine during session setup maps to `internal_error`.

### Changed (non-breaking)

- The [documentation site](https://standard-voice.github.io/standard_asr/) now includes a two-engine example, a plugin you can build and test, and clients for HTTP and WebSocket. The static site builds its Python reference from docstrings. Previous `.html` URLs redirect to the documentation. The [roadmap](https://github.com/standard-voice/standard_asr/issues/27) lives on GitHub.
- The [release workflow](https://github.com/standard-voice/standard_asr/blob/main/RELEASING.md) builds from the commit that set the version, checks TestPyPI before PyPI, and creates the GitHub Release after verifying the public package.

### Fixed

#### Streaming

- `reduce_event()` and `StreamReducer` keep reading order during replacements. Noncontiguous replacement ranges trigger `supersede_noncontiguous_old_ids`. An empty streaming result has `segments=[]`.
- The session keeps the first mention of a segment when dropping it would change reading order or invalidate a replacement. Rejected events no longer change the detected language, and a buffer overflow cannot add an undelivered update to the result. Terminal events can carry the last accepted language.
- Sessions with bound capabilities and `check_event_sequence()` with a supplied capability tree check partials, stable text, replacements, timing, speaker labels, and the promised finality level. Use `bind_session_capabilities()` for independent implementations. `EngineBase` and the reference server bind these checks. Review `finality_level_not_reached` when an engine promised to close a segment but left it in the `final` state at `done` without withdrawing it.
- `SyncSession` propagates a timeout raised by the engine. A timeout during cleanup no longer hides an exception from the body of the `with` block.
- WebSocket clients receive updates to the diagnostic overflow count. A failure sending the first diagnostic frame goes through server error handling. The server strips `extra` before serializing an error event, protecting its code and retry details.

#### Diagnostics and validation

- Validation messages omit raw inputs and mask suspicious keys in error locations. The CLI, compliance checks, and reference server handle exception chains more carefully. WebSocket error logs withhold non-string details. Redaction has [limits](https://standard-voice.github.io/standard_asr/docs/reference/redaction/). Plugins remain trusted code.
- Metadata endpoints catch failures while loading a class, reading declarations, and encoding the response. The HTTP transcription handler also checks serialization before returning. `standard-asr show` reports invalid JSON as an engine failure with exit 1. Earlier sections can already be on stdout.
- The CLI distinguishes a bad request from a faulty engine by the operation that failed. For example, a `ValueError` while reading `--options` gives exit 2. The same exception from engine execution gives exit 1. Errors while looking up an engine method also count as engine failures.

#### Compliance and dependency checks

- Compliance distinguishes missing required settings (`ConfigurationRequiredError`) from invalid configuration. Check which probes ran before treating a report as evidence. A model that fails to construct or a check that crashes gets its own verdict, `engine_construction_failed` or `compliance_check_crashed`. The command can continue checking other models.
- Checks now exercise the refusal of streaming by batch-only engines. They can test streaming options and recommended formats without requiring `EngineBase`. They report unreadable return types with `protocol_member_unclassifiable_result` and handle failures during coroutine cleanup and synchronous streaming checks.
- `standard-asr doctor` distinguishes a proven conflict from an inconclusive search. With older versions of `packaging`, candidate selection now accounts for epochs and pre-release, development, and post-release versions. An unresolved comparison can still give exit 1. Check [the limits of the separate NumPy major-version check](https://standard-voice.github.io/standard_asr/docs/specification/dependencies/#doctor-limitations) when a plugin excludes a whole range.

## [0.1.1] - 2026-06-16

Initial public release: a universal, plug-and-play interface protocol for ASR
(speech-to-text) inference, plus the runtime library and toolchain that enforce
it. No ASR models ship here — each engine is a separate, pip-installable plugin
that Standard ASR discovers automatically.

### Added

- **Universal engine interface.** The `StandardASR` protocol and `EngineBase`
  template define one contract for batch (`transcribe` / `transcribe_async`) and
  streaming (`start_transcription`) inference, so application code works
  unchanged across every compliant engine.
- **Audio input negotiation & constant output.** An `AudioInput` discriminated
  union (local path, encoded bytes, waveform array, fetchable URL, base64, cloud
  URI) is converted to what each engine accepts via a deterministic negotiation
  matrix; lossy steps emit structured diagnostics and impossible conversions fail
  loudly — never a silent wrong result. Output is always the constant-schema
  `TranscriptionResult` (the return type never varies with parameters).
- **Machine-readable engine metadata.** Engines declare static **Properties**
  (I/O bounds, sample-rate limits, BCP-47 `selectable_languages`), a
  hierarchical, fail-closed **Capabilities** tree (queried via
  `engine.supports("dot.path")`), and Pydantic **Config** models (with standard
  mixins such as device selection and `SecretStr` credential fields) for
  auto-generated configuration UIs.
- **Closed runtime parameters with capability gating.** A single closed
  `RuntimeParams` model is gated against each engine's declared capabilities in
  `strict` or `best_effort` mode — unsupported parameters fail loudly or are
  dropped with a diagnostic, never silently ignored.
- **Unified streaming semantics.** A single event protocol (`partial` / `final`
  / `supersede` / `progress` / `done` / `error`), segment lifecycle, and explicit
  stability guarantees (`stable_until` frozen prefixes; `final` / `closed`
  terminal states) normalise wildly different real-time engine behaviours so
  streaming application code is also "write once, run on any engine".
- **Zero-config plugin discovery.** Installed engines are found automatically via
  `standard_asr.models` entry points — install a plugin, use it immediately, no
  application changes.
- **Toolchain.** A CLI (`standard-asr`) to discover engines, transcribe files,
  manage/warm up models, run the compliance suite, and diagnose conflicts; a
  FastAPI **server** exposing any engine over HTTP + WebSocket with a non-leaking
  error contract; a one-command **compliance** suite that shares its validation
  logic with the runtime so verdicts and behaviour cannot drift; and `doctor` for
  read-only dependency-conflict diagnosis.
- **Batteries-included extras.** SRT/VTT renderers and audio loading, with heavy
  dependencies kept optional behind the `[audio]` and `[server]` extras.
- **Security by default.** Credentials use `SecretStr`; URL inputs are validated
  (HTTPS, SSRF guard) with unsafe options requiring explicit opt-in.

### Engineering

- Pure-Python core with a near-zero dependency footprint (`numpy` + `pydantic`).
- Typed end to end (`py.typed`, pyright strict), 100% test coverage, tested on
  CPython 3.10–3.14 across Linux/macOS/Windows and against numpy 1.26 and 2.x.

[Unreleased]: https://github.com/standard-voice/standard_asr/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/standard-voice/standard_asr/releases/tag/v0.1.1
