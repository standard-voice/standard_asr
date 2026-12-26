---
title: Upgrading from 0.1.1
description: Check a plugin, update a caption client, and migrate engine declarations from the PyPI release to the development API.
---

# Move from 0.1.1 to the development version

A plugin built for `standard-asr==0.1.1` can appear in the model list and still fail to load on `main`. Discovery reads installed package information. Loading the engine imports its Python code. For example, a plugin that imports `DeclaredCapabilities` fails at that second step.

Try the change in a [new environment](./quickstart.md#install). Keep the working installation and its package versions until you have tested a recording. If your app manages its own plugins, [find out where the app runs the engine](./choose-a-plugin.md#install-it-where-the-engine-runs) and follow its upgrade instructions.

## Check the installed pair

Run these commands in the working environment first. Repeat them after [installing the core and a compatible plugin](./installation.md#install-an-engine-plugin) in the new one. Compare the model keys before switching.

```bash
python -c "from importlib.metadata import version; print(version('standard-asr'))"
standard-asr --help
standard-asr list
```

The `0.1.1` release includes `prepare`. The development version adds `status` to inspect files and `pull` to acquire them. Several development revisions report `0.2.0.dev0`. Record the Git revisions of both the plugin and core if you install from branches.

On the new version, run `standard-asr show` followed by a key from `list`. If the command reports a plugin import error, check the [plugin's dependency on the core](./installation.md#core-package). If the protocol is incompatible, get a version of the plugin that implements [protocol 0.2](./specification/protocol-version.md). A change to the version string alone cannot supply missing methods or fix imports.

For scripts, replace `--strict` with `--strict-discovery` for discovery errors. Keep `--set strict=false` for [unsupported request parameters](./specification/cli.md). To read the model list in a program, use `standard-asr list --json`.

## Update an application

The top-level imports in `standard_asr` from 0.1.1 are still available. If you imported from individual modules, check [application imports](./reference/index.md) for the new paths. For example, `ModelInfo` moved from `standard_asr.server` in 0.1.1 to `standard_asr.plugins.discovery`.

You can still call `transcribe()` and `transcribe_async()`. Check what your application does with the result.

- Use `result.text` for the transcript. Segments now include the spaces between them. If you build captions, concatenate the text in list order without adding spaces. Check for [disagreements between text and segments](./app-developers/results.md#diagnostics).
- Check both `segment.start` and `segment.end` before calculating a duration. Either the end alone or both times can be `None`. Look at `segment.timestamp_status` and choose [how to render untimed text](./app-developers/results.md#subtitles).
- Read `result.words` for the combined word list. It can be `None`. For plugin-specific data, replace `TranscriptionResult.metadata` with [`extra`](./reference/results.md#TranscriptionResult.extra) and agree on the keys with the plugin author.

### Check saved events and WebSocket clients {#events}

In 0.1.1, a partial could carry `stable_until=3` for `"go forward"`. That meant three Unicode code points, including the space. Now the event carries the actual text `"go "`. The difference matters when the client and engine count characters differently.

Run this check with the development core. It needs no plugin.

```python
from standard_asr import TranscriptionEvent

first = TranscriptionEvent.partial("a", "go forward", stable_text="go ")
last = TranscriptionEvent.final("a", "go back")
print(repr(first.stable_text), repr(last.stable_text))
```

Expect `'go ' 'go back'`. The old `stable_text` property returned `""` for a final without a count. The new field holds the whole text on a final. An old `stable_until` key fails validation in the new Python event model.

On the wire, the old server sends `"stable_until": null` on that final. The new one sends `"stable_text": "go back"`. The [WebSocket route](./specification/websocket.md) still starts with `/v1`. Confirm the deployed server version before switching your parser.

Read `stable_text` on both partials and finals. Keep enough state to undo work if a `supersede` withdraws a segment. [Replay a correction](./app-developers/caption-updates.md) to check that a replacement in the middle stays in the middle.

## Update a plugin {#plugin}

Keep the old model keys so existing applications can find their saved choices. Compare the plugin with [a minimal engine](./engine-authors/adapt-an-asr-system.md). Import declarations from [`standard_asr.engine`](./reference/engine.md).

| In 0.1.1 | On `main` |
| --- | --- |
| `DeclaredCapabilities` | `Capabilities` for both the declaration and the effective capabilities |
| `FlagCap` | `TraitFlagCapability` for a trait, `LanguageOverrideCapability` for `language.runtime_override` |
| Other names ending in `Cap` or `Caps` | `Capability` or `Capabilities`, as in `PromptCapability` and `GuidanceCapabilities` |
| `canonical_json()` on a capability tree | `to_protocol_dict()`, which returns a dictionary |
| `streaming.word_stability` | `streaming.partial_stability`, for partials only |

A stale key in JSON can survive as extension data. For example, `{"word_stability": {"supported": true}}` in the streaming declaration leaves `partial_stability` unsupported. Check the [effective capabilities](./reference/capabilities.md) on the configured instance. Declare `emits_partials` if the engine sends any partials, even when their stable text is always empty.

Declare the [model file requirements](./engine-authors/model-files.md) of each preset. For an independent implementation of [`StandardASR`](./reference/interface.md), check `artifact_status()`, `acquire_artifacts()`, and `recommended_wire_format()`. `EngineBase` provides these methods. You still need to supply the hooks your declarations require.

After updating the implementation, set `properties.protocol_version` to the version the engine implements. Install the wheel in a clean environment. Run [the compliance checks](./engine-authors/compliance.md), then transcribe a known recording with the previous application's settings. Compare the text, timing, and diagnostics. If you support streaming, test a correction and an interrupted session too.
