---
title: Test a plugin
description: Check installed entry points, run the behavioral tests, and validate a batch result and an event sequence from a real recording.
---

# Test a plugin {#compliance-testing}

Start with a fresh environment containing the [installed wheel](./plugin-entry-points.md#local-testing-with-a-plugin). Check the presets the application can discover. Then run the engine on recordings whose results you know. The compliance suite can catch a broken segment sequence, but it cannot tell whether someone said “spades” or “states.”

## Check registration and request handling {#commands}

From the [first plugin](./adapt-an-asr-system.md) onward you can run these commands.

```bash
standard-asr compliance entrypoints --strict-discovery
standard-asr compliance run my-engine/base
```

The first command reports malformed keys, collisions, and problems reading class declarations. By default it also calls factories that accept no arguments and checks those instances. Use `--no-instantiate` to inspect only the declarations. This still imports plugin code.

The second command includes registration checks. It passes a foreign `provider_params` object and expects rejection. For a streaming engine, it can also try an unsupported request and check how the engine responds. Run `standard-asr compliance run` without a model key to check every installed preset.

These probes rely on the engine rejecting invalid requests before inference. Use a test account for a paid service. If the engine sends the request anyway, the service may charge you.

### A key changed during an upgrade {#key-mismatch}

Suppose you registered `my-engine/eng` in a new wheel but left `model_name="english"` on the class. Discovery now lists `my-engine/eng`. An application that saved `my-engine/english` can no longer select it. The [registry](../reference/discovery.md) can still construct an engine under the new key, which makes this easy to miss in a manual test.

The entry point check reports `properties_key_mismatch`. Compare the installed key with `properties.model_id`. If the rename was accidental, restore `my-engine/english` in `pyproject.toml`. [Rebuild and install the wheel](./plugin-entry-points.md#local-testing-with-a-plugin), then check both the report and the saved selection.

### The settings form is missing or wrong {#configuration}

The [first plugin](./adapt-an-asr-system.md#minimal-batch-engine) uses `MyConfig` twice. An application reads the class to build a form. The engine uses an instance to run a request. A problem with either one can go unnoticed if you only check that the plugin returns text.

- `missing_config_type` is a warning. Set `config_type = MyConfig` on the engine class so the application can read the settings schema.
- `missing_config` is an error. Assign the validated settings to `self.config` in `__init__`. Even an engine with no custom fields needs a `BaseConfig` instance.
- `config_type_mismatch` means the instance uses a different settings type from the one it advertised. Construct the declared type so the settings the user sees match the ones the engine reads.

Reinstall the plugin and rerun `standard-asr compliance entrypoints`. Leave off `--no-instantiate` to catch the last two errors. If the factory needs credentials, [check whether the suite skipped it](#warnings).

### Read the warnings {#warnings}

A passing report can include skipped checks. A factory with required arguments gets `factory_requires_args`. A factory that raises `ConfigurationRequiredError` for missing settings gets `factory_requires_config`. Supply the settings and test the instance yourself. Fix invalid settings separately. They fail compliance.

Both commands can check [artifact declarations](./model-files.md) without running either artifact operation. The `--runtime` and `--acquire-artifacts` checks in [AR.10](../specification/artifact-lifecycle.md#ar-10) are planned. To exercise your plugin today, point it at a temporary cache and run `standard-asr status` with the model key. Verify that [missing files lead to a useful instruction](./model-files.md#operator-files). Test `pull` separately if the plugin can acquire files.

### Exercise synchronous streaming {#sync}

For a [live preset](./streaming.md), you can also open a session, end input without sending audio, and verify the synchronous interface shuts down.

```bash
standard-asr compliance run my-engine/live --include-bridge --bridge-timeout 15
```

The check can open a real connection. The timeout applies separately to setup and to the synchronous run. A terminal error counts as termination. Test a real recording separately. Inspect a timeout before diagnosing a deadlock. Model initialization and cleanup can each be slow. See the [CLI reference](../specification/cli.md#bridge-check) for skips and exit codes.

#### A format check passes but the session fails {#managed-format}

If you see `streaming_input_without_wire_encodings`, check how callers open the session. With `wire_encodings=None` the core skips the encoding check. It can recommend `pcm_s16le` without ever opening a session.

The CLI passes the recommendation to `start_transcription(audio_format=...)`. If your plugin accepts chunks only after a call with no arguments, the regular checks can pass and `--include-bridge` can report `sync_bridge_raised`. Test the [call your plugin accepts](../reference/engine-checks.md#check-shutdown) separately. The [WebSocket server](../specification/websocket.md#ws-4-1-1) always supplies a format. To support those clients, accept an explicit format and declare the encodings you can read.

## Test recorded output {#recorded-output}

The two checks below inspect data you supply. Neither runs as part of the CLI. The script itself runs both transcription paths using the local `LiveEnglish` example. Save it as `check_output.py` next to the same `speech.wav` and run `python -I check_output.py`.

```python
import asyncio

from my_engine import LiveEnglish
from standard_asr.compliance import (
    assert_stable_text_invariant,
    check_event_sequence,
    check_transcription_result,
)


async def check_recording() -> None:
    engine = LiveEnglish()
    caps = engine.effective_capabilities

    batch = await engine.transcribe_async("speech.wav")
    batch_check = check_transcription_result(batch, capabilities=caps)
    assert batch_check.passed, batch_check.issues
    print("Batch", batch.text)

    async with engine.start_transcription(audio="speech.wav") as session:
        events = [event async for event in session]
        stream_check = check_event_sequence(events, capabilities=caps)
        assert stream_check.passed, stream_check.issues
        assert_stable_text_invariant(events)
        assert events[-1].type == "done", events[-1].code
        result = session.result()
        print("Stream", result.text)
        for diagnostic in batch.diagnostics + session.diagnostics() + result.diagnostics:
            print(diagnostic.level, diagnostic.code)


asyncio.run(check_recording())
```

Compare both transcripts with the audio. A terminal error can end a valid event sequence, so the example also checks for `done`. Check the session diagnostics even if replay passes. An update rejected by the live session never reached the recording. If you can capture events before the base class sees them, check that sequence too.

### What each check proves {#the-full-compliance-surface}

`check_transcription_result` checks the [join and word-list rules](./batch.md#segment-text-and-whitespace) on the whole result and each channel. It reports missing lists even when the base repaired them and left a diagnostic. It also catches undeclared speaker labels. It cannot detect a wrongly placed space if both the segment texts and the transcript contain the same mistake.

`check_event_sequence` checks the segment lifecycle, stability, speaker changes, the audio cursor, and termination. Pass `capabilities` to check [what the engine promised](./events.md#declarations). Use the instance's effective capabilities when the configuration disables a feature. Omitting the argument skips the capability checks.

`assert_stable_text_invariant` also works on a slice without a terminal event. It stops at the first terminal event. An earlier lifecycle rejection can keep an update from reaching the stability check. This helper cannot prove that stable text always ends between [complete characters](./events.md#stable).

## Choose checks for your test suite {#checks}

Use [`check_entrypoints`](../reference/compliance.md#check_entrypoints) to inspect a registry. With a supplied registry it skips discovery. To test an instance that needs explicit settings, construct it yourself and use the individual helpers.

- [`check_recommended_wire_format`](../reference/engine-checks.md#check_recommended_wire_format) checks that the recommendation fits the declared inputs. Even a batch-only engine needs this method.
- [`check_provider_params_swap_safety`](../reference/engine-checks.md#check_provider_params_swap_safety) verifies rejection of another engine's parameters, including in best-effort mode.
- [`check_streaming_param_gating`](../reference/engine-checks.md#check_streaming_param_gating) probes streaming request handling when a suitable unsupported option exists.
- [`check_sync_bridge`](../reference/engine-checks.md#check_sync_bridge) takes a factory for a fresh session. Use it only when opening the session is appropriate.

Each returns a `ComplianceReport`. Inspect `issues` for the model, level, code, and explanation. `passed` means the report contains no errors. See [compliance reports and recordings](../reference/compliance.md) to distinguish passing a check from completing a transcription.
