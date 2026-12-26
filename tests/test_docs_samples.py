# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the plugin an engine author copies from the tutorial."""

from __future__ import annotations

import asyncio
import re
import sys
import types
import wave
from importlib.metadata import Distribution, EntryPoint, EntryPoints
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from standard_asr.plugins import discovery

_GUIDE = (
    Path(__file__).resolve().parent.parent
    / "docs"
    / "content"
    / "engine-authors"
    / "adapt-an-asr-system.md"
)


def _python_block_under_heading(markdown: str, heading: str) -> str:
    """Return the first fenced ``python`` block after a Markdown heading.

    Anchoring on the heading instead of document position keeps the tests
    aimed at the intended sample even when an unrelated fence is added
    earlier in the document.

    Args:
        markdown: The full text of the Markdown file.
        heading: The exact heading line, for example ``"## Minimal batch engine"``.

    Returns:
        The source inside the first ```python fence after ``heading``.

    Raises:
        AssertionError: If the heading or its ```python fence is missing.
    """
    start = markdown.find(heading)
    assert start != -1, f"the guide must contain the heading {heading!r}"
    match = re.search(r"```python\n(.*?)```", markdown[start:], re.DOTALL)
    assert match is not None, f"no python sample under {heading!r}"
    return match.group(1)


@pytest.fixture
def minimal_engine_namespace(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Execute the guide's minimal-engine sample and return its namespace.

    Returns:
        The globals the sample defined, including ``MyEngine`` and ``MyConfig``.
    """
    source = _python_block_under_heading(
        _GUIDE.read_text(encoding="utf-8"), "## Minimal batch engine"
    )

    # Use an importable module so Pydantic can resolve the config type.
    # Keep the test file's postponed annotations out of the sample.
    module = types.ModuleType("my_engine")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.delenv("STANDARD_ASR_MY_ENGINE__DEFAULT_LANGUAGE", raising=False)
    exec(  # noqa: S102
        compile(source, str(_GUIDE), "exec", dont_inherit=True),
        module.__dict__,
    )
    return module.__dict__


def test_guide_minimal_engine_transcribes(minimal_engine_namespace: dict[str, Any]) -> None:
    # The sample must survive a real transcribe call. It previously did not:
    # it declared selectable_languages without a default_language, so IC.6
    # made every transcribe raise EngineContractError on the first line.
    engine = minimal_engine_namespace["MyEngine"]()
    result = engine.transcribe((np.zeros(16000, dtype=np.float32), 16000))

    assert result.text == "hello"
    assert result.duration == 1
    assert result.detected_language is None
    assert [(d.level, d.code) for d in result.diagnostics] == [("warning", "example_fixed_text")]


def test_guide_plugin_installation(
    minimal_engine_namespace: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    guide = _GUIDE.read_text(encoding="utf-8")
    entry = re.search(r'\[project\.entry-points\."(.*?)"\]\n"(.*?)" = "(.*?)"', guide)
    assert entry
    group_name, name, target = entry.groups()

    def installed(*, group: str) -> EntryPoints:
        assert group == group_name
        return EntryPoints([EntryPoint(name, target, group)])

    monkeypatch.setattr(discovery, "entry_points", installed)
    program = _python_block_under_heading(guide, "## Call it from an application")
    exec(compile(program, "check_plugin.py", "exec", dont_inherit=True), {})
    assert target.endswith(":" + minimal_engine_namespace["MyEngine"].__name__)
    assert capsys.readouterr().out.splitlines() == [
        "hello",
        "example_fixed_text This test plugin always returns hello. No speech was recognized.",
    ]


def test_guide_settings_override_environment(
    minimal_engine_namespace: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STANDARD_ASR_MY_ENGINE__DEFAULT_LANGUAGE", "auto")
    engine = minimal_engine_namespace["MyEngine"]
    assert engine().config.default_language == "auto"
    assert engine(default_language="en").config.default_language == "en"


def test_guide_minimal_engine_survives_auto_language(
    minimal_engine_namespace: dict[str, Any],
) -> None:
    # The sample declares "auto" selectable, so language="auto" is a legal
    # call. The sample previously echoed params.language into
    # detected_language, and the reserved "auto" is rejected there -- every
    # auto-detect request crashed as a misreported engine fault.
    from standard_asr import RuntimeParams

    engine = minimal_engine_namespace["MyEngine"]()
    result = engine.transcribe(
        (np.zeros(16000, dtype=np.float32), 16000), RuntimeParams(language="auto")
    )

    assert result.text == "hello"
    assert result.detected_language != "auto"


def test_guide_minimal_engine_rejects_unknown_init_option(
    minimal_engine_namespace: dict[str, Any],
) -> None:
    # The sample previously accepted **kw and discarded it, so a mistyped
    # option ran the engine on defaults -- a silent wrong result. The config
    # is extra="forbid", so forwarding the kwargs makes the typo fail loudly.
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        minimal_engine_namespace["MyEngine"](bogus_option=1)


def test_guide_minimal_engine_exposes_config_schema(
    minimal_engine_namespace: dict[str, Any],
) -> None:
    # config_type is read off the CLASS so a settings UI can render the schema
    # without constructing the engine. Without it the schema surface goes dark
    # and compliance warns (missing_config_type).
    engine_class = minimal_engine_namespace["MyEngine"]

    assert engine_class.config_type is minimal_engine_namespace["MyConfig"]
    assert "properties" in engine_class.config_type.model_json_schema()


def test_guide_minimal_engine_declares_a_usable_default_language(
    minimal_engine_namespace: dict[str, Any],
) -> None:
    # IC.6: an engine that declares a language axis must supply a default that
    # is actually selectable, otherwise the axis names languages nobody can get.
    config = minimal_engine_namespace["MyConfig"]()
    properties = minimal_engine_namespace["MyProps"]()

    assert config.default_language in properties.selectable_languages


def test_guide_minimal_engine_pins_its_protocol_version() -> None:
    # AR.1: a plugin declares the protocol version it implements, and bumps it
    # only after it fully implements the newer contract. The sample previously
    # assigned CURRENT_PROTOCOL_VERSION -- the version of the INSTALLED core --
    # so a plugin copied from it would silently re-declare whatever protocol a
    # later core implements, a claim consumers trust before member lookup.
    source = _python_block_under_heading(
        _GUIDE.read_text(encoding="utf-8"), "## Minimal batch engine"
    )

    assert "CURRENT_PROTOCOL_VERSION" not in source
    assert 'protocol_version: str = "0.2.0"' in source


def _append_example(namespace: dict[str, Any], name: str, heading: str) -> None:
    guide = _GUIDE.with_name(f"{name}.md")
    source = _python_block_under_heading(guide.read_text(encoding="utf-8"), heading)
    exec(compile(source, str(guide), "exec", dont_inherit=True), namespace)


def test_guide_local_decoder(
    minimal_engine_namespace: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from standard_asr import (
        AudioProcessingError,
        RuntimeParams,
        TranscriptionError,
        UnsupportedFeatureError,
    )
    from standard_asr.audio.wire import pcm16_encode

    # The external decoder is optional. Check the bytes and call order at
    # its boundary. A new decoder must start clean on the next recording.
    received: list[bytes] = []
    failure = RuntimeError("decoder failed")

    class Decoder:
        def start_utt(self) -> None:
            self.started = True

        def process_raw(self, data: bytes, *, full_utt: bool) -> None:
            assert self.started and full_utt
            received.append(data)

        def end_utt(self) -> None:
            self.started = False

        def hyp(self) -> types.SimpleNamespace | None:
            assert not self.started
            if len(received) == 1:
                return types.SimpleNamespace(hypstr="forward")
            if len(received) == 2:
                return None
            raise failure

    module = types.ModuleType("pocketsphinx")
    monkeypatch.setattr(module, "Decoder", Decoder, raising=False)
    monkeypatch.setitem(sys.modules, "pocketsphinx", module)
    _append_example(minimal_engine_namespace, "batch", "## Try a local recognizer")
    engine = minimal_engine_namespace["English"]()
    assert engine.properties.model_name == "english"
    samples = np.linspace(-1.0, 1.0, 16000, dtype=np.float32)
    with pytest.raises(AudioProcessingError, match="mono"):
        engine.transcribe((np.zeros((8000, 2), dtype=np.float32), 16000))
    with pytest.raises(UnsupportedFeatureError):
        engine.transcribe((samples, 16000), RuntimeParams(language="auto"))
    assert engine.transcribe((samples[:0], 16000)).text == ""
    assert not received
    result = engine.transcribe((samples, 16000))
    assert result.text == "forward"
    assert result.duration == 1
    assert received == [pcm16_encode(samples)]
    assert engine.transcribe((samples, 16000)).text == ""
    with pytest.raises(TranscriptionError) as info:
        engine.transcribe((samples, 16000))
    assert info.value.__cause__ is failure


def test_guide_result_metadata() -> None:
    namespace: dict[str, Any] = {}
    _append_example(namespace, "batch", "## Add data an application can read")
    assert namespace["result"].model_dump(mode="json")["extra"] == {
        "alternatives": ["turn left", "turn right"]
    }


def test_guide_service_config(minimal_engine_namespace: dict[str, Any]) -> None:
    from standard_asr import ConfigError, ConfigurationRequiredError

    _append_example(minimal_engine_namespace, "configuration", "## Read settings once")
    config = minimal_engine_namespace["config"]
    cls = minimal_engine_namespace["ServiceConfig"]
    public = config.public_dump()
    assert "example only" not in str(public)
    assert config.reveal_dump()["api_key"] == "example only"
    assert cls.model_validate(public).reveal_dump()["api_key"] != "example only"
    assert cls.model_json_schema()["properties"]["api_key"]["writeOnly"]
    public.pop("api_key")
    with pytest.raises(ConfigurationRequiredError):
        cls.from_env("my-service", environ={}, **public)
    assert (
        cls.from_env(
            "my-service", environ={"STANDARD_ASR_MY_SERVICE__API_KEY": "new key"}, **public
        ).reveal_dump()["api_key"]
        == "new key"
    )
    with pytest.raises(ConfigError):
        cls.from_env("my-service", environ=minimal_engine_namespace["environment"], region=None)


def test_guide_provider_options(minimal_engine_namespace: dict[str, Any]) -> None:
    from standard_asr import InvalidProviderParamError, RuntimeParams
    from standard_asr.engine import ProviderParams

    class OtherParams(ProviderParams):
        beam_size: int

    _append_example(minimal_engine_namespace, "configuration", "## Publish an engine-specific")
    options = minimal_engine_namespace["decoder_options"]
    assert options(RuntimeParams()) == {}
    with pytest.raises(InvalidProviderParamError):
        options(RuntimeParams(provider_params=OtherParams(beam_size=3)))


def _run_script(name: str) -> dict[str, Any]:
    guide = _GUIDE.with_name(f"{name}.md")
    blocks = re.findall(r"```python\n(.*?)```", guide.read_text(encoding="utf-8"), re.DOTALL)
    assert blocks
    namespace: dict[str, Any] = {}
    exec(compile("\n\n".join(blocks), str(guide), "exec", dont_inherit=True), namespace)
    return namespace


def test_guide_model_files(
    minimal_engine_namespace: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from standard_asr import (
        ArtifactProgress,
        ArtifactProgressCallbackError,
        ArtifactUnavailableError,
    )

    monkeypatch.setenv("STANDARD_ASR_ALLOW_DOWNLOAD", "0")
    example = _run_script("model-files")
    engine = example["FileEngine"](directory=tmp_path)
    assert isinstance(engine, minimal_engine_namespace["MyEngine"])
    audio = (np.zeros(16000, dtype=np.float32), 16000)
    with pytest.raises(ArtifactUnavailableError) as unavailable:
        engine.transcribe(audio)
    assert unavailable.value.reason == "missing"
    engine.target.write_bytes(b"hello!")
    with pytest.raises(ArtifactUnavailableError) as corrupt:
        engine.transcribe(audio)
    assert corrupt.value.report.requirements[0].state == "corrupt"

    def broken_callback(event: ArtifactProgress) -> None:
        raise RuntimeError("Display failed.")

    with pytest.raises(ArtifactProgressCallbackError) as callback:
        engine.acquire_artifacts(progress=broken_callback)
    assert callback.value.report.readiness == "ready"
    assert engine.target.read_bytes() == b"hello"
    assert engine.transcribe(audio).text == "hello"


def test_operator_action_reaches_the_terminal(
    minimal_engine_namespace: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Render the operator's instruction from the guide with the real status command."""
    from standard_asr.engine import ArtifactContext, ArtifactRequirement, Diagnostic
    from standard_asr.toolchain.cli import main

    example = _run_script("model-files")
    bundle = example["bundle"]
    engine = example["FileEngine"]

    def missing(
        self: Any, context: ArtifactContext
    ) -> tuple[bool, tuple[ArtifactRequirement, ...], tuple[Diagnostic, ...]]:
        return True, (bundle,), ()

    def installed(*, group: str) -> EntryPoints:
        return EntryPoints([EntryPoint("my-engine/base", "my_engine:FileEngine", group)])

    monkeypatch.setattr(engine, "_artifact_requirements", missing)
    monkeypatch.setitem(minimal_engine_namespace, "FileEngine", engine)
    monkeypatch.setattr(discovery, "entry_points", installed)
    command = ["status", "my-engine/base", "--set", f"directory={tmp_path}"]
    for args, expected in ((command, 0), ([*command, "--require-ready"], 1)):
        assert main(args) == expected
        output = capsys.readouterr().out
        assert "Artifact readiness: unavailable" in output
        assert "blocker: action_required" in output
        assert f"action [provide_artifacts]: {example['install'].message}" in output


@pytest.fixture
def live_preset(
    minimal_engine_namespace: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> dict[str, Any]:
    """Install both decoder examples with a deterministic native decoder.

    Returns:
        The module namespace shared by the three presets.
    """
    monkeypatch.chdir(tmp_path)
    with wave.open("speech.wav", "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(6400))

    class Decoder:
        def start_utt(self) -> None:
            self.complete = False
            self.size = 0

        def process_raw(self, chunk: bytes, *, full_utt: bool = False) -> None:
            self.size += len(chunk)
            if full_utt:
                assert self.size == 6400

        def end_utt(self) -> None:
            self.complete = True

        def hyp(self) -> types.SimpleNamespace:
            word = "meters" if self.complete else "meter"
            return types.SimpleNamespace(hypstr=f"{self.size} {word}")

    module = types.ModuleType("pocketsphinx")
    monkeypatch.setattr(module, "Decoder", Decoder, raising=False)
    monkeypatch.setitem(sys.modules, "pocketsphinx", module)
    _append_example(minimal_engine_namespace, "batch", "## Try a local recognizer")
    _append_example(minimal_engine_namespace, "streaming", "## Add a live preset")

    # Discovery needs to know the two presets come from one distribution.
    metadata = tmp_path / "std_my_engine-0.1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: std-my-engine\nVersion: 0.1.0\n", encoding="utf-8")
    entries = ["[standard_asr.models]"]
    for page in ("batch", "streaming"):
        guide = _GUIDE.with_name(f"{page}.md").read_text(encoding="utf-8")
        entry = re.search(r'```toml\n"(.*?)" = "(.*?)"\n```', guide)
        assert entry
        name, target = entry.groups()
        entries.append(f"{name} = {target}")
    (metadata / "entry_points.txt").write_text("\n".join(entries), encoding="utf-8")

    def installed(*, group: str) -> EntryPoints:
        return EntryPoints(Distribution.at(metadata).entry_points.select(group=group))

    monkeypatch.setattr(discovery, "entry_points", installed)
    return minimal_engine_namespace


def test_guide_live_preset(live_preset: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    _append_example({}, "streaming", "## Try both paths")
    lines = capsys.readouterr().out.splitlines()
    assert lines.count("Result 6400 meters") == 2
    assert lines.count("final 6400 meters") == 2
    assert any(line.startswith("audio_conversion ") for line in lines)

    async def short_inputs() -> None:
        engine = live_preset["LiveEnglish"]()
        async with engine.start_transcription(audio_format=engine.recommended_wire_format()) as s:
            s.feed([b""])
            assert [e.type async for e in s] == ["done"]
            assert s.result().text == ""
        async with engine.start_transcription(audio_format=engine.recommended_wire_format()) as s:
            s.feed(b"\x00")
            events = [e async for e in s]
            assert [(e.type, e.code, e.recoverable) for e in events] == [
                ("error", "incomplete_pcm_sample", False)
            ]

    asyncio.run(short_inputs())


def test_installable_example_matches_the_two_recognizers(
    live_preset: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The installable plugin omits the test preset but keeps both real examples."""
    directory = _GUIDE.parents[2] / "examples" / "pocketsphinx"
    project = (directory / "pyproject.toml").read_text(encoding="utf-8")
    entries = project.split('[project.entry-points."standard_asr.models"]')[1].split("[")[0]
    assert dict(re.findall(r'^"(.*?)" = "(.*?)"$', entries, re.MULTILINE)) == {
        "my-engine/english": "my_engine:English",
        "my-engine/live": "my_engine:LiveEnglish",
    }
    monkeypatch.delitem(sys.modules, "my_engine")
    monkeypatch.setattr(sys, "path", [str(directory), *sys.path])
    registry = discovery.discover_models(strict=True)
    for key, name in (("my-engine/english", "English"), ("my-engine/live", "LiveEnglish")):
        copy = registry.create(key)
        expected = live_preset[name]()
        assert type(copy) is not type(expected)
        assert copy.properties.model_dump() == expected.properties.model_dump()
        assert copy.declared_capabilities == expected.declared_capabilities
        assert copy.declared_metadata == expected.declared_metadata
        assert copy.config.public_dump() == expected.config.public_dump()
        assert copy.transcribe("speech.wav").text == "6400 meters"
    _append_example({}, "streaming", "## Try both paths")
    assert capsys.readouterr().out.splitlines().count("Result 6400 meters") == 2


def test_home_page_shows_both_sides_of_a_transcription(
    live_preset: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """Run the app with the guide's engine, then substitute the abbreviated hook."""
    from standard_asr import TranscriptionResult
    from standard_asr.audio.wire import pcm16_encode

    path = _GUIDE.parents[2] / "site" / "app" / "(home)" / "page.tsx"
    page = path.read_text(encoding="utf-8")
    programs = dict(re.findall(r"const (APP_CODE|PLUGIN_CODE) = `(.*?)`;", page, re.DOTALL))
    namespace: dict[str, Any] = {
        "Decoder": vars(sys.modules["pocketsphinx"])["Decoder"],
        "pcm16_encode": pcm16_encode,
        "TranscriptionResult": TranscriptionResult,
    }
    exec(compile(programs["APP_CODE"], str(path), "exec"), namespace)
    output = capsys.readouterr().out
    assert output.startswith("my-engine/english\nmy-engine/live\n6400 meters\naudio_conversion ")
    exec(compile(programs["PLUGIN_CODE"], str(path), "exec"), namespace)
    live_preset["English"]._transcribe = namespace["_transcribe"]
    exec(compile(programs["APP_CODE"], str(path), "exec"), namespace)
    assert capsys.readouterr().out == output


def test_guide_replacement_events() -> None:
    from standard_asr.compliance import assert_stable_text_invariant, check_event_sequence
    from standard_asr.runtime.streaming import reduce_event

    example = _run_script("events")
    events = example["events"]
    assert_stable_text_invariant(events)
    assert not check_event_sequence(events[:-1], capabilities=example["caps"]).passed
    order: list[str] = []
    texts: dict[str, str] = {}
    for event in events:
        if event.is_content:
            reduce_event(order, texts, event)
    assert order == ["A", "D", "E", "C"]
    app_guide = _GUIDE.parent.parent / "app-developers" / "caption-updates.md"
    replay = _python_block_under_heading(app_guide.read_text(encoding="utf-8"), "## Replay")
    application: dict[str, Any] = {}
    exec(compile(replay, str(app_guide), "exec", dont_inherit=True), application)
    assert application["events"] == events
    assert application["caption"] == example["reducer"].result().text
    assert [s.text for s in example["reducer"].result().segments] == [texts[i] for i in order]


def test_guide_factory_entry_point(
    minimal_engine_namespace: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from standard_asr import discover_models
    from standard_asr.compliance import check_entrypoints

    _append_example(minimal_engine_namespace, "plugin-entry-points", "## Expose a class")
    guide = _GUIDE.with_name("plugin-entry-points.md").read_text(encoding="utf-8")
    key = re.search(r'`"(my-engine/base)"` to `"(.*?)"`', guide)
    assert key
    name, value = key.groups()

    def installed(*, group: str) -> EntryPoints:
        return EntryPoints([EntryPoint(name, value, group)])

    monkeypatch.setattr(discovery, "entry_points", installed)
    registry = discover_models(strict=True)
    assert registry.engine_class(name) is minimal_engine_namespace["MyEngine"]
    assert (
        registry.create(name, default_language="auto").config.public_dump()["default_language"]
        == "auto"
    )
    report = check_entrypoints(registry)
    assert report.passed, report.issues
    _append_example({}, "plugin-entry-points", "### Inspect the installed entry")
    assert capsys.readouterr().out.splitlines() == [
        "my-engine my-engine base",
        "['my-engine/base']",
        "my_engine:create_base",
    ]


def test_guide_recorded_output(
    live_preset: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    from standard_asr.compliance import check_entrypoints

    assert check_entrypoints(strict_discovery=True).passed
    script = _run_script("compliance")
    assert script["LiveEnglish"] is live_preset["LiveEnglish"]
    assert capsys.readouterr().out.splitlines() == [
        "Batch 6400 meters",
        "Stream 6400 meters",
        "info audio_conversion",
        "info audio_conversion",
        "warning segment_timestamps_unavailable",
    ]
