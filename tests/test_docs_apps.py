# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Run application examples against an isolated model registry and a PCM recording."""

from __future__ import annotations

import asyncio
import json
import re
import sys
import wave
from collections.abc import AsyncGenerator, AsyncIterator
from importlib.metadata import EntryPoint, EntryPoints
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar, Literal

import pytest

from standard_asr import RuntimeParams, TranscriptionResult
from standard_asr.engine import (
    NO_ARTIFACT_LIFECYCLE,
    AudioFormat,
    BaseConfig,
    BaseProperties,
    BatchCapabilities,
    Capabilities,
    DeclaredEngineMetadata,
    DeviceConfigMixin,
    EngineBase,
    GuidanceCapabilities,
    InputKind,
    LanguageCapabilities,
    LanguageConfigMixin,
    LanguageOverrideCapability,
    PhraseHintsCapability,
    PreparedAudio,
    PromptCapability,
    ReconnectCapability,
    Segment,
    StreamingCapabilities,
    TraitFlagCapability,
    TranscriptionEvent,
    TranscriptionSession,
    Word,
    WordTimestampGranularity,
    WordTimestampsCapability,
)
from standard_asr.plugins import discovery

_PAGES = Path(__file__).resolve().parents[1] / "docs" / "content"


def _examples(path: str) -> list[str]:
    source = (_PAGES / path).read_text(encoding="utf-8")
    return re.findall(r"```python\n(.*?)```", source, re.DOTALL)


class _Config(LanguageConfigMixin, DeviceConfigMixin, BaseConfig[Literal["faster-whisper"]]):
    engine: Literal["faster-whisper"] = "faster-whisper"
    default_language: str | None = "auto"


class _CaptionSession(TranscriptionSession):
    """Revise an earlier segment, lose audio and leave a guess unfinished."""

    def __init__(self, prepared: PreparedAudio | None) -> None:
        super().__init__()
        self.prepared = prepared

    async def _produce(self) -> AsyncIterator[TranscriptionEvent]:
        if self.prepared is None:
            pcm = b"".join([chunk async for chunk in self.audio_chunks()])
            assert pcm == b"\x00\x80\x00\x40" + bytes(31996)
        else:
            assert self.prepared.array is not None and self.prepared.array.size == 16000
        yield TranscriptionEvent.partial("a", "Tea")
        yield TranscriptionEvent.final("a", "Tea")
        yield TranscriptionEvent.final("b", " now.")
        yield TranscriptionEvent.supersede(["a"], ["c"])
        yield TranscriptionEvent.closed("c", "Coffee")
        self.note_reconnect(0.7, 0.8, content_lost=True)
        yield TranscriptionEvent.partial("d", " Or")


class SampleEngine(EngineBase):
    """Count samples so each example has to find and decode the correct file."""

    properties: ClassVar[BaseProperties] = BaseProperties(
        engine_id="faster-whisper",
        model_name="tiny",
        protocol_version="0.2.0",
        accepted_input={InputKind.ARRAY},
        accepted_sample_rates=[16000],
        native_sample_rate=16000,
        selectable_languages=["auto", "en", "es"],
        detectable_languages=["en", "es"],
    )
    config_type: ClassVar[type[BaseConfig[str]] | None] = _Config
    declared_capabilities: ClassVar[Capabilities] = Capabilities(
        streaming_input=TraitFlagCapability(supported=True),
        streaming_output=TraitFlagCapability(supported=True),
        streaming=StreamingCapabilities(
            emits_partials=TraitFlagCapability(supported=True),
            re_segments=TraitFlagCapability(supported=True),
            reconnect=ReconnectCapability(mode="lossy"),
        ),
        batch=BatchCapabilities(
            language=LanguageCapabilities(
                runtime_override=LanguageOverrideCapability(supported=True)
            ),
            word_timestamps=WordTimestampsCapability(
                supported=True, granularities=["word", "segment"]
            ),
            guidance=GuidanceCapabilities(
                prompt=PromptCapability(supported=True),
                phrase_hints=PhraseHintsCapability(supported=True),
            ),
        ),
    )
    declared_metadata: ClassVar[DeclaredEngineMetadata] = DeclaredEngineMetadata(
        artifacts=NO_ARTIFACT_LIFECYCLE
    )

    def __init__(self, **kwargs: Any) -> None:
        self.config = _Config(**kwargs)

    def _start_transcription(
        self,
        *,
        gated_params: RuntimeParams,
        audio_format: AudioFormat | None,
        prepared_audio: PreparedAudio | None,
    ) -> TranscriptionSession:
        return _CaptionSession(prepared_audio)

    def _transcribe(self, prepared: PreparedAudio, params: RuntimeParams) -> TranscriptionResult:
        assert prepared.array is not None
        text = f"Decoded {prepared.array.size} samples"
        if params.word_timestamps is None:
            return TranscriptionResult(text=text)
        duration = prepared.array.size / 16000
        words = None
        if params.word_timestamps == WordTimestampGranularity.WORD:
            words = [
                Word(start=i * duration / 3, end=(i + 1) * duration / 3, text=word)
                for i, word in enumerate(text.split())
            ]
        segment = Segment(start=0, end=duration, text=text, words=words)
        return TranscriptionResult(text=text, segments=[segment], words=words)


@pytest.fixture
def recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with wave.open("speech.wav", "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x80\x00\x40" + bytes(31996))

    # Override only entry point enumeration. The examples still import the
    # library, discover the model, load its class and negotiate the audio.
    def installed(*, group: str) -> EntryPoints:
        assert group == "standard_asr.models"
        entry = EntryPoint("faster-whisper/tiny", f"{__name__}:SampleEngine", group)
        return EntryPoints([entry])

    monkeypatch.setattr(discovery, "entry_points", installed)


def test_first_transcription(recording: None, capsys: pytest.CaptureFixture[str]) -> None:
    (program,) = _examples("quickstart.md")
    namespace: dict[str, Any] = {}
    exec(compile(program, "transcribe.py", "exec", dont_inherit=True), namespace)
    assert namespace["engine"].config.device == "cpu"
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Decoded 16000 samples"
    assert any(line.startswith("audio_conversion ") for line in lines)


def test_readme_examples_follow_the_first_transcription(
    recording: None, capsys: pytest.CaptureFixture[str]
) -> None:
    readme = (_PAGES.parents[1] / "README.md").read_text(encoding="utf-8")
    first, capabilities = re.findall(r"```python\n(.*?)```", readme, re.DOTALL)
    assert [first] == _examples("quickstart.md")
    namespace: dict[str, Any] = {}
    exec(compile(first, "README.md", "exec", dont_inherit=True), namespace)
    assert capsys.readouterr().out.startswith("Decoded 16000 samples\n")
    exec(compile(capabilities, "README.md", "exec", dont_inherit=True), namespace)
    assert capsys.readouterr().out.splitlines() == ["['faster-whisper/tiny']", "True", "True"]


def test_interface_examples_require_live_input_before_using_a_format(recording: None) -> None:
    """A batch engine can recommend a format but cannot accept microphone audio."""
    path = "reference/interface.md"
    namespace: dict[str, Any] = {}
    for program in _examples(path):
        exec(compile(program, path, "exec", dont_inherit=True), namespace)

    class BatchOnly(SampleEngine):
        declared_capabilities: ClassVar[Capabilities] = Capabilities(batch=BatchCapabilities())

    engine = SampleEngine()
    batch = BatchOnly()
    result = namespace["transcribe_file"](batch, "speech.wav")
    assert result.text == "Decoded 16000 samples"
    recommended = batch.recommended_wire_format()
    assert recommended is not None
    assert namespace["microphone_format"](engine) == recommended
    with pytest.raises(ValueError, match="accepts live audio"):
        namespace["microphone_format"](batch)


def _run_guide(name: str) -> dict[str, Any]:
    path = f"app-developers/{name}.md"
    programs = _examples(path)
    assert programs
    namespace: dict[str, Any] = {}
    for program in programs:
        exec(compile(program, path, "exec", dont_inherit=True), namespace)
    return namespace


def test_download_example_reports_partial_success(
    recording: None, capsys: pytest.CaptureFixture[str]
) -> None:
    from standard_asr import (
        ArtifactAcquisitionError,
        ArtifactAction,
        ArtifactReport,
        ArtifactRequirement,
    )

    example = _run_guide("model-files")
    assert example["download"]().readiness == "not_applicable"

    # A download can uncover a license requirement after fetching the weights.
    # The same action can appear on the error and on the failed requirement.
    terms = ArtifactAction(kind="accept_terms", message="Review the terms")
    report = ArtifactReport.from_requirements(
        mode="batch",
        applicable=True,
        requirements=(
            ArtifactRequirement(
                artifact_id="weights",
                label="Weights",
                state="ready",
                required_for_inference=True,
                can_acquire_now=False,
                may_acquire_during_inference=False,
                source_is_mutable=False,
            ),
            ArtifactRequirement(
                artifact_id="dictionary",
                label="Dictionary",
                state="missing",
                required_for_inference=True,
                can_acquire_now=False,
                may_acquire_during_inference=False,
                source_is_mutable=False,
                acquisition_blocker="action_required",
                required_actions=(terms,),
            ),
        ),
    )
    failure = ArtifactAcquisitionError(
        "Cannot download dictionary",
        reason="action_required",
        report=report,
        required_actions=(terms,),
    )

    class Blocked:
        def acquire_artifacts(self, context: object, *, progress: object) -> None:
            raise failure

    example["engine"] = Blocked()
    with pytest.raises(ArtifactAcquisitionError) as raised:
        example["download"]()
    assert raised.value is failure
    output = capsys.readouterr().out
    assert "Weights ready" in output and "Dictionary missing" in output
    assert output.count(terms.message) == 1


def test_audio_examples_use_the_original_recording(recording: None) -> None:
    import base64

    import numpy as np

    example = _run_guide("audio")
    source = Path("speech.wav").read_bytes()
    assert example["upload"].data == source
    assert base64.b64decode(example["encoded"].value, validate=True) == source
    waveform = example["waveform"]
    pcm = example["audio"]
    assert waveform.sample_rate == pcm.sample_rate == 16000
    assert waveform.samples.shape == (16000,)
    np.testing.assert_array_equal(pcm.samples, waveform.samples)
    np.testing.assert_array_equal(pcm.samples[:2], [-1.0, 0.5])
    assert example["engine"].transcribe(pcm).text == "Decoded 16000 samples"
    for name in ("url", "obj"):
        assert not example["can_accept"](example[name], example["accepted"])


def test_request_options_match_the_selected_model(recording: None) -> None:
    from standard_asr import DIARIZE, UnsupportedFeatureError

    example = _run_guide("request-options")
    assert not example["can_limit"]
    assert [w.text for w in example["timed_result"].words] == ["Decoded", "16000", "samples"]
    assert example["request"].diarization is None
    engine = example["engine"]
    assert engine.transcribe("speech.wav", example["meeting"]).text == "Decoded 16000 samples"
    with pytest.raises(UnsupportedFeatureError):
        engine.transcribe("speech.wav", RuntimeParams(diarization=DIARIZE))
    result = engine.transcribe(
        "speech.wav", RuntimeParams(language="auto", candidate_languages=example["choices"])
    )
    assert any(d.code == "candidate_languages_ignored" for d in result.diagnostics)

    optional = example["registry"].create(example["key"], device="cpu", strict=False)
    result = optional.transcribe("speech.wav", RuntimeParams(diarization=DIARIZE))
    assert any(d.code == "unsupported_parameter_ignored" for d in result.diagnostics)


def test_options_respect_limits_on_the_instance(
    recording: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The model can still support timing and language selection with fewer choices."""
    from standard_asr.engine import CandidateLanguagesCapability, CandidateLanguagesConstraints

    def limits(maximum: int, *, include_word: bool) -> Capabilities:
        return Capabilities(
            batch=BatchCapabilities(
                language=LanguageCapabilities(
                    runtime_override=LanguageOverrideCapability(supported=True),
                    candidate_languages=CandidateLanguagesCapability(
                        supported=True, constraints=CandidateLanguagesConstraints(max=maximum)
                    ),
                ),
                word_timestamps=WordTimestampsCapability(
                    supported=True,
                    granularities=["word", "segment"] if include_word else ["segment"],
                ),
            )
        )

    declared = limits(2, include_word=True)
    effective = limits(1, include_word=False)
    assert declared.covers(effective)
    monkeypatch.setattr(SampleEngine, "declared_capabilities", declared)
    full = _run_guide("request-options")
    assert full["can_limit"]
    assert full["timed_result"].words
    capsys.readouterr()

    monkeypatch.setattr(SampleEngine, "effective_capabilities", property(lambda self: effective))
    example = _run_guide("request-options")
    assert not example["can_limit"]
    assert "timed_result" not in example
    assert "Choose a different model for word times." in capsys.readouterr().out


def test_selection_and_switching(recording: None) -> None:
    example = _run_guide("discover-and-use")
    assert example["registry"].names() == ["faster-whisper/tiny"]
    assert "device" in example["schema"]["properties"]
    assert not example["offer_speaker_labels"]
    assert example["result"].text == "Decoded 16000 samples"


def test_form_uses_the_selected_schema_and_keeps_secrets_off_screen(recording: None) -> None:
    from standard_asr import ConfigurationRequiredError

    form = _run_guide("settings")
    prompts: list[str] = []

    def answer(prompt: str) -> str:
        prompts.append(prompt)
        return {"device": "cpu", "tags": '["talk"]'}.get(prompt.split()[0], "")

    form["input"] = answer
    engine = form["configure"]("faster-whisper/tiny")
    assert engine.config.device == "cpu"
    assert not any(p.startswith(("engine ", "strict ", "allow_private_urls ")) for p in prompts)

    # Try the form with a plugin from another guide. The caller can build
    # the form even though it cannot construct the engine without a key.
    service: dict[str, Any] = {}
    source = _examples("engine-authors/configuration.md")[0]
    exec(compile(source, "service.py", "exec", dont_inherit=True), service)
    config = service["ServiceConfig"]
    schema = config.model_json_schema()
    hidden: list[str] = []

    def password(prompt: str) -> str:
        hidden.append(prompt)
        return "  test credential  " if len(hidden) > 1 else ""

    form["getpass"] = password
    with pytest.raises(ConfigurationRequiredError):
        config.from_env("my-service", environ={}, **form["ask"](schema))
    values = form["ask"](schema)
    assert hidden == ["api_key * (hidden): "] * 2
    assert not any("api_key" in p for p in prompts)
    assert "region" not in values
    settings = config.from_env("my-service", environ={}, **values)
    assert settings.region == "east" and settings.tags == ["talk"]
    assert settings.api_key.get_secret_value() == "  test credential  "
    assert "test credential" not in str(settings.public_dump())


def test_picker_discovers_new_presets_without_an_application_edit(
    recording: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (source,) = _examples("two-engines.md")
    program = compile(source, "pick.py", "exec", dont_inherit=True)
    example = _PAGES.parent / "examples" / "pocketsphinx" / "my_engine.py"
    plugin = ModuleType("my_engine")
    monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
    exec(compile(example.read_bytes(), str(example), "exec", dont_inherit=True), vars(plugin))
    entries: list[EntryPoint] = []

    def installed(*, group: str) -> EntryPoints:
        assert group == "standard_asr.models"
        return EntryPoints(entries)

    def run(*args: str) -> None:
        monkeypatch.setattr(sys, "argv", ["pick.py", *args])
        exec(program, {})

    monkeypatch.setattr(discovery, "entry_points", installed)
    with pytest.raises(SystemExit, match="Install a plugin"):
        run()

    group = "standard_asr.models"
    entries.append(EntryPoint("my-engine/english", "my_engine:English", group))
    with pytest.raises(SystemExit) as exit_status:
        run()
    assert exit_status.value.code is None
    assert capsys.readouterr().out == "my-engine/english\n"
    run("my-engine/english")
    assert capsys.readouterr().out.splitlines() == [
        "Live captions: False",
        "Offer Spanish: False",
    ]
    for tag in ("en", "es"):
        with pytest.raises(SystemExit, match=f"does not offer {tag}"):
            run("my-engine/english", "never-open.wav", "--language", tag)
    capsys.readouterr()
    with pytest.raises(SystemExit, match="available model keys"):
        run("faster-whisper/tiny")
    entries.append(EntryPoint("faster-whisper/tiny", f"{__name__}:SampleEngine", group))
    with pytest.raises(SystemExit) as exit_status:
        run()
    assert exit_status.value.code is None
    assert capsys.readouterr().out.splitlines() == ["faster-whisper/tiny", "my-engine/english"]
    run("faster-whisper/tiny", "speech.wav")
    output = capsys.readouterr()
    assert output.out.splitlines() == [
        "Live captions: True",
        "Offer Spanish: True",
        "Decoded 16000 samples",
    ]
    assert "audio_conversion" in output.err

    requests: list[str | None] = []

    def capture(
        self: SampleEngine, prepared: PreparedAudio, params: RuntimeParams
    ) -> TranscriptionResult:
        assert prepared.array is not None
        requests.append(params.language)
        return TranscriptionResult(text="Received the recording")

    monkeypatch.setattr(SampleEngine, "_transcribe", capture)
    with pytest.raises(SystemExit, match="does not offer fr"):
        run("faster-whisper/tiny", "never-open.wav", "--language", "fr")
    run("faster-whisper/tiny", "speech.wav", "--language", "es")
    run("faster-whisper/tiny", "speech.wav")
    assert requests == ["es", "auto"]

    from standard_asr import ArtifactAcquisitionError

    def blocked(*args: object) -> None:
        raise ArtifactAcquisitionError("Denied", reason="downloads_disabled")

    monkeypatch.setattr(SampleEngine, "_transcribe", blocked)
    with pytest.raises(SystemExit, match="downloads_disabled.*standard-asr status faster-whisper"):
        run("faster-whisper/tiny", "speech.wav")


def test_subtitles_keep_the_text_and_label_only_webvtt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    example = _run_guide("results")
    assert capsys.readouterr().out.splitlines() == ["Ready? Yes.", "A Ready", "B Yes"]
    assert example["first"].speaker is None
    assert example["result"] == example["checked"]
    srt = (tmp_path / "speech.srt").read_text(encoding="utf-8")
    vtt = (tmp_path / "speech.vtt").read_text(encoding="utf-8")
    assert "00:00:00,000 --> 00:00:00,500\nReady?" in srt
    assert "00:00:00,700 --> 00:00:01,000\nYes." in srt
    assert "<v A>Ready?" in vtt and "<v B>Yes." in vtt


def test_upgrade_example_uses_stable_text_on_both_events(
    capsys: pytest.CaptureFixture[str],
) -> None:
    (example,) = _examples("upgrade.md")
    exec(compile(example, "upgrade.md", "exec", dont_inherit=True), {})
    output = capsys.readouterr().out.strip()
    assert output == "'go ' 'go back'"
    assert f"`{output}`" in (_PAGES / "upgrade.md").read_text(encoding="utf-8")


def test_troubleshooting_covers_library_errors(
    recording: None, capsys: pytest.CaptureFixture[str]
) -> None:
    import standard_asr
    from standard_asr import StandardASRError

    guide = (_PAGES / "app-developers/errors.md").read_text(encoding="utf-8")
    for name in standard_asr.__all__:
        member = getattr(standard_asr, name)
        if isinstance(member, type) and issubclass(member, StandardASRError):
            assert f"`{name}`" in guide
    example = _run_guide("errors")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Choose a model that can identify speakers in recordings."
    assert "The transcript has no speaker labels." in lines
    assert "labeled" not in example
    assert example["result"].text == "Decoded 16000 samples"


def test_live_captions_distinguish_done_from_a_complete_recording(
    recording: None, capsys: pytest.CaptureFixture[str]
) -> None:
    example = _run_guide("streaming")
    asyncio.run(example["main"]())
    lines = capsys.readouterr().out.splitlines()
    assert "Tea now." in lines
    assert " now." in lines
    assert "Coffee now. Or" in lines
    assert "Stream warning content_lost" in lines
    assert "warning segment_timestamps_unavailable" in lines
    assert lines[-2].startswith("Some audio is missing.")
    assert lines[-1] == "Incomplete Coffee now."
    assert not any(line.startswith("Result ") for line in lines)


@pytest.mark.parametrize("short", [False, True])
def test_caption_program_compares_the_recording_with_its_header(
    recording: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    short: bool,
) -> None:
    async def read_all(session: _CaptionSession) -> AsyncIterator[TranscriptionEvent]:
        size = sum([len(chunk) async for chunk in session.audio_chunks()])
        yield TranscriptionEvent.final("a", f"{size} bytes")

    monkeypatch.setattr(_CaptionSession, "_produce", read_all)
    if short:
        clip = Path("speech.wav")
        clip.write_bytes(clip.read_bytes()[:-3200])
    asyncio.run(_run_guide("streaming")["main"]())
    output = capsys.readouterr().out
    if short:
        assert "fewer frames" in output
        assert output.endswith("Incomplete 28800 bytes\n")
    else:
        assert output.endswith("Result 32000 bytes\n")


def test_caption_trace_matches_the_display_and_the_final_result(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from standard_asr.compliance import check_event_sequence
    from standard_asr.runtime.streaming import StreamReducer

    example = _run_guide("caption-updates")
    output = capsys.readouterr().out
    page = (_PAGES / "app-developers/caption-updates.md").read_text(encoding="utf-8")
    (trace,) = re.findall(r"```text\n(.*?)```", page, re.DOTALL)
    assert output.startswith(trace)
    assert "Cancel B\n" in output and "Cancel E\n" in output
    events = example["events"]
    path = _PAGES.parent / "site" / "components" / "caption-steps.json"
    steps = json.loads(path.read_text(encoding="utf-8"))
    assert events == [TranscriptionEvent.model_validate(step["event"]) for step in steps]
    assert check_event_sequence(events).passed
    reducer = StreamReducer()
    for event in events:
        reducer.add(event)
    assert reducer.result().text == example["caption"] == "Meet at five in room 10. Bring a map."
    assert example["processed"] == example["texts"]

    # A closed final can replace earlier stable text with an empty string.
    canceled: list[str] = []
    example["update_work"](
        example["processed"], TranscriptionEvent.closed("C", ""), print, canceled.append
    )
    assert canceled == ["C"] and "C" not in example["processed"]


def test_caption_guide_also_handles_replacement_at_the_start() -> None:
    """Keep the first-segment case even though the interactive example splits the middle."""
    from standard_asr import TranscriptionEvent as Event
    from standard_asr.compliance import check_event_sequence
    from standard_asr.runtime.streaming import StreamReducer, reduce_event

    example = _run_guide("caption-updates")
    events = [
        Event.partial("a", "Meet at four", stable_text="Meet at "),
        Event.final("a", "Meet at five"),
        Event.final("b", " on Friday."),
        Event.supersede(["a"], ["c", "d"]),
        Event.final("d", " five"),
        Event.closed("c", "Meet at"),
        Event.closed("d", " 5"),
        Event.done(),
    ]
    assert check_event_sequence(events).passed
    reducer = StreamReducer()
    order: list[str] = []
    texts: dict[str, str] = {}
    processed: dict[str, str] = {}
    canceled: list[str] = []
    for event in events:
        reducer.add(event)
        if event.is_content:
            reduce_event(order, texts, event)
        example["update_work"](processed, event, print, canceled.append)
    assert order == ["c", "d", "b"]
    assert canceled == ["a", "d"]
    assert processed == texts
    assert reducer.result().text == "".join(texts[key] for key in order) == "Meet at 5 on Friday."


def test_home_page_replays_a_correction_in_the_middle_of_a_caption() -> None:
    from standard_asr.compliance import check_event_sequence
    from standard_asr.runtime.streaming import StreamReducer, reduce_event

    path = _PAGES.parent / "site" / "components" / "caption-steps.json"
    steps = json.loads(path.read_text(encoding="utf-8"))
    events = [TranscriptionEvent.model_validate(step["event"]) for step in steps]
    supported = TraitFlagCapability(supported=True)
    caps = Capabilities(
        streaming_output=supported,
        streaming=StreamingCapabilities(
            emits_partials=supported, partial_stability=supported, re_segments=supported
        ),
    )
    report = check_event_sequence(events, capabilities=caps)
    assert report.passed, report.issues
    assert events[0].stable_text == "Meet at "
    order: list[str] = []
    texts: dict[str, str] = {}
    captions: list[str] = []
    reducer = StreamReducer()
    for event in events:
        reducer.add(event)
        if event.is_content:
            reduce_event(order, texts, event)
        if event.type == "supersede":
            assert order == ["A", "D", "E", "C"]
            assert set(texts) == {"A", "C"}
        captions.append("".join(texts.get(key, "") for key in order))
    assert captions == [
        "Meet at four",
        "Meet at five",
        "Meet at five in room ten.",
        "Meet at five in room ten. Bring a map.",
        "Meet at five Bring a map.",
        "Meet at five ten. Bring a map.",
        "Meet at five in room ten. Bring a map.",
        "Meet at five in room 10. Bring a map.",
        "Meet at five in room 10. Bring a map.",
    ]
    assert events[-2].finality == "closed"
    assert reducer.result().text == captions[-1]


def test_streaming_spec_examples_agree_on_the_surviving_words(recording: None) -> None:
    engine = SampleEngine()
    _, captions, update, transcribe = _examples("specification/streaming.md")
    _, bridge = _examples("specification/streaming-sessions.md")
    example: dict[str, Any] = {}
    for code in (captions, update, transcribe, bridge):
        exec(code, example)
    with wave.open("speech.wav", "rb") as source:
        chunks = list(iter(lambda: source.readframes(1600), b""))

    displayed: list[str] = []
    errors: list[TranscriptionEvent] = []
    live, _ = asyncio.run(example["captions"](engine, chunks, displayed.append, errors.append))
    assert displayed[-2:] == ["Coffee now. Or", "Coffee now."]
    assert [event.code for event in errors] == ["content_lost"]

    events: list[TranscriptionEvent] = []
    whole, _ = asyncio.run(example["transcribe_file"](engine, "speech.wav", events.append))
    collected: list[TranscriptionEvent] = []
    session = engine.start_transcription(audio_format=engine.recommended_wire_format())
    sync, _ = example["run_session"](session, chunks, collected.append)
    assert collected == events
    assert live == whole == sync
    assert live.text == displayed[-1]

    acted: dict[str, str] = {}
    canceled: list[str] = []
    for event in events:
        example["update_work"](acted, event, print, canceled.append)
    assert acted == {"b": " now.", "c": "Coffee"}
    assert canceled == ["a"]


def test_session_controls_receive_the_same_events(recording: None) -> None:
    from standard_asr import discover_models

    example = _run_guide("session-control")
    engine = discover_models().create("faster-whisper/tiny")
    events: list[TranscriptionEvent] = []
    whole, _ = asyncio.run(example["watch_recording"](engine, "speech.wav", events.append))
    assert events[-1].type == "done"
    assert any(e.code == "content_lost" for e in events)
    with wave.open("speech.wav", "rb") as source:
        chunks = list(iter(lambda: source.readframes(1600), b""))

    other: list[TranscriptionEvent] = []
    session, fmt = example["open_input"](engine, example["limits"])
    assert session.max_session_seconds == 3600
    assert fmt.sample_rate == 16000
    sync, _ = example["run_sync"](session, chunks, other.append)
    assert sync == whole and events == other

    if sys.version_info >= (3, 11):

        async def microphone() -> AsyncIterator[bytes]:
            for chunk in chunks:
                yield chunk

        other.clear()
        session, _ = example["open_input"](engine)
        manual, _ = asyncio.run(example["run_manual"](session, microphone(), other.append))
        assert manual == whole and events == other


@pytest.mark.parametrize("path", ["tools/command-line.md", "choose-a-plugin.md"])
def test_cli_examples_run_with_an_installed_preset(
    path: str, recording: None, capsys: pytest.CaptureFixture[str]
) -> None:
    import json
    import shlex

    from standard_asr.toolchain import cli

    page = (_PAGES / path).read_text(encoding="utf-8")
    checked_files = False
    for block in re.findall(r"```bash\n(.*?)```", page, re.DOTALL):
        lines = block.replace("\\\n", " ").splitlines()
        for index, line in enumerate(lines):
            command, *args = shlex.split(line)
            assert command == "standard-asr"
            if "--require-ready" in args:
                assert args[0] == "status" and args[-1] == "&&"
                following = shlex.split(lines[index + 1])
                assert following[:3] == ["standard-asr", "transcribe", args[1]]
                checked_files = True
                args = args[:-1]
            assert cli.main(args) == 0
            output = capsys.readouterr()
            if "--json" in args:
                result = TranscriptionResult.model_validate(json.loads(output.out))
                assert result.segments and result.segments[0].timestamp_status == "measured"
                assert result.words is None
            elif args[0] == "transcribe":
                assert output.out == "Decoded 16000 samples\n"
    if path == "tools/command-line.md":
        assert checked_files


def test_http_client_posts_encoded_file_and_reads_nested_result(
    recording: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64
    import io
    import urllib.request

    from standard_asr.toolchain.server import TranscribeJsonRequest, TranscribeResponse

    def reply(request: urllib.request.Request, *, timeout: float) -> io.BytesIO:
        assert request.full_url.endswith("/v1/transcribe:json")
        assert request.get_header("Content-type") == "application/json"
        assert timeout > 0 and isinstance(request.data, bytes)
        body = TranscribeJsonRequest.model_validate_json(request.data)
        assert base64.b64decode(body.audio, validate=True) == Path("speech.wav").read_bytes()
        response = TranscribeResponse(model=body.model, result=TranscriptionResult(text="Hello."))
        return io.BytesIO(response.model_dump_json().encode())

    monkeypatch.setattr(urllib.request, "urlopen", reply)
    (program,) = _examples("tools/http.md")
    namespace: dict[str, Any] = {}
    exec(program, namespace)
    assert namespace["result"]["text"] == "Hello."


@pytest.mark.skipif(sys.version_info < (3, 11), reason="The client uses asyncio.TaskGroup.")
def test_socket_client_reads_past_done_and_reports_lost_audio(
    recording: None, capsys: pytest.CaptureFixture[str]
) -> None:
    import json
    from contextlib import asynccontextmanager

    from standard_asr.toolchain.server import StreamConfigRequest

    pytest.importorskip("websockets")
    namespace: dict[str, Any] = {"__name__": "stream_client"}
    exec("\n".join(_examples("tools/websocket.md")), namespace)

    class Replies:
        def __init__(self) -> None:
            self.sent: list[bytes | str] = []
            self.finished = asyncio.Event()

        async def send(self, message: bytes | str) -> None:
            self.sent.append(message)
            if message == "end":
                self.finished.set()

        async def __aiter__(self) -> AsyncIterator[str]:
            await asyncio.wait_for(self.finished.wait(), timeout=5)
            config = StreamConfigRequest.model_validate_json(self.sent[0])
            assert config.audio_format.sample_rate == 16000
            assert self.sent[-1] == "end"
            expected = b"\x00\x80\x00\x40" + bytes(31996)
            assert self.sent[1:-1] == [
                expected[i : i + 3200] for i in range(0, len(expected), 3200)
            ]
            yield TranscriptionEvent.final("a", "Tea").model_dump_json()
            yield TranscriptionEvent.final("b", " now").model_dump_json()
            yield TranscriptionEvent.supersede(["a"], ["c"]).model_dump_json()
            yield TranscriptionEvent.closed("c", "Coffee").model_dump_json()
            yield TranscriptionEvent.make_error("content_lost", recoverable=True).model_dump_json()
            yield TranscriptionEvent.partial("d", "?").model_dump_json()
            yield TranscriptionEvent.done().model_dump_json()
            last = {"level": "warning", "code": "last_report", "message": "Check the stream."}
            yield json.dumps({"type": "diagnostics", "diagnostics": [last]})

    @asynccontextmanager
    async def connect(url: str) -> AsyncGenerator[Replies, None]:
        assert url.endswith("/v1/stream/faster-whisper/tiny")
        yield Replies()

    namespace["connect"] = connect
    result, lost = asyncio.run(namespace["transcribe"]("speech.wav"))
    assert result.text == "Coffee now" and lost
    assert capsys.readouterr().out.endswith("warning last_report\n")


@pytest.mark.skipif(sys.version_info < (3, 11), reason="The client uses asyncio.TaskGroup.")
@pytest.mark.parametrize("case", ["complete", "short_file", "early_done"])
def test_socket_client_checks_that_the_sender_finished(recording: None, case: str) -> None:
    from contextlib import asynccontextmanager

    pytest.importorskip("websockets")
    namespace: dict[str, Any] = {"__name__": "stream_client"}
    exec("\n".join(_examples("tools/websocket.md")), namespace)
    if case == "short_file":
        clip = Path("speech.wav")
        clip.write_bytes(clip.read_bytes()[:-3200])

    class Replies:
        def __init__(self) -> None:
            self.ready = asyncio.Event()

        async def send(self, message: bytes | str) -> None:
            if case == "early_done" and isinstance(message, bytes):
                self.ready.set()
                await asyncio.Event().wait()  # Canceled by the reader.
            if message == "end":
                self.ready.set()

        async def __aiter__(self) -> AsyncIterator[str]:
            await self.ready.wait()
            yield TranscriptionEvent.final("a", "Tea").model_dump_json()
            yield TranscriptionEvent.done().model_dump_json()

    @asynccontextmanager
    async def connect(url: str) -> AsyncGenerator[Replies, None]:
        yield Replies()

    namespace["connect"] = connect
    result, incomplete = asyncio.run(asyncio.wait_for(namespace["transcribe"]("speech.wav"), 5))
    assert result.text == "Tea"
    assert incomplete is (case != "complete")


@pytest.mark.skipif(sys.version_info < (3, 11), reason="The client uses asyncio.TaskGroup.")
@pytest.mark.parametrize("flag", [None, "true", 1])
def test_socket_client_rejects_a_non_boolean_recovery_flag(recording: None, flag: object) -> None:
    from contextlib import asynccontextmanager

    pytest.importorskip("websockets")
    namespace: dict[str, Any] = {"__name__": "stream_client"}
    exec("\n".join(_examples("tools/websocket.md")), namespace)

    class Replies:
        async def send(self, message: bytes | str) -> None:
            pass

        async def __aiter__(self) -> AsyncIterator[str]:
            yield json.dumps({"type": "error", "code": "failed", "recoverable": flag})
            pytest.fail("The client kept reading after an invalid recovery flag.")

    @asynccontextmanager
    async def connect(url: str) -> AsyncGenerator[Replies, None]:
        yield Replies()

    namespace["connect"] = connect
    with pytest.raises(RuntimeError, match="Invalid recovery flag"):
        asyncio.run(namespace["transcribe"]("speech.wav"))
