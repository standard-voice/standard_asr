# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Run application examples against an isolated model registry and a PCM recording."""

from __future__ import annotations

import re
import wave
from importlib.metadata import EntryPoint, EntryPoints
from pathlib import Path
from typing import Any, ClassVar, Literal

import pytest

from standard_asr import RuntimeParams, TranscriptionResult
from standard_asr.engine import (
    NO_ARTIFACT_LIFECYCLE,
    BaseConfig,
    BaseProperties,
    BatchCapabilities,
    Capabilities,
    DeclaredEngineMetadata,
    DeviceConfigMixin,
    EngineBase,
    InputKind,
    PreparedAudio,
)
from standard_asr.plugins import discovery

_PAGES = Path(__file__).resolve().parents[1] / "docs" / "content"


def _examples(path: str) -> list[str]:
    source = (_PAGES / path).read_text(encoding="utf-8")
    return re.findall(r"```python\n(.*?)```", source, re.DOTALL)


class _Config(DeviceConfigMixin, BaseConfig[Literal["faster-whisper"]]):
    engine: Literal["faster-whisper"] = "faster-whisper"


class SampleEngine(EngineBase):
    """Count samples so each example has to find and decode the correct file."""

    properties: ClassVar[BaseProperties] = BaseProperties(
        engine_id="faster-whisper",
        model_name="tiny",
        protocol_version="0.2.0",
        accepted_input={InputKind.ARRAY},
        accepted_sample_rates=[16000],
        native_sample_rate=16000,
        selectable_languages=[],
    )
    config_type: ClassVar[type[BaseConfig[str]] | None] = _Config
    declared_capabilities: ClassVar[Capabilities] = Capabilities(batch=BatchCapabilities())
    declared_metadata: ClassVar[DeclaredEngineMetadata] = DeclaredEngineMetadata(
        artifacts=NO_ARTIFACT_LIFECYCLE
    )

    def __init__(self, **kwargs: Any) -> None:
        self.config = _Config(**kwargs)

    def _transcribe(self, prepared: PreparedAudio, params: RuntimeParams) -> TranscriptionResult:
        assert prepared.array is not None
        return TranscriptionResult(text=f"Decoded {prepared.array.size} samples")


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
