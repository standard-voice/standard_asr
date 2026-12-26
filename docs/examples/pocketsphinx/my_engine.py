# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the two PocketSphinx presets from the Standard ASR engine guides."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any, ClassVar, Literal

from standard_asr import AudioProcessingError, EngineContractError, TranscriptionError
from standard_asr.audio.wire import pcm16_encode
from standard_asr.engine import (
    NO_ARTIFACT_LIFECYCLE,
    AudioFormat,
    BaseConfig,
    BaseProperties,
    BatchCapabilities,
    Capabilities,
    DeclaredEngineMetadata,
    EngineBase,
    InputKind,
    LanguageConfigMixin,
    PreparedAudio,
    RuntimeParams,
    SampleRateRange,
    StreamingCapabilities,
    TraitFlagCapability,
    TranscriptionEvent,
    TranscriptionResult,
    TranscriptionSession,
)


class MyConfig(LanguageConfigMixin, BaseConfig[Literal["my-engine"]]):
    """Use the language of the model included in PocketSphinx."""

    engine: Literal["my-engine"] = "my-engine"
    default_language: str | None = "en"


class EnglishProps(BaseProperties):
    """Ask the core for a waveform at the rate the decoder expects."""

    engine_id: str = "my-engine"
    model_name: str = "english"
    protocol_version: str = "0.2.0"
    accepted_input: set[InputKind] = {InputKind.ARRAY}
    native_sample_rate: int = 16000
    accepted_sample_rates: list[int] | SampleRateRange | Literal["any"] = [16000]
    selectable_languages: list[str] = ["en"]


class English(EngineBase):
    """Decode a short recording in one pass with a fresh decoder."""

    properties: ClassVar[BaseProperties] = EnglishProps()
    config_type: ClassVar[type[BaseConfig[str]] | None] = MyConfig
    declared_capabilities: ClassVar[Capabilities] = Capabilities(batch=BatchCapabilities())
    declared_metadata: ClassVar[DeclaredEngineMetadata] = DeclaredEngineMetadata(
        artifacts=NO_ARTIFACT_LIFECYCLE
    )

    def __init__(self, **settings: Any) -> None:
        self.config = MyConfig.from_env("my-engine", **settings)

    def _transcribe(self, prepared: PreparedAudio, params: RuntimeParams) -> TranscriptionResult:
        samples = prepared.array
        if samples is None or prepared.sample_rate != 16000:
            raise EngineContractError("Expected a 16 kHz waveform.")
        if samples.ndim != 1:
            raise AudioProcessingError("Pass a mono waveform with shape (frames,).")
        if samples.size == 0:
            return TranscriptionResult(text="", duration=0.0)
        pcm = pcm16_encode(samples)
        try:
            from pocketsphinx import Decoder

            decoder = Decoder()
            decoder.start_utt()
            decoder.process_raw(pcm, full_utt=True)
            decoder.end_utt()
            hypothesis = decoder.hyp()
        except Exception as exc:
            raise TranscriptionError("PocketSphinx could not decode the recording.") from exc

        return TranscriptionResult(
            text=hypothesis.hypstr if hypothesis is not None else "",
            duration=len(samples) / prepared.sample_rate,
        )


class LiveProps(EnglishProps):
    """Accept signed 16-bit PCM for live input."""

    model_name: str = "live"
    wire_encodings: list[str] | None = ["pcm_s16le"]


class LiveSession(TranscriptionSession):
    """Use one decoder and one caption segment for the entire utterance."""

    def __init__(self, recording: PreparedAudio | None) -> None:
        super().__init__()
        self.recording = recording

    async def _open(self) -> None:
        if self.recording is None:
            return
        samples = self.recording.array
        if samples is None or samples.ndim != 1:
            raise AudioProcessingError("Use a mono recording.")
        self.feed(pcm16_encode(samples[i : i + 1600]) for i in range(0, len(samples), 1600))

    async def _produce(self) -> AsyncIterator[TranscriptionEvent]:
        from pocketsphinx import Decoder

        decoder = None
        previous = ""
        sent_partial = False
        async for chunk in self.audio_chunks():
            if not chunk:
                continue
            if len(chunk) % 2:
                yield TranscriptionEvent.make_error("incomplete_pcm_sample")
                return
            if decoder is None:
                decoder = await asyncio.to_thread(Decoder)
                decoder.start_utt()
            await asyncio.to_thread(decoder.process_raw, chunk)
            hypothesis = decoder.hyp()
            text = hypothesis.hypstr if hypothesis is not None else ""
            if text != previous:
                yield TranscriptionEvent.partial("utterance", text)
                previous = text
                sent_partial = True

        if decoder is None:
            return
        await asyncio.to_thread(decoder.end_utt)
        hypothesis = decoder.hyp()
        text = hypothesis.hypstr if hypothesis is not None else ""
        if sent_partial or text:
            yield TranscriptionEvent.final("utterance", text)


class LiveEnglish(English):
    """Accept microphone chunks or feed a recording to the same live session."""

    properties: ClassVar[BaseProperties] = LiveProps()
    declared_capabilities: ClassVar[Capabilities] = Capabilities(
        batch=BatchCapabilities(),
        streaming_input=TraitFlagCapability(supported=True),
        streaming_output=TraitFlagCapability(supported=True),
        streaming=StreamingCapabilities(emits_partials=TraitFlagCapability(supported=True)),
    )

    def _start_transcription(
        self,
        *,
        gated_params: RuntimeParams,
        audio_format: AudioFormat | None,
        prepared_audio: PreparedAudio | None,
    ) -> TranscriptionSession:
        return LiveSession(prepared_audio)
