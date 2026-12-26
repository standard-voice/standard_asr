# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Transcribe a recording or open a live session with a Standard ASR engine.

Use :class:`StandardASR` as the type of an engine in application code. In a plugin, subclass
:class:`EngineBase` to reuse request checks, audio preparation, diagnostic handling and the
asynchronous batch method. An implementation can also satisfy the protocol directly.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
from abc import ABC, abstractmethod
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, cast, final, runtime_checkable

from pydantic import ValidationError

from standard_asr.audio.conversion import PreparedAudio, execute_plan
from standard_asr.audio.format import AudioFormat
from standard_asr.audio.input import AudioInput, AudioInputLike, coerce_audio_input
from standard_asr.audio.negotiation import negotiate_or_raise
from standard_asr.audio.wire import CANONICAL_WIRE_ENCODING
from standard_asr.contract.artifacts import (
    ARTIFACT_BLOCKER_ACTION_REQUIRED,
    ARTIFACT_BLOCKER_DOWNLOADS_DISABLED,
    ARTIFACT_PROGRESS_FINALIZING,
    ARTIFACT_PROGRESS_RESOLVING,
    ARTIFACT_READY,
    ArtifactAction,
    ArtifactContext,
    ArtifactProgress,
    ArtifactProgressCallback,
    ArtifactReport,
    ArtifactRequirement,
)
from standard_asr.contract.capabilities import Capabilities, StreamingCapabilities
from standard_asr.contract.exceptions import (
    ArtifactAcquisitionError,
    ArtifactProgressCallbackError,
    ArtifactStatusError,
    ConfigError,
    EngineContractError,
    InvalidProviderParamError,
    TranscriptionError,
    UnsupportedFeatureError,
)
from standard_asr.contract.language import (
    AUTO,
    DIAG_LANGUAGE_FELL_BACK,
    DIAG_LANGUAGE_NOT_SELECTABLE,
    DIAG_LANGUAGE_REFINEMENT_ACCEPTED,
    effective_candidate_languages,
    effective_language,
    normalize_bcp47,
)
from standard_asr.contract.metadata import ArtifactDeclaration, DeclaredEngineMetadata
from standard_asr.contract.params import ProviderParams, RuntimeParams
from standard_asr.contract.properties import BaseProperties, sample_rate_accepted
from standard_asr.contract.protocol_version import require_supported_protocol
from standard_asr.contract.results import (
    ChannelResult,
    Diagnostic,
    Segment,
    TranscriptionResult,
    flat_words_missing_diagnostic,
    missing_words_counts,
    synthesize_segment_speaker,
    text_segments_diagnostics,
)
from standard_asr.runtime.config import BaseConfig
from standard_asr.runtime.downloads import allow_downloads
from standard_asr.runtime.gating import Mode, gate_params
from standard_asr.runtime.protocol_boundary import require_sync_result, safe_type_name
from standard_asr.runtime.streaming import TranscriptionSession

if TYPE_CHECKING:
    from standard_asr.runtime.streaming import StreamDeadlines


@runtime_checkable
class StandardASR(Protocol):
    """The interface an application can rely on across engines.

    A conforming object supplies these members and follows the protocol's behavior. An
    ``isinstance`` check can detect missing members. It cannot check their signatures, return
    values or behavior. Every engine exposes the streaming methods, including engines that reject
    streaming requests.

    :meth:`~standard_asr.plugins.discovery.ModelRegistry.create` checks the engine's protocol
    version. If you obtain an engine elsewhere, call :func:`require_engine_protocol` before using
    it. The version errors documented below describe the checks the core provides. An independent
    implementation can rely on the host to check once.

    Attributes:
        properties: Input kinds, languages, protocol version and other fixed properties of the
            preset.
        declared_capabilities: Features the preset can support across configurations. Use
            :meth:`supports` for the configured instance.
        declared_metadata: Additional declarations, including whether the preset manages model
            files.
    """

    properties: ClassVar[BaseProperties]
    declared_capabilities: ClassVar[Capabilities]
    declared_metadata: ClassVar[DeclaredEngineMetadata]

    @property
    def config(self) -> BaseConfig[str]:
        """The configuration this engine uses.

        Read settings here. Create a new engine to change them. An implementation can expose a
        more specific configuration type through this read-only interface.
        """
        ...

    def transcribe(
        self, audio: AudioInputLike, params: RuntimeParams | None = None
    ) -> TranscriptionResult:
        """Transcribe a complete recording and return one result.

        Read ``result.text`` for the transcript. Check ``result.diagnostics`` for audio
        conversions or options the engine could not apply. Use :meth:`start_transcription` for
        intermediate results.

        Args:
            audio: An audio input or a value the library can interpret as one. For example, pass a
                local path or an array with its sample rate.
            params: Options for this request. Omitting them uses the defaults in
                :class:`~standard_asr.contract.params.RuntimeParams`.

        Returns:
            A :class:`~standard_asr.contract.results.TranscriptionResult`, including optional
            segment, word and channel details.

        Raises:
            ProtocolCompatibilityError: The engine declares an incompatible protocol version.
            ConfigError: A setting is invalid, such as a default language the model cannot select.
            EngineContractError: An engine declaration or return value violates the protocol.
            UnsupportedFeatureError: The request asks for a feature, language or value the engine
                rejects.
            InvalidProviderParamError: The selected engine cannot use the supplied provider
                parameters.
            ValueError: The language data is malformed, for example a candidate list containing
                ``"auto"``.
            IncompatibleAudioInputError: No conversion can deliver the input to this engine.
            UnsafeAudioUrlError: The URL fails the audio URL policy.
            AudioProcessingError: The library cannot process the recording, for example because it
                exceeds a size limit.
            ArtifactUnavailableError: Required files are unavailable.
            ArtifactAcquisitionError: An attempt to obtain files during inference failed.
            TranscriptionError: The engine failed during inference.
        """
        ...

    async def transcribe_async(
        self, audio: AudioInputLike, params: RuntimeParams | None = None
    ) -> TranscriptionResult:
        """Await a complete transcript.

        Use this in asynchronous code when you need one result at the end. It accepts the same
        inputs and reports the same failures as :meth:`transcribe`.

        Args:
            audio: Complete recording.
            params: Options for this request.

        Returns:
            The completed :class:`~standard_asr.contract.results.TranscriptionResult`.
        """
        ...

    def start_transcription(
        self,
        *,
        audio_format: AudioFormat | None = None,
        params: RuntimeParams | None = None,
        audio: AudioInputLike | None = None,
        deadlines: StreamDeadlines | None = None,
    ) -> TranscriptionSession:
        """Create a session to read events as the engine works.

        Enter the returned object with ``async with``. Session creation is synchronous. Opening
        the session can still fail. Once the producer is running, read error events as well as
        transcript updates.

        For live audio, check ``supports("streaming_input")`` and pass ``audio_format``. For a
        complete recording, check ``supports("streaming_output")`` and pass ``audio``. Omitting
        both lets the engine interpret incoming chunks without a format declaration.

        Args:
            audio_format: Encoding, rate and channel count of incoming frames. Send bytes in that
                format. The core does not resample incremental input.
            params: Options for this session.
            audio: Complete recording to prepare before opening the session. Do not feed the same
                audio again.
            deadlines: Overrides for :class:`~standard_asr.runtime.streaming.StreamDeadlines`.
                Only fields you set explicitly take precedence over the engine's values.

        Returns:
            An unentered :class:`~standard_asr.runtime.streaming.TranscriptionSession`. Read its
            event stream once.

        Raises:
            ValueError: Both input arguments are present or the request has malformed language
                data.
            UnsupportedFeatureError: The engine rejects the streaming mode, frame format or a
                requested option. A mode or format mismatch still fails under best effort.
            ProtocolCompatibilityError: The engine declares an incompatible protocol version.
            ConfigError: The engine configuration is invalid.
            EngineContractError: A declaration or the type of the returned session violates the
                protocol.
            TypeError: The session subclass replaced a reserved attribute during construction.
            InvalidProviderParamError: The provider parameters do not match this engine.
            IncompatibleAudioInputError: No conversion can deliver the recording to the engine.
            UnsafeAudioUrlError: The URL of the recording fails validation.
            AudioProcessingError: Preparation of the recording failed.
            ArtifactUnavailableError: The engine needs files it cannot use.
            ArtifactAcquisitionError: An attempt to acquire files failed.
            TranscriptionError: The engine's session creation hook raised a validation error.
        """
        ...

    def supports(self, dot_path: str) -> bool:
        """Check a capability on this configured engine.

        Args:
            dot_path: Path such as ``"streaming_input"`` or ``"batch.word_timestamps"``.

        Returns:
            Whether the feature is supported. Unknown paths give ``False``. Check constraints
            separately to see whether a particular value is allowed.

        Raises:
            ProtocolCompatibilityError: The version check failed before the core could interpret
                the declaration.
        """
        ...

    def artifact_status(
        self,
        context: ArtifactContext | None = None,
    ) -> ArtifactReport:
        """Inspect the files one request would need, without downloading or loading them.

        Inspection uses best effort for standard parameters and language, even for a strict
        engine. Check the diagnostics for changes. A ready report cannot guarantee that the files
        remain available or that the request itself would pass strict checks.

        Args:
            context: Mode and request options. With no mode, prefer batch if available, then the
                sole available mode. Omitting the entire context also uses default request
                parameters.

        Returns:
            An :class:`~standard_asr.contract.artifacts.ArtifactReport`. Missing files and an
            unknown state can both be successful inspection results.

        Raises:
            ArtifactStatusError: Inspection failed unexpectedly.
            ConfigError: Settings are invalid or the mode cannot be inferred.
            InvalidProviderParamError: Provider parameters belong to another engine.
            ValueError: The requested mode is unavailable or the language data is malformed.
            EngineContractError: A declaration or the status report violates the protocol.
            ProtocolCompatibilityError: The engine declares an incompatible protocol version.
        """
        ...

    def acquire_artifacts(
        self,
        context: ArtifactContext | None = None,
        *,
        refresh: bool = False,
        progress: ArtifactProgressCallback | None = None,
    ) -> ArtifactReport:
        """Obtain available model files for a request and report the resulting state.

        The initial check can find work even if all required files are ready. An optional file can
        also be a target. The operation can leave files on disk if it fails. Check the status
        again before retrying.

        Args:
            context: Mode and options, resolved as in :meth:`artifact_status`.
            refresh: Also check unblocked mutable sources for a new version, including ready
                items.
            progress: Synchronous callback accepting one progress update and returning ``None``.
                It can run on another thread. Updates arrive in order without overlap.

        Returns:
            A report after acquisition, or the initial report if there was nothing to acquire.

        Raises:
            ArtifactAcquisitionError: The operation is blocked, an attempt failed or the final
                check found an unmet requirement.
            ArtifactProgressCallbackError: Acquisition and the final check succeeded but the
                callback failed. The error carries the final report.
            ArtifactStatusError: An initial or final inspection failed.
            ConfigError: Settings are invalid or the mode cannot be inferred.
            InvalidProviderParamError: Provider parameters belong to another engine.
            ValueError: The requested mode is unavailable or the language data is malformed.
            EngineContractError: A declaration, hook or report violates the protocol.
            ProtocolCompatibilityError: The engine declares an incompatible protocol version.
        """
        ...

    def recommended_wire_format(self) -> AudioFormat | None:
        """Suggest a format for incremental audio based on the model's input properties.

        Check ``supports("streaming_input")`` separately. Even a batch-only engine can recommend a
        format. A recommendation does not convert your microphone samples.

        Returns:
            A mono :class:`~standard_asr.audio.format.AudioFormat` with the required sample rate
            if set, otherwise the native rate. The first declared encoding wins, with
            ``"pcm_s16le"`` as the default. A model without a usable rate gives ``None``.

        Raises:
            ProtocolCompatibilityError: The version check failed before the core could read the
                input properties.
        """
        ...


def _canonical_language(tag: str) -> str:
    """Canonicalize a BCP-47 tag for case-insensitive matching, preserving AUTO.

    ``selectable_languages`` is normalized at declaration time
    (``BaseProperties`` validates class-level defaults too), but
    ``default_language`` lives on ``BaseConfig`` (no normalization validator)
    and a third-party ``StandardASR`` implementation may not inherit
    ``BaseProperties`` at all, so membership tests canonicalize BOTH sides here
    as defense in depth rather than trusting either to be pre-normalized. The
    reserved ``auto`` directive is not a BCP-47 tag, so it is matched verbatim.

    Args:
        tag: A BCP-47 tag or the reserved ``auto`` token.

    Returns:
        The canonical form (``auto`` returned unchanged).

    Raises:
        ValueError: If ``tag`` is empty/whitespace (a malformed declaration).
    """
    return tag if tag == AUTO else normalize_bcp47(tag)


def _selectable_match(tag: str, selectable: AbstractSet[str]) -> str | None:
    """Return the selectable tag matching ``tag`` via RFC 4647 lookup, or ``None``.

    Implements the "Lookup" fallback of RFC 4647 §3.4 (normative for the runtime
    ``language`` axis): ``tag`` matches if its canonical form -- or
    any prefix obtained by progressively dropping trailing subtags -- is in the
    (canonical) selectable set. This lets an engine declare a primary language
    subtag (``en``) and still accept a region/script refinement of it (``en-US``,
    ``zh-Hant``), which the engine reduces internally, without enumerating every
    variant. Genuinely unrelated languages (``fr`` against an ``en`` engine) still
    do not match, and the reserved ``auto`` token has no subtags so it only ever
    matches verbatim.

    Per RFC 4647 §3.4, a single-character (singleton) subtag is removed **together
    with** the subtag that precedes it, so a private-use / extension sequence such
    as ``zh-x-foo`` truncates straight to ``zh`` (never the meaningless ``zh-x``).

    Args:
        tag: The canonical requested tag (or ``auto``).
        selectable: The canonical selectable set.

    Returns:
        The selectable tag that matched (equal to ``tag`` on an exact match, or a
        shorter prefix on a refinement match), or ``None`` if nothing matched.
    """
    parts = tag.split("-")
    i = len(parts)
    while i > 0:
        candidate = "-".join(parts[:i])
        if candidate in selectable:
            return candidate
        i -= 1
        # RFC 4647 §3.4: drop a singleton subtag together with the one before it.
        if i > 0 and len(parts[i - 1]) == 1:
            i -= 1
    return None


def _synthesize_segment_list(
    segments: list[Segment] | None,
) -> tuple[list[Segment] | None, bool]:
    """Fill missing segment speakers from word speakers in one segment list.

    Applies the pinned segment-speaker synthesis rule
    (:func:`~standard_asr.contract.results.synthesize_segment_speaker`) to every segment
    whose ``speaker`` is ``None`` while its ``words`` carry speakers. Segments
    are frozen models, so a changed segment is rebuilt via ``model_copy``
    (which skips validators -- safe, because the synthesized label is one of
    the already-validated ``Word.speaker`` values); unchanged segments are
    reused as-is so an untouched list keeps object identity for its members.

    Args:
        segments: The segment list, or ``None``.

    Returns:
        A ``(segments, changed)`` pair: the original list object when nothing
        changed, otherwise a new list with the synthesized segments swapped in.
    """
    if segments is None:
        return None, False
    changed = False
    out: list[Segment] = []
    for segment in segments:
        if segment.speaker is None and segment.words:
            label = synthesize_segment_speaker(segment.words)
            if label is not None:
                out.append(segment.model_copy(update={"speaker": label}))
                changed = True
                continue
        out.append(segment)
    return (out, True) if changed else (segments, False)


def _synthesize_result_speakers(result: TranscriptionResult) -> TranscriptionResult:
    """Synthesize missing segment speakers across a whole batch result.

    Runs over the top-level ``segments`` AND every ``channels[i].segments``:
    the result contract promises the two views agree, so synthesizing only the
    top level would silently desync them. Runs regardless of whether diarization
    was requested -- an always-on engine's unrequested-but-legal word speakers
    (a named exemption) benefit identically. When nothing changes the
    input is returned unchanged (identity fast path: no churn, and untouched
    results keep object equality for callers).

    Args:
        result: The engine's raw transcription result.

    Returns:
        The result with segment speakers synthesized where derivable, or
        ``result`` itself when no segment needed one.
    """
    segments, segments_changed = _synthesize_segment_list(result.segments)
    channels: list[ChannelResult] | None = result.channels
    channels_changed = False
    if channels is not None:
        rebuilt: list[ChannelResult] = []
        for entry in channels:
            entry_segments, entry_changed = _synthesize_segment_list(entry.segments)
            if entry_changed:
                rebuilt.append(entry.model_copy(update={"segments": entry_segments}))
                channels_changed = True
            else:
                rebuilt.append(entry)
        if channels_changed:
            channels = rebuilt
    if not segments_changed and not channels_changed:
        return result
    update: dict[str, object] = {}
    if segments_changed:
        update["segments"] = segments
    if channels_changed:
        update["channels"] = channels
    return result.model_copy(update=update)


def ensure_wire_format_supported(properties: BaseProperties, audio_format: AudioFormat) -> None:
    """Check the format of incremental audio before opening a session.

    The encoding must be one the engine declares. If ``wire_encodings`` is ``None``, this check
    skips only the encoding. The core still requires mono audio at an accepted rate. A required
    sample rate takes precedence even if the model otherwise accepts any rate.

    This function cannot check the actual bytes or whether the engine supports incremental input.

    Args:
        properties: Input requirements of the preset.
        audio_format: Format the application plans to send throughout the session.

    Raises:
        UnsupportedFeatureError: The encoding, channel count or sample rate fails its check. The
            exception's ``param`` names that field.
    """
    props = properties
    wire = props.wire_encodings
    if wire is not None and audio_format.encoding not in wire:
        raise UnsupportedFeatureError(
            f"Streaming wire encoding {audio_format.encoding!r} is not supported; "
            f"engine {props.engine_id!r} declares wire_encodings={wire}.",
            param="audio_format.encoding",
            mode="streaming",
            hint=f"Open the session with one of the declared wire_encodings={wire}.",
        )

    if audio_format.channels != 1:
        raise UnsupportedFeatureError(
            f"Streaming wire format declares channels={audio_format.channels}; "
            "streaming wire input is mono-only. The standard layer does not process "
            "incremental wire frames, so it cannot downmix multi-channel frames the "
            "way the batch path does. Downmix to mono before feeding.",
            param="audio_format.channels",
            mode="streaming",
            hint="Open the session with AudioFormat(..., channels=1) and downmix client-side.",
        )

    rate = audio_format.sample_rate
    required = props.required_input_sample_rate
    # A hard-required wire rate binds regardless of accepted_sample_rates:
    # "any" + required_input_sample_rate is constructible (the declaration
    # reachability validator only checks concrete lists), and the standard does not
    # resample streaming wire frames, so a differing rate fails closed here.
    if required is not None and rate != required:
        raise UnsupportedFeatureError(
            f"Streaming wire sample_rate {rate} Hz does not match the "
            f"required_input_sample_rate={required} Hz that engine "
            f"{props.engine_id!r} hard-requires. The standard does not resample streaming "
            "wire frames, so the required rate is enforced at session "
            "establishment even when accepted_sample_rates is 'any'.",
            param="audio_format.sample_rate",
            mode="streaming",
            hint=f"Open the session at sample_rate={required}.",
        )
    accepted = props.accepted_sample_rates
    if accepted != "any" and not sample_rate_accepted(accepted, rate):
        raise UnsupportedFeatureError(
            f"Streaming wire sample_rate {rate} Hz is not accepted by engine "
            f"{props.engine_id!r} (accepted_sample_rates={accepted!r}). The standard does "
            "not resample streaming wire frames, so an unreachable rate is "
            "rejected at session establishment rather than silently "
            "mistranscribed. Open the session at an accepted rate.",
            param="audio_format.sample_rate",
            mode="streaming",
            hint=f"Open the session at an accepted_sample_rates value: {accepted!r}.",
        )


def bind_session_capabilities(session: TranscriptionSession, engine: StandardASR) -> None:
    """Tell a session which event types and fields the engine can supply.

    Call this after creating a session and before entering it if the engine implements
    :class:`StandardASR` directly. For :class:`EngineBase` instances this function does nothing
    because the base class binds its own sessions. A directly constructed session has no such
    checks until bound.

    The function reads ``effective_capabilities``, including a value supplied by ``__getattr__``.
    If it is absent or has the wrong type, the function uses ``declared_capabilities``. An
    exception from an existing property propagates. A tree without a streaming section uses the
    defaults in :class:`~standard_asr.contract.capabilities.StreamingCapabilities`.

    The session compares events with the declared support for partials, stable text, replacements,
    audio cursors, word timing and speaker labels. At ``done`` it also checks whether every
    surviving final reached the promised finality. Events suppressed for another reason skip this
    check. The check uses original values even if a later repair changes a field.

    By default, each mismatch produces at most one warning per code for the session. The session
    keeps the event. With ``strict_lifecycle=True`` the first mismatch produces a terminal
    ``engine_error`` instead. See :meth:`TranscriptionSession.diagnostics` for the warnings and
    :func:`~standard_asr.compliance.check_event_sequence` for recorded events.

    Args:
        session: Session returned by the engine.
        engine: Engine that created the session.
    """
    if isinstance(engine, EngineBase):
        return
    # Read the attribute the ordinary way, so an engine that serves it through
    # ``__getattr__`` is covered. An AttributeError then has one of two
    # causes: the engine has no such attribute, or a property that defines it
    # raised. Only the first is a reason to use the declared tree. A static
    # lookup, which runs no code, tells the two apart.
    capabilities: object = None
    try:
        capabilities = cast("object", getattr(engine, "effective_capabilities"))  # noqa: B009
    except AttributeError:
        if inspect.getattr_static(engine, "effective_capabilities", None) is not None:
            raise
    if not isinstance(capabilities, Capabilities):
        capabilities = engine.declared_capabilities
    session._bind_streaming_capabilities(  # pyright: ignore[reportPrivateUsage]
        capabilities.streaming or StreamingCapabilities()
    )


def finalize_result(result: TranscriptionResult) -> TranscriptionResult:
    """Check a batch transcript and fill missing word lists when possible.

    Use this on results from a direct implementation of :class:`StandardASR`.
    :meth:`EngineBase.transcribe`, the CLI and the reference server already apply it to batch
    results. Calling it again on the returned result has no effect.

    For the combined transcript and each channel, the function joins segment texts without
    separators. A mismatch adds a ``text_segments_mismatch`` warning and preserves both texts. No
    segment list means there is nothing to compare.

    If a word list is missing but any segment in that view has a list, even an empty one, the
    function collects the available words in segment order. A channel can receive a list only if
    the combined transcript also has one after this step. A ``flat_words_missing`` warning says
    whether the list was filled. Existing lists remain untouched. This check does not verify that
    the lists correspond, correct their order or infer speakers.

    If you change the text or segments, remove outdated mismatch warnings before calling this
    function. Keep warnings about word lists it already filled. The repaired data alone can no
    longer explain that a list was missing.

    Args:
        result: Batch result to check, including any existing diagnostics.

    Returns:
        The same object if no change is needed. Otherwise, a copy with any filled lists and new
        warnings after the existing diagnostics. Text warnings come before word warnings. Within
        each group the combined transcript comes first, then the channels in list order. An
        existing diagnostic with the same class and field values prevents a duplicate.
    """
    found: list[Diagnostic] = list(text_segments_diagnostics(result))
    update: dict[str, object] = {}
    top_words = result.words
    counts = missing_words_counts(result.words, result.segments)
    if counts is not None and result.segments is not None:
        top_words = [word for segment in result.segments for word in segment.words or []]
        update["words"] = top_words
        found.append(flat_words_missing_diagnostic("TranscriptionResult", *counts, filled=True))
    if result.channels is not None:
        channels: list[ChannelResult] = []
        filled_any = False
        for channel in result.channels:
            counts = missing_words_counts(channel.words, channel.segments)
            if counts is None or channel.segments is None:
                channels.append(channel)
                continue
            owner = f"ChannelResult(channel={channel.channel})"
            if top_words is None:
                # A channel MUST NOT carry words the top level lacks (spec
                # TR.4), so the fill would make a result the validators
                # reject when it is rebuilt. Disclose without filling.
                channels.append(channel)
                found.append(flat_words_missing_diagnostic(owner, *counts, filled=False))
                continue
            words = [word for segment in channel.segments for word in segment.words or []]
            channels.append(channel.model_copy(update={"words": words}))
            filled_any = True
            found.append(flat_words_missing_diagnostic(owner, *counts, filled=True))
        if filled_any:
            update["channels"] = channels
    missing = [d for d in found if d not in result.diagnostics]
    if not update and not missing:
        return result
    update["diagnostics"] = [*result.diagnostics, *missing]
    return result.model_copy(update=update)


def require_engine_protocol(engine: object) -> BaseProperties:
    """Check compatibility before you use an engine you loaded yourself.

    The registry does this when it creates an instance. A host that bypasses the registry must
    check the engine before relying on its declarations or methods. This function checks the
    version, leaving method signatures and behavior to the compliance suite.

    Args:
        engine: Engine class or instance to inspect.

    Returns:
        The engine's :class:`~standard_asr.contract.properties.BaseProperties` after
        :func:`~standard_asr.contract.protocol_version.require_supported_protocol` accepts the
        declared version.

    Raises:
        EngineContractError: The engine lacks ``properties`` or the value has the wrong type.
        ProtocolCompatibilityError: The version is malformed or incompatible.
    """
    properties = getattr(engine, "properties", None)
    if not isinstance(properties, BaseProperties):
        raise EngineContractError(
            "Engine protocol compatibility cannot be established: 'properties' "
            "is missing or is not a BaseProperties instance."
        )
    require_supported_protocol(properties.protocol_version)
    return properties


class _ArtifactProgressObserver:
    """Serialize progress delivery and retain the first observer failure."""

    def __init__(self, callback: ArtifactProgressCallback) -> None:
        self._callback = callback
        self._lock = threading.Lock()
        self.callback_error: BaseException | None = None
        self.contract_error: EngineContractError | None = None

    def __call__(self, event: ArtifactProgress) -> None:
        """Validate and deliver one event without canceling acquisition.

        Args:
            event: Engine-authored progress event.

        Returns:
            None.
        """
        with self._lock:
            if self.callback_error is not None or self.contract_error is not None:
                return
            if type(event) is not ArtifactProgress:
                self.contract_error = EngineContractError(
                    "_acquire_artifacts progress callback received a value that "
                    f"is not ArtifactProgress (got {safe_type_name(event)})."
                )
                return
            try:
                validated = ArtifactProgress.model_validate(event.model_dump(mode="python"))
            except Exception as exc:  # noqa: BLE001 - retained as a contract-error cause
                self.contract_error = EngineContractError(
                    "_acquire_artifacts progress callback received an invalid "
                    "ArtifactProgress value."
                )
                self.contract_error.__cause__ = exc
                return
            try:
                result = self._callback(validated)
                require_sync_result(
                    result,
                    "artifact progress callback",
                    expected_type=type(None),
                )
            except asyncio.CancelledError as exc:
                self.callback_error = exc
            except Exception as exc:  # noqa: BLE001 - reported after acquisition succeeds
                self.callback_error = exc


def _artifact_blocker_reason(
    requirements: tuple[ArtifactRequirement, ...],
) -> Literal["downloads_disabled", "action_required", "unsupported"]:
    """Project blockers onto the portable acquisition-error reason.

    Args:
        requirements: Blocked requirements.

    Returns:
        The portable reason, using the contract precedence. Unknown blocker
        tokens conservatively project to ``"unsupported"``.
    """
    blockers = {requirement.acquisition_blocker for requirement in requirements}
    if ARTIFACT_BLOCKER_ACTION_REQUIRED in blockers:
        return "action_required"
    if ARTIFACT_BLOCKER_DOWNLOADS_DISABLED in blockers:
        return "downloads_disabled"
    return "unsupported"


def _artifact_required_actions(
    requirements: tuple[ArtifactRequirement, ...],
) -> tuple[ArtifactAction, ...]:
    """Flatten actions from requirements while preserving report order.

    Args:
        requirements: Requirements whose actions are collected.

    Returns:
        The ordered action tuple.
    """
    return tuple(action for requirement in requirements for action in requirement.required_actions)


class EngineBase(ABC):
    """Implement a plugin with the core's request and result checks.

    Declare the preset on the class. Set ``self.config`` during construction without reading
    files, contacting a service or initializing a device. Implement :meth:`EngineBase._transcribe`
    for batch requests. For streaming, also implement :meth:`EngineBase._start_transcription`.
    Leave the seven public methods of :class:`StandardASR` in place. The compliance suite rejects
    overrides of those methods.

    Attributes:
        properties: Input and language declarations, model identity and the protocol version the
            plugin implements.
        declared_capabilities: All features the preset can support. See
            :attr:`EngineBase.effective_capabilities` for a configured instance.
        declared_metadata: Provide metadata for this preset, including its artifact declaration.
            The base class placeholder is invalid for an engine.
        provider_params_type: Class accepted in ``RuntimeParams.provider_params``. Leave this
            unset if the engine accepts no provider parameters.
        config_type: Configuration class. Declare it so an application can obtain the schema
            before it has credentials. Omitting it produces a compliance warning.
        config: Validated settings for this instance.
    """

    properties: ClassVar[BaseProperties]
    declared_capabilities: ClassVar[Capabilities]
    #: Fail-loud placeholder, not a usable default. Compliance requires a
    #: plugin-owned :class:`DeclaredEngineMetadata` value; an engine that
    #: inherits this placeholder gets the typed declaration error from the
    #: artifact methods instead of a bare ``AttributeError``.
    declared_metadata: ClassVar[DeclaredEngineMetadata] = cast("DeclaredEngineMetadata", None)
    #: The engine's expected ``provider_params`` type, or ``None``.
    provider_params_type: ClassVar[type[ProviderParams] | None] = None
    #: The engine's init-config model type, or ``None`` when not declared.
    #: Declaring it makes the config JSON Schema (including the secret-field
    #: markers from :func:`~standard_asr.runtime.config.secret_field`) readable
    #: *without instantiation* -- the discovery path for
    #: settings UIs. Without it, an app cannot render a config form for a
    #: credentialed engine, because constructing the engine requires the very
    #: credentials the form is meant to collect. Engines SHOULD declare it;
    #: the compliance suite reports a warning when it is missing.
    config_type: ClassVar[type[BaseConfig[str]] | None] = None

    config: BaseConfig[str]

    #: Per-instance cache for :meth:`_canonical_language_sets` (the declared
    #: sets are class-level and immutable for the instance's lifetime).
    _language_sets_cache: tuple[frozenset[str], frozenset[str]] | None = None

    def _canonical_language_sets(self) -> tuple[frozenset[str], frozenset[str]]:
        """Canonicalize the declared language sets, once per engine instance.

        The single owner of the declared-side canonicalization shared by
        :meth:`_validate_language_config` and :meth:`_resolve_language_axis`:
        ``selectable_languages`` / ``detectable_languages`` may be declared as
        non-canonical class-level defaults (pydantic does not run field
        validators on defaults), and BCP-47 membership is case-insensitive, so
        every membership test must canonicalize both sides through the same
        rule. Centralizing it also gives a malformed declared tag ONE
        contract: the engine-naming :class:`EngineContractError` on every
        path -- previously the detectable set was
        canonicalized per request inside
        :func:`~standard_asr.contract.language.effective_candidate_languages`, where an
        empty class-default tag surfaced as an uncontracted bare
        ``ValueError`` (an opaque HTTP 500) instead. It is a DECLARATION
        defect -- the engine author's spec violation, nothing any caller
        can fix -- so it is typed as an engine fault, not as
        :class:`ConfigError` (whose invalid-configuration meaning maps to
        caller-actionable surfaces such as the CLI's usage exit).

        Returns:
            A ``(selectable, detectable)`` pair of canonical tag sets.

        Raises:
            EngineContractError: If a declared selectable or detectable tag
                is malformed (empty or whitespace-only), naming the engine.
        """
        if self._language_sets_cache is not None:
            return self._language_sets_cache
        try:
            selectable = frozenset(
                _canonical_language(tag) for tag in self.properties.selectable_languages
            )
        except ValueError as exc:
            raise EngineContractError(
                f"selectable_languages {self.properties.selectable_languages!r} declared "
                f"by engine {self.properties.engine_id!r} contains a malformed tag: {exc}"
            ) from exc
        try:
            detectable = frozenset(
                _canonical_language(tag) for tag in self.properties.detectable_languages
            )
        except ValueError as exc:
            raise EngineContractError(
                f"detectable_languages {self.properties.detectable_languages!r} declared "
                f"by engine {self.properties.engine_id!r} contains a malformed tag: {exc}"
            ) from exc
        self._language_sets_cache = (selectable, detectable)
        return self._language_sets_cache

    @property
    def effective_capabilities(self) -> Capabilities:
        """Features available on this instance.

        The default is the class declaration. Override this property if settings or the selected
        backend restrict features. The effective set can narrow the declared set but cannot add
        support or relax a declared limit.
        """
        return self.declared_capabilities

    @final
    def supports(self, dot_path: str) -> bool:
        """Look up an option or capability in :attr:`EngineBase.effective_capabilities`.

        Args:
            dot_path: Path such as ``"streaming.emits_partials"``.

        Returns:
            ``True`` for a supported path. An unknown path gives ``False``.

        Raises:
            EngineContractError: The engine has no valid properties declaration.
            ProtocolCompatibilityError: The declared protocol version is incompatible.
        """
        require_engine_protocol(self)
        return self.effective_capabilities.supports(dot_path)

    def prepare(self) -> None:
        """Warm up this instance before its first request, if necessary.

        The base implementation does nothing. An override can load weights, initialize a device or
        compile a kernel. Keep it synchronous, safe to repeat and callable without arguments.
        Return ``None``. Do not submit a transcription or incur a charge to warm up the model.

        For persistent files use :meth:`EngineBase.acquire_artifacts`. If the native library
        cannot separate acquisition from loading, use the same acquisition path before continuing.
        Only the process doing the warm-up retains the initialized state.

        Raises:
            ArtifactUnavailableError: The model cannot warm up with the available files.
            ArtifactAcquisitionError: An allowed acquisition attempt failed.
        """

    def _artifact_declaration(self) -> ArtifactDeclaration:
        """Return the engine's authored artifact declaration.

        Returns:
            The engine's artifact declaration.

        Raises:
            EngineContractError: If the required metadata is absent or invalid.
        """
        metadata = cast("object", type(self).declared_metadata)
        if not isinstance(metadata, DeclaredEngineMetadata):
            raise EngineContractError(
                "Engine metadata must be a DeclaredEngineMetadata "
                "instance with an authored artifacts section."
            )
        # The outer isinstance proves the CLASS, not the section's type. The
        # section can still hold a raw mapping -- ``model_copy(update=...)``
        # stores whatever it is given -- and every caller below reads
        # ``.applicable`` off the result. Without this check that is
        # a bare AttributeError escaping a public lifecycle method, where this
        # method's own contract (and AR.2) says an invalid declaration is an
        # EngineContractError.
        declaration = cast("object", metadata.artifacts)
        if not isinstance(declaration, ArtifactDeclaration):
            raise EngineContractError(
                "declared_metadata.artifacts must be an "
                f"ArtifactDeclaration (got {safe_type_name(declaration)})."
            )
        # The isinstance proves the section's class, not its values: a
        # ``model_copy(update=...)`` declaration stores whatever it was given,
        # and every consumer of the result gates on plain truthiness -- a
        # truthy non-bool such as the string "false" would enable an
        # acquisition path here while ``to_protocol_dict()`` publishes ``false``
        # for the same metadata (two verdicts for one declaration).
        # Re-validation applies the model's own construction semantics
        # (``revalidate_instances``): a value the constructor would coerce
        # behaves exactly as if it had been authored there, and a value it
        # would reject becomes the EngineContractError this method promises.
        try:
            return ArtifactDeclaration.model_validate(declaration)
        except ValidationError as exc:
            raise EngineContractError("declared_metadata.artifacts fails re-validation.") from exc

    def _resolve_artifact_mode(self, requested: Mode | None, *, applicable: bool) -> Mode:
        """Resolve an omitted artifact mode without inventing engine support.

        Args:
            requested: Caller-selected mode, or ``None``.
            applicable: Whether artifact acquisition can apply to this model.

        Returns:
            A concrete mode for gating and the report.

        Raises:
            ConfigError: If several non-batch modes would make an omitted mode
                ambiguous.
            ValueError: If an explicit mode has no inference domain on the
                engine.
        """
        capabilities = self.effective_capabilities
        if requested is not None:
            if getattr(capabilities, requested) is None:
                raise ValueError(
                    f"ArtifactContext.mode {requested!r} is not supported by this engine."
                )
            return requested
        if capabilities.batch is not None:
            return "batch"
        available: list[Mode] = []
        if capabilities.streaming is not None:
            available.append("streaming")
        if len(available) == 1:
            return available[0]
        if not available and not applicable:
            return "batch"
        raise ConfigError(
            "ArtifactContext.mode is required because this engine has no "
            "unambiguous default inference mode."
        )

    def _resolve_artifact_context(
        self,
        context: ArtifactContext | None,
        *,
        applicable: bool,
    ) -> tuple[ArtifactContext, list[Diagnostic]]:
        """Resolve mode, gate params, and resolve language for introspection.

        Args:
            context: Caller context, or ``None`` for defaults.
            applicable: Whether artifact acquisition can apply to this model.

        Returns:
            The resolved context and ordered standard-layer diagnostics.

        Raises:
            ConfigError: On invalid engine configuration or ambiguous mode.
            EngineContractError: On malformed declarations.
            InvalidProviderParamError: On wrong-engine provider params.
            ValueError: On malformed request language data or an explicit mode
                the engine does not support.
        """
        requested_context = context or ArtifactContext()
        mode = self._resolve_artifact_mode(requested_context.mode, applicable=applicable)
        request = requested_context.params
        self._validate_language_config()
        gated, gate_diagnostics = gate_params(
            request,
            self.effective_capabilities,
            mode,
            strict=False,
            expected_provider_type=self.provider_params_type,
        )
        gated, language_diagnostics = self._resolve_language_axis(
            gated,
            mode,
            requested_language=request.language,
            strict=False,
        )
        return (
            ArtifactContext(mode=mode, params=gated),
            [*gate_diagnostics, *language_diagnostics],
        )

    @staticmethod
    def _artifact_hook_output(
        value: object,
    ) -> tuple[bool, tuple[ArtifactRequirement, ...], tuple[Diagnostic, ...]]:
        """Validate the protected status hook's exact return shape.

        Args:
            value: Hook return value.

        Returns:
            The typed applicability, requirements, and diagnostics tuple, with
            the diagnostics re-validated.

        Raises:
            EngineContractError: If any part has the wrong type or a
                diagnostic fails re-validation.
        """
        require_sync_result(value, "_artifact_requirements()", expected_type=tuple)
        if type(value) is not tuple:
            raise EngineContractError(
                "_artifact_requirements() must return a three-item tuple: "
                "(applicable, requirements, diagnostics)."
            )
        items = cast("tuple[object, ...]", value)
        if len(items) != 3:
            raise EngineContractError(
                "_artifact_requirements() must return a three-item tuple: "
                "(applicable, requirements, diagnostics)."
            )
        applicable, requirements, diagnostics = items
        if type(applicable) is not bool:
            raise EngineContractError("_artifact_requirements() applicable must be an exact bool.")
        if type(requirements) is not tuple:
            raise EngineContractError(
                "_artifact_requirements() requirements must be a tuple of "
                "ArtifactRequirement values."
            )
        requirement_items = cast("tuple[object, ...]", requirements)
        if any(type(requirement) is not ArtifactRequirement for requirement in requirement_items):
            raise EngineContractError(
                "_artifact_requirements() requirements must be a tuple of "
                "ArtifactRequirement values."
            )
        if type(diagnostics) is not tuple:
            raise EngineContractError(
                "_artifact_requirements() diagnostics must be a tuple of Diagnostic values."
            )
        diagnostic_items = cast("tuple[object, ...]", diagnostics)
        if any(type(diagnostic) is not Diagnostic for diagnostic in diagnostic_items):
            raise EngineContractError(
                "_artifact_requirements() diagnostics must be a tuple of Diagnostic values."
            )
        # The exact-class checks above prove the SHAPE, not the values. The
        # requirements need no more: they re-validate when the report nests
        # them (``revalidate_instances``). Plain ``Diagnostic`` deliberately
        # keeps the framework-wide 1.0 config, so a ``model_copy(update=...)``
        # diagnostic would cross the report boundary verbatim: an invalid
        # level token would publish through every projection, a NaN
        # ``provided`` would silently become JSON ``null``, and a value with
        # no JSON form would crash the wire projection long after this seam --
        # where AR.2 makes invalid hook output an EngineContractError.
        # Same dump/validate round-trip as the progress observer;
        # ``warnings=False`` because the python-mode dump of a smuggled
        # non-JSON value warns before re-validation rejects it.
        validated_diagnostics: list[Diagnostic] = []
        for diagnostic in cast("tuple[Diagnostic, ...]", diagnostics):
            try:
                validated_diagnostics.append(
                    Diagnostic.model_validate(diagnostic.model_dump(mode="python", warnings=False))
                )
            except ValidationError as exc:
                raise EngineContractError(
                    "_artifact_requirements() produced an invalid Diagnostic."
                ) from exc
        return (
            applicable,
            cast("tuple[ArtifactRequirement, ...]", requirements),
            tuple(validated_diagnostics),
        )

    @staticmethod
    def _artifact_report_matches_declaration(
        report: ArtifactReport,
        declaration: ArtifactDeclaration,
    ) -> None:
        """Enforce that dynamic status only narrows static artifact metadata.

        Args:
            report: Validated dynamic report.
            declaration: Static artifact declaration.

        Returns:
            None.

        Raises:
            EngineContractError: If the report widens a static fact.
        """
        if report.applicable and not declaration.applicable:
            raise EngineContractError(
                "Artifact status reports applicability that declared metadata does not allow."
            )
        if any(requirement.can_acquire_now for requirement in report.requirements) and not (
            declaration.supports_explicit_acquisition
        ):
            raise EngineContractError(
                "Artifact status reports explicit acquisition that declared metadata "
                "does not allow."
            )
        if (
            any(requirement.may_acquire_during_inference for requirement in report.requirements)
            and not declaration.may_acquire_during_inference
        ):
            raise EngineContractError(
                "Artifact status reports inference acquisition that declared metadata "
                "does not allow."
            )

    @final
    def artifact_status(
        self,
        context: ArtifactContext | None = None,
    ) -> ArtifactReport:
        """Resolve the request, check the local files and compute readiness.

        The core checks the protocol version and static declaration first. It resolves standard
        options and language under best effort regardless of ``config.strict``. The result
        includes those diagnostics before any from :meth:`EngineBase._artifact_requirements`. When
        the preset manages no files the core skips that hook.

        Args:
            context: Mode and options as in :meth:`StandardASR.artifact_status`. If neither mode
                is declared and artifacts do not apply, an omitted mode gives a report labeled
                ``"batch"``.

        Returns:
            A report for this request. The core computes readiness from the requirements and
            checks that the report stays within the declaration for this preset.

        Raises:
            EngineContractError: The engine lacks a required declaration or hook, or the hook
                returned invalid data.
            ArtifactStatusError: Native inspection failed. Request and version errors are the same
                as for :meth:`StandardASR.artifact_status`.
        """
        require_engine_protocol(self)
        declaration = self._artifact_declaration()
        resolved_context, standard_diagnostics = self._resolve_artifact_context(
            context,
            applicable=declaration.applicable,
        )
        mode = cast("Mode", resolved_context.mode)
        if not declaration.applicable:
            return ArtifactReport.from_requirements(
                mode=mode,
                applicable=False,
                diagnostics=standard_diagnostics,
            )
        if type(self)._artifact_requirements is EngineBase._artifact_requirements:
            raise EngineContractError(
                "An engine declaring an applicable artifact lifecycle must "
                "override _artifact_requirements()."
            )
        try:
            raw = self._artifact_requirements(resolved_context)
        except (ArtifactStatusError, ConfigError, EngineContractError, InvalidProviderParamError):
            raise
        except Exception as exc:
            raise ArtifactStatusError(
                f"Artifact status inspection failed inside the engine hook ({safe_type_name(exc)})."
            ) from exc
        applicable, requirements, engine_diagnostics = self._artifact_hook_output(raw)
        try:
            report = ArtifactReport.from_requirements(
                mode=mode,
                applicable=applicable,
                requirements=requirements,
                diagnostics=[*standard_diagnostics, *engine_diagnostics],
            )
        except ValidationError as exc:
            raise EngineContractError(
                "_artifact_requirements() produced an invalid artifact report."
            ) from exc
        self._artifact_report_matches_declaration(report, declaration)
        return report

    def _artifact_requirements(
        self,
        context: ArtifactContext,
    ) -> tuple[bool, tuple[ArtifactRequirement, ...], tuple[Diagnostic, ...]]:
        """List the files this request needs without changing the cache.

        Override this method whenever the preset declares that artifacts apply. Inspect local
        state only. Do not load weights, initialize an accelerator, perform inference, contact a
        service or create, repair or remove files. Report an unknown state when the cache cannot
        be inspected reliably.

        Args:
            context: Resolved mode and adjusted parameters for this inspection.

        Returns:
            A tuple of three items. Supply a Boolean for applicability, a tuple of
            :class:`~standard_asr.contract.artifacts.ArtifactRequirement` objects and a tuple of
            :class:`~standard_asr.contract.results.Diagnostic` objects. Use those exact types.
            Give each logical item a unique ID. Use an empty requirement tuple if artifacts do not
            apply. The default is ``(False, (), ())``.

        Raises:
            ArtifactStatusError: An unexpected error prevented inspection.
        """
        return False, (), ()

    @staticmethod
    def _raise_artifact_blockers(
        requirements: tuple[ArtifactRequirement, ...],
        report: ArtifactReport,
    ) -> None:
        """Raise the portable error for blocked required requirements.

        Args:
            requirements: Blocked required requirements.
            report: Latest report retained on the error.

        Raises:
            ArtifactAcquisitionError: Always when ``requirements`` is nonempty.
        """
        if not requirements:
            return
        reason = _artifact_blocker_reason(requirements)
        raise ArtifactAcquisitionError(
            "Required inference artifacts cannot be acquired under the current policy.",
            reason=reason,
            report=report,
            required_actions=_artifact_required_actions(requirements),
        )

    @final
    def acquire_artifacts(
        self,
        context: ArtifactContext | None = None,
        *,
        refresh: bool = False,
        progress: ArtifactProgressCallback | None = None,
    ) -> ArtifactReport:
        """Inspect the model, acquire eligible items, then check the files again.

        The core selects items that are not ready and can be acquired now, including optional
        items. It also selects unblocked mutable items for a refresh. Each ID appears once. If
        other required items are blocked the hook can still run for these targets. Files can
        remain on disk after a failure.

        With targets to acquire, the core calls :meth:`EngineBase._acquire_artifacts`. After that
        method returns, every attempted ID must appear as ready, including optional targets. Every
        required item must also be ready.

        Args:
            context: Request to inspect, resolved as in :meth:`EngineBase.artifact_status`.
            refresh: Recheck mutable sources. When downloads are disabled, a refresh with any
                mutable source fails before calling the hook.
            progress: Synchronous observer. If supplied, it receives resolving and finalizing
                updates around a successful hook call and any updates from the engine. The first
                callback failure stops further delivery.

        Returns:
            The final report, or the initial report if no work was necessary.

        Raises:
            ArtifactAcquisitionError: Acquisition is blocked or failed, or the final report still
                has unmet requirements.
            ArtifactProgressCallbackError: The observer failed but acquisition and final
                inspection succeeded.
            ArtifactStatusError: A status check failed.
            EngineContractError: The engine broke the contract, for example by omitting a target
                from its final report. Request and version errors are as for
                :meth:`StandardASR.acquire_artifacts`.
        """
        # Independent line gate: the preflight below dispatches through the
        # virtual `self.artifact_status`, so an override of that PUBLIC
        # member would otherwise leave this entry without the gate.
        require_engine_protocol(self)
        preflight = self.artifact_status(context)
        declaration = self._artifact_declaration()
        if (
            declaration.supports_explicit_acquisition
            and type(self)._acquire_artifacts is EngineBase._acquire_artifacts
        ):
            raise EngineContractError(
                "An engine declaring explicit artifact acquisition must override "
                "_acquire_artifacts()."
            )
        if not preflight.applicable:
            return preflight
        resolved_context, _ = self._resolve_artifact_context(
            context,
            applicable=declaration.applicable,
        )
        mutable = tuple(
            requirement for requirement in preflight.requirements if requirement.source_is_mutable
        )
        if refresh and mutable and not allow_downloads():
            raise ArtifactAcquisitionError(
                "Mutable artifact sources cannot be refreshed while downloads are disabled.",
                reason="downloads_disabled",
                report=preflight,
                required_actions=_artifact_required_actions(mutable),
            )

        runnable = tuple(
            requirement
            for requirement in preflight.requirements
            if requirement.state != ARTIFACT_READY and requirement.can_acquire_now
        )
        refresh_targets = (
            tuple(requirement for requirement in mutable if requirement.acquisition_blocker is None)
            if refresh
            else ()
        )
        targets_by_id = {requirement.artifact_id: requirement for requirement in runnable}
        for requirement in refresh_targets:
            targets_by_id.setdefault(requirement.artifact_id, requirement)
        targets = tuple(targets_by_id.values())

        blocked_required = tuple(
            requirement
            for requirement in preflight.requirements
            if requirement.required_for_inference
            and requirement.state != ARTIFACT_READY
            and not requirement.can_acquire_now
        )
        if not targets:
            self._raise_artifact_blockers(blocked_required, preflight)
            return preflight
        if not declaration.supports_explicit_acquisition:
            raise ArtifactAcquisitionError(
                "This configured engine cannot explicitly acquire or refresh artifacts.",
                reason="unsupported",
                report=preflight,
            )
        observer = _ArtifactProgressObserver(progress) if progress is not None else None
        hook_progress: ArtifactProgressCallback | None = observer
        if observer is not None:
            observer(ArtifactProgress(phase=ARTIFACT_PROGRESS_RESOLVING))
        try:
            result = self._acquire_artifacts(
                resolved_context,
                targets,
                refresh,
                hook_progress,
            )
            require_sync_result(result, "_acquire_artifacts()", expected_type=type(None))
        except ArtifactAcquisitionError as exc:
            if exc.report is None:
                # AR.5: the error preserves the full report. A hook-level
                # helper may raise without one (no preflight in its scope);
                # the template has it, so backfill rather than surface a
                # structured error stripped of its status context
                # (round-16 review).
                exc.report = preflight
            raise
        except EngineContractError:
            raise
        except Exception as exc:
            raise ArtifactAcquisitionError(
                f"Artifact acquisition failed inside the engine hook ({safe_type_name(exc)}).",
                reason="failed",
                report=preflight,
            ) from exc
        if observer is not None:
            observer(ArtifactProgress(phase=ARTIFACT_PROGRESS_FINALIZING))
        try:
            final_report = self.artifact_status(context)
        except ArtifactStatusError as exc:
            raise ArtifactStatusError(
                "Artifact acquisition completed, but final status inspection failed."
            ) from exc

        final_by_id = {
            requirement.artifact_id: requirement for requirement in final_report.requirements
        }
        attempted_target_ids = {requirement.artifact_id for requirement in targets}
        missing_target_ids = tuple(
            artifact_id for artifact_id in attempted_target_ids if artifact_id not in final_by_id
        )
        if missing_target_ids:
            raise EngineContractError(
                "Final artifact status omitted a target from the configured artifact lifecycle."
            )
        attempted_failures = tuple(
            artifact_id
            for artifact_id in attempted_target_ids
            if final_by_id[artifact_id].state != ARTIFACT_READY
        )
        if attempted_failures:
            raise ArtifactAcquisitionError(
                "Artifact acquisition returned without making an attempted requirement ready.",
                reason="failed",
                report=final_report,
            )
        final_blocked_required = tuple(
            requirement
            for requirement in final_report.requirements
            if requirement.required_for_inference
            and requirement.state != ARTIFACT_READY
            and not requirement.can_acquire_now
        )
        self._raise_artifact_blockers(final_blocked_required, final_report)
        if any(
            requirement.required_for_inference and requirement.state != ARTIFACT_READY
            for requirement in final_report.requirements
        ):
            raise ArtifactAcquisitionError(
                "Required inference artifacts remain unavailable after acquisition.",
                reason="failed",
                report=final_report,
            )
        if observer is not None and observer.contract_error is not None:
            raise observer.contract_error
        if observer is not None and observer.callback_error is not None:
            raise ArtifactProgressCallbackError(
                "Artifact acquisition succeeded, but its progress callback failed.",
                report=final_report,
            ) from observer.callback_error
        return final_report

    def _acquire_artifacts(
        self,
        context: ArtifactContext,
        requirements: tuple[ArtifactRequirement, ...],
        refresh: bool,
        progress: ArtifactProgressCallback | None,
    ) -> None:
        """Acquire the targets selected by :meth:`EngineBase.acquire_artifacts`.

        Override this synchronous method whenever the preset declares explicit acquisition. Follow
        the download policy and leave the updated state available to the next inspection. Return
        ``None``. The core performs the final check.

        Args:
            context: Resolved mode and parameters for the request.
            requirements: Eligible acquisition and refresh targets, one per ID.
            refresh: Whether to resolve mutable sources again.
            progress: Callback for validated progress events, if requested. Call it synchronously
                with one :class:`~standard_asr.contract.artifacts.ArtifactProgress` at a time.

        Raises:
            ArtifactAcquisitionError: Acquisition failed. Preserve any native exception with
                ``raise ... from exc``.
        """

    @property
    def _strict(self) -> bool:
        """Whether the unsupported-parameter policy is strict.

        Returns:
            ``True`` for strict, ``False`` for best_effort.
        """
        return bool(getattr(self.config, "strict", True))

    @property
    def _allow_private_urls(self) -> bool:
        """Whether the SSRF policy is relaxed for private-address ``AudioUrl``.

        Sourced from the engine's init config (``BaseConfig.allow_private_urls``).
        It is an init-level deployment switch -- a trust decision about
        the deployment's network, not a per-request parameter -- so it lives on
        the config, never on ``RuntimeParams``, and (like ``strict``) is excluded
        from environment fallback so the environment cannot silently relax the
        SSRF guard. Read defensively (mirroring :attr:`_strict`) so a structural
        engine whose config omits the field stays fail-closed (default ``False``).

        Returns:
            ``True`` to allow private/loopback/link-local URL targets (HTTPS is
            still required), ``False`` to keep the default SSRF rejection.
        """
        return bool(getattr(self.config, "allow_private_urls", False))

    @final
    def transcribe(
        self, audio: AudioInputLike, params: RuntimeParams | None = None
    ) -> TranscriptionResult:
        """Check the request, prepare a recording and deliver the engine's result.

        The core checks the protocol version, language settings and request options before
        preparing the audio. It calls :meth:`EngineBase._transcribe` with the adjusted options.
        Override that hook to run inference.

        For a segment without a speaker, the core tries to infer one from its words in both the
        combined and channel results. It puts option, language and audio diagnostics before the
        engine's own diagnostics, then calls :func:`finalize_result`. The core does not
        automatically check artifact status before every request.

        Args:
            audio: Recording in any supported input form. A string denotes a path. Wrap a remote
                URL explicitly as :class:`~standard_asr.audio.input.AudioUrl`.
            params: Options for this request. The engine configuration determines whether
                unsupported options are rejected or adjusted.

        Returns:
            The completed result as described by :meth:`StandardASR.transcribe`.

        Raises:
            EngineContractError: The hook returned an awaitable or a value of the wrong type, or
                the engine declaration is invalid.
            TranscriptionError: Inference failed or a Pydantic validation error escaped the hook.
                The other errors listed under :meth:`StandardASR.transcribe` also apply.
        """
        # The full engine gate runs before any work: AR.1 makes each 0.MINOR
        # generation potentially contract-breaking, so running a
        # mismatched-line engine could return a structurally valid but
        # semantically drifted transcript -- a silent wrong result -- and an
        # engine whose properties cannot even be typed is less knowable
        # still. A parse and tuple comparison is negligible next to
        # inference.
        require_engine_protocol(self)
        request = params or RuntimeParams()
        # Fail fast: validate config + params (no audio needed) before decode.
        self._validate_language_config()
        gated, gate_diags = gate_params(
            request,
            self.effective_capabilities,
            "batch",
            strict=self._strict,
            expected_provider_type=self.provider_params_type,
        )
        gated, lang_diags = self._resolve_language_axis(
            gated, "batch", requested_language=request.language
        )
        # Audio decode/resample only after parameters are known-good.
        prepared = self._prepare_audio(audio)
        try:
            result = self._transcribe(prepared, gated)
            # The boundary belongs HERE, at the author hook, not only on the
            # public method a consumer sees: the template consumes this value
            # immediately (speaker synthesis, then .diagnostics), so an
            # `async def` _transcribe surfaced as a secondary AttributeError
            # on a coroutine -- plus a never-awaited warning -- long before
            # any consumer's own check could classify it. A public
            # `transcribe()` being synchronous says nothing about the hook it
            # delegates to, so no surface-level modality check can see this.
            require_sync_result(result, "_transcribe()", expected_type=TranscriptionResult)
        except ValidationError as exc:
            # A pydantic ValidationError escaping _transcribe is an ENGINE
            # fault (params were validated before this point; the usual cause
            # is the engine constructing a TranscriptionResult/Segment the
            # model rejects -- for example, a field removed from the contract, or an
            # invalid timestamp). Without this wrap it masquerades as a
            # client-input validation error: the server's ValidationError
            # clause turned it into a 422 blaming the request's options.
            # Wrapping enforces the spec's portable batch error contract
            # (engine-execution failure -> TranscriptionError, original
            # exception preserved as __cause__) at the one template seam that
            # can see it.
            raise TranscriptionError(
                "Engine produced an invalid result (or raised an unwrapped "
                "validation error) inside _transcribe -- an engine/plugin "
                "fault, not a request error. See the chained ValidationError "
                "for the offending fields (for example, a field the result model no "
                "longer accepts).",
                hint=(
                    "Report this to the engine plugin's author; a core/plugin "
                    "version mismatch (the plugin building a result with "
                    "removed or invalid fields) is the usual cause."
                ),
            ) from exc
        # Standard-layer diarization synthesis: the streaming
        # reducer applies the same shared rule, so batch and streaming yield
        # the same Segment.speaker for the same engine output.
        result = _synthesize_result_speakers(result)
        # finalize_result() applies two rules before delivery. When a view's
        # text differs from its segment texts, the standard layer cannot tell
        # which is right (spec TR.1). It delivers both as the engine returned
        # them and discloses the mismatch. When a view's words is None while
        # a segment carries a words list, it fills words from the segments
        # where it can and discloses that (spec TR.4). The reference server
        # and the CLI call finalize_result() too, so the rules live in one
        # place. The call appends each missing diagnostic after the merged
        # ones. A diagnostic the result already carries, as when _transcribe
        # returned another engine's transcribe() result, keeps its place and
        # gets no second copy.
        merged = [*gate_diags, *lang_diags, *prepared.diagnostics, *result.diagnostics]
        return finalize_result(result.model_copy(update={"diagnostics": merged}))

    def _prepare_audio(self, audio: AudioInputLike) -> PreparedAudio:
        """Decode, negotiate, and resample an audio input (shared pipeline).

        The single owner of the audio-conversion arguments threaded into
        :func:`~standard_asr.audio.conversion.execute_plan`, shared by
        :meth:`transcribe` and the whole-input :meth:`start_transcription` path so
        both honor identical negotiation against the engine's declared audio
        properties. A new conversion parameter is then wired in exactly one place
        and can never silently diverge between the batch and streaming paths.

        Args:
            audio: The caller's audio input (path, bytes, URL, array, and so on).

        Returns:
            The prepared audio (decoded / resampled per the engine's properties),
            carrying any conversion diagnostics.

        Raises:
            IncompatibleAudioInputError: If no conversion path exists.
        """
        provided: AudioInput = coerce_audio_input(audio)
        plan = negotiate_or_raise(provided, set(self.properties.accepted_input))
        return execute_plan(
            provided,
            plan,
            accepted_sample_rates=self.properties.accepted_sample_rates,
            native_sample_rate=self.properties.native_sample_rate,
            required_input_sample_rate=self.properties.required_input_sample_rate,
            max_file_size=self.properties.max_file_size,
            max_audio_duration=self.properties.max_audio_duration,
            strict=self._strict,
            allow_private_addresses=self._allow_private_urls,
        )

    def _validate_language_config(self) -> None:
        """Enforce the ``default_language`` totality invariant.

        When the engine exposes a language axis, ``default_language`` MUST be set
        and MUST be a member of ``selectable_languages``; otherwise the
        fall-back-to-``default_language`` resolution step would yield an
        undefined result. This
        runs in the standard layer so a forgetful engine fails loudly instead of
        silently transcribing in the wrong language.

        Raises:
            ConfigError: If ``default_language`` carries an invalid VALUE --
                malformed (empty/whitespace) or not in
                ``selectable_languages``. The value came from the
                configuration, so whoever supplies the config can fix it
                (the CLI's usage exit; the reference server's clients
                cannot supply config, so it scrubs to 500 there).
            EngineContractError: If the language axis is exposed but
                ``default_language`` is unset -- IC.6 obliges the ENGINE to
                make it required or defaulted when it declares the axis, so
                a ``None`` here is the engine's declaration inconsistency,
                not a fixable configuration value -- or if a declared
                selectable/detectable tag is itself malformed.
        """
        if not self.properties.has_language_axis:
            return
        default = getattr(self.config, "default_language", None)
        if default is None:
            raise EngineContractError(
                f"Engine {self.properties.engine_id!r} exposes a language axis "
                "(selectable_languages is non-empty) so its config MUST set "
                "default_language (IC.6: required or defaulted when the axis "
                "is declared -- an engine-declaration defect, not a value the "
                "caller can supply)."
            )
        # Canonicalize BOTH sides: BCP-47 membership is case-insensitive, and
        # either default_language or the declared sets may be a non-canonical
        # class-level default, so a raw ``en-us`` must still match a canonical
        # ``en-US`` instead of spuriously failing the totality check and blocking
        # the engine.
        # Canonicalization raises ValueError on an empty/whitespace tag; this
        # method promises ConfigError, so wrap it naming the malformed value (a
        # language tag is not a secret -- echoing it is safe and actionable).
        try:
            canonical_default = _canonical_language(default)
        except ValueError as exc:
            raise ConfigError(
                f"default_language {default!r} is malformed for engine "
                f"{self.properties.engine_id!r}: {exc}."
            ) from exc
        selectable, _ = self._canonical_language_sets()
        if canonical_default not in selectable:
            raise ConfigError(
                f"default_language {default!r} is not in selectable_languages "
                f"{self.properties.selectable_languages!r} "
                f"(engine {self.properties.engine_id!r})."
            )

    def _resolve_language_axis(
        self,
        params: RuntimeParams,
        mode: Mode,
        *,
        requested_language: str | None = None,
        strict: bool | None = None,
    ) -> tuple[RuntimeParams, list[Diagnostic]]:
        """Resolve and validate the effective language axis.

        Runs standard resolution so the engine receives the same effective
        ``language`` and ``candidate_languages`` values that the standard layer
        validated and diagnosed.

        Args:
            params: The gated runtime parameters (``params.language`` is already
                ``None`` if the gate dropped an unsupported override).
            mode: ``"batch"`` or ``"streaming"``.
            requested_language: The language the caller *originally* requested,
                before gating. Used only to report the true effective value when
                the gate dropped a per-request language because the engine does
                not support ``language.runtime_override``: the gate's
                ``unsupported_parameter_ignored`` diagnostic records
                ``effective=None``, but the engine actually transcribes with its
                ``default_language``. Pass the un-gated ``RuntimeParams.language``;
                defaults to ``None`` for direct callers that never gated.
            strict: Unsupported-language policy override. ``None`` uses the
                engine config. Artifact introspection passes ``False`` so the
                entire read-only path converges through diagnostics.

        Returns:
            A ``(params, diagnostics)`` pair containing the effective runtime
            parameters plus diagnostics produced during language resolution.

        Raises:
            UnsupportedFeatureError: In strict mode, if the resolved language is
                not selectable by this engine, or on a valid-but-unreachable
                candidate list (non-detectable / over-``max``).
            ValueError: On a malformed or ``"auto"`` candidate entry (always,
                independent of strict/best_effort).
        """
        if not self.properties.has_language_axis:
            return params, []
        strict_policy = self._strict if strict is None else strict
        caps = self.effective_capabilities
        runtime_override_supported = caps.supports(f"{mode}.language.runtime_override")
        # default_language is non-None here: _validate_language_config (always run
        # before this) enforces it whenever has_language_axis is True. Canonicalize
        # it up front so the best-effort fallback below (and the diagnostic it
        # emits) carry a canonical tag, never a raw class-level default (``en-us``).
        default_language = _canonical_language(
            cast("str", getattr(self.config, "default_language", None))
        )
        default_candidates = cast(
            "list[str] | None", getattr(self.config, "default_candidate_languages", None)
        )
        eff_lang = effective_language(
            params.language,
            default_language,
            has_language_axis=True,
            runtime_override_supported=runtime_override_supported,
        )
        if eff_lang is not None and eff_lang != AUTO:
            eff_lang = normalize_bcp47(eff_lang)

        diagnostics: list[Diagnostic] = []
        # Complete the gate's best_effort story for a dropped per-request language.
        # When the engine lacks ``language.runtime_override`` and the caller DID
        # request a language, the gate dropped it (effective=None in its
        # diagnostic) and ``effective_language`` fell back to default_language
        # here -- so the request is actually transcribed in default_language, a
        # "final value" the caller could not otherwise see (the gate has no access
        # to default_language; the spec requires the best_effort diagnostics to
        # surface the final value). Emit it explicitly. (Strict mode never reaches
        # here for this case: the gate raises on the unsupported language first.)
        if requested_language is not None and not runtime_override_supported:
            diagnostics.append(
                Diagnostic(
                    level="warning",
                    code=DIAG_LANGUAGE_FELL_BACK,
                    message=(
                        f"Per-request language was dropped (engine does not support "
                        f"language.runtime_override in {mode} mode); transcribing with "
                        f"default_language {eff_lang!r}."
                    ),
                    param="language",
                    provided=requested_language,
                    effective=eff_lang,
                )
            )
        # Both declared sets come canonical (and ConfigError-checked) from the
        # shared per-engine canonicalization, so a canonical eff_lang matches
        # case-insensitively. Membership uses RFC 4647 lookup so a
        # region/script refinement of a selectable primary subtag (for example, ``en-US``
        # against ``en``) is accepted and handed to the engine to reduce -- engines
        # need not enumerate variants.
        selectable, detectable = self._canonical_language_sets()
        # eff_lang is non-None here: this method only runs when has_language_axis
        # is True, and effective_language then returns default_language (the
        # totality invariant guarantees it is set, enforced by
        # _validate_language_config above), or
        # the request override -- both non-None. `auto` has no subtags, so
        # _selectable_match treats it as an exact membership test (matched ==
        # "auto" when selectable, else None), preserving the prior
        # auto-selectability behavior; the refinement branch below applies only to
        # real BCP-47 tags.
        assert eff_lang is not None
        matched = _selectable_match(eff_lang, selectable)
        if matched is None:
            if strict_policy:
                raise UnsupportedFeatureError(
                    f"language {eff_lang!r} is not selectable in {mode} mode "
                    f"for engine {self.properties.engine_id!r} "
                    f"(selectable_languages={self.properties.selectable_languages!r}).",
                    param="language",
                    mode=mode,
                    hint=(
                        "Request one of the engine's selectable_languages, or use "
                        "best_effort to fall back to default_language."
                    ),
                )
            diagnostics.append(
                Diagnostic(
                    level="warning",
                    code=DIAG_LANGUAGE_NOT_SELECTABLE,
                    message=(
                        f"Fell back from non-selectable language {eff_lang!r} to "
                        f"default_language {default_language!r} in {mode} mode."
                    ),
                    param="language",
                    provided=eff_lang,
                    effective=default_language,
                )
            )
            eff_lang = default_language
        elif matched != eff_lang:
            # Accepted as an RFC 4647 refinement of a selectable primary subtag:
            # the engine receives the full requested tag and
            # reduces it internally. Surface an informational diagnostic so the
            # caller can see the tag was matched by reduction rather than exact
            # membership (no value is changed).
            diagnostics.append(
                Diagnostic(
                    level="info",
                    code=DIAG_LANGUAGE_REFINEMENT_ACCEPTED,
                    message=(
                        f"language {eff_lang!r} accepted in {mode} mode as a "
                        f"refinement of selectable {matched!r} (RFC 4647 lookup); "
                        "the engine reduces it internally."
                    ),
                    param="language",
                    provided=eff_lang,
                    effective=eff_lang,
                )
            )

        constraints = self._candidate_max(mode)
        eff_candidates, candidate_diags = effective_candidate_languages(
            eff_lang,
            params.candidate_languages,
            default_candidates,
            candidate_supported=caps.supports(f"{mode}.language.candidate_languages"),
            detectable_languages=detectable,
            max_count=constraints,
            strict=strict_policy,
            mode=mode,
        )
        diagnostics.extend(candidate_diags)
        effective_params = params.model_copy(
            update={"language": eff_lang, "candidate_languages": eff_candidates}
        )
        return effective_params, diagnostics

    def _candidate_max(self, mode: Mode) -> int | None:
        """Return the candidate-languages ``max`` constraint for ``mode``.

        Args:
            mode: ``"batch"`` or ``"streaming"``.

        Returns:
            The declared maximum candidate count, or ``None`` if unconstrained
            or the mode is unsupported.
        """
        domain = getattr(self.effective_capabilities, mode, None)
        if domain is None:
            return None
        cap = domain.language.candidate_languages
        return cap.constraints.max if cap.constraints is not None else None

    @final
    async def transcribe_async(
        self, audio: AudioInputLike, params: RuntimeParams | None = None
    ) -> TranscriptionResult:
        """Run :meth:`EngineBase.transcribe` on a worker thread and await the result.

        The same request checks and exceptions apply. Canceling the wait cannot stop a call
        already running in the worker. Account for that work before reusing the instance or
        retrying a paid request.

        Args:
            audio: Complete recording.
            params: Options for this request.

        Returns:
            The completed batch result.

        Raises:
            EngineContractError: The synchronous call returned an awaitable or a result of the
                wrong type.
        """
        # Same line gate as transcribe(): `self.transcribe` below is virtual
        # dispatch, so a subclass that overrode the PUBLIC method would
        # otherwise carry a mismatched line straight past the template.
        require_engine_protocol(self)
        result = await asyncio.to_thread(self.transcribe, audio, params)
        # This bridge is a real CONSUMER of the synchronous protocol member,
        # exactly like the CLI and the server's REST path: `self.transcribe`
        # is virtual dispatch into subclass code, and the template's own
        # `_transcribe` boundary above says nothing about a subclass that
        # overrode the PUBLIC method (an `async def transcribe` hands
        # to_thread a coroutine it never drives; a wrong-typed override
        # passes straight through). Unchecked, the caller received that
        # coroutine as the "result" -- the wrong type AND a never-awaited
        # leak -- so the one shared boundary runs here too.
        require_sync_result(result, "transcribe()", expected_type=TranscriptionResult)
        return result

    @abstractmethod
    def _transcribe(self, prepared: PreparedAudio, params: RuntimeParams) -> TranscriptionResult:
        """Run inference on a complete recording.

        Every subclass must implement this synchronous method. Use ``prepared.kind`` to select the
        input form. Return a result even for silence. If recognition failed, raise the appropriate
        error instead of returning an empty transcript.

        Args:
            prepared: Audio in a form this engine accepts, with any conversion diagnostics.
            params: Request options after capability checks and language selection.

        Returns:
            A :class:`~standard_asr.contract.results.TranscriptionResult` with the engine's own
            diagnostics. The core adds its diagnostics separately.

        Raises:
            ArtifactUnavailableError: A required file is unavailable.
            ArtifactAcquisitionError: An allowed attempt to acquire files failed.
            TranscriptionError: Model execution, a service call or the underlying SDK failed. Use
                ``raise TranscriptionError(...) from exc`` to preserve the cause. Let the two
                artifact exceptions propagate unchanged.
        """
        raise NotImplementedError  # pragma: no cover

    @staticmethod
    def ensure_stream_inputs_exclusive(
        audio_format: AudioFormat | None, audio: AudioInputLike | None
    ) -> None:
        """Check that a session has at most one source of audio.

        Args:
            audio_format: Format of frames the application plans to send.
            audio: Complete recording to supply up front.

        Raises:
            ValueError: Both arguments have values. Two ``None`` values are valid for an
                incremental session whose engine manages the format.
        """
        if audio_format is not None and audio is not None:
            raise ValueError(
                "start_transcription: 'audio_format' (incremental feeding) and "
                "'audio' (whole-input streaming) are mutually exclusive; pass "
                "exactly one."
            )

    def ensure_stream_format_supported(self, audio_format: AudioFormat) -> None:
        """Check the format of incoming audio frames against the engine's properties.

        The default delegates to :func:`ensure_wire_format_supported`. Use it before accepting
        incremental audio. It does not decode the actual frames.

        Args:
            audio_format: Encoding, sample rate and channel count for this session.

        Raises:
            UnsupportedFeatureError: The encoding is outside the declared list, the channel count
                differs from one, or the rate fails an accepted or required rate check.
        """
        # Delegates to the module-level pure rule so the compliance suite can
        # validate the identical semantics for structural (non-EngineBase)
        # engines without reaching for this method.
        ensure_wire_format_supported(self.properties, audio_format)

    @final
    def recommended_wire_format(self) -> AudioFormat | None:
        """Choose an incremental audio format from the input properties.

        The result is independent of the engine's streaming support. Call
        ``supports("streaming_input")`` before opening a session.

        Returns:
            The mono format described by :meth:`StandardASR.recommended_wire_format`, or ``None``
            if no positive rate is available. A normally validated properties declaration already
            requires a positive native rate.

        Raises:
            EngineContractError: The engine lacks a properties declaration of the required type.
            ProtocolCompatibilityError: The declared protocol version is incompatible.
        """
        props = require_engine_protocol(self)
        # required_input_sample_rate (int | None) wins when set; else the native
        # rate. ``or`` also treats a 0 required-rate as unset. The result is typed
        # ``int``; a non-positive rate (a malformed declaration) yields no
        # recommendation -- no bare-frame session can open without a positive rate.
        sample_rate = props.required_input_sample_rate or props.native_sample_rate
        if sample_rate <= 0:
            return None
        wire = props.wire_encodings
        encoding = wire[0] if wire else CANONICAL_WIRE_ENCODING
        return AudioFormat(encoding=encoding, sample_rate=sample_rate, channels=1)

    def _overrides_streaming(self) -> bool:
        """Return whether this engine implements the streaming hook.

        A streaming engine implements :meth:`_start_transcription`; a batch-only
        engine inherits the base no-op. The base :meth:`start_transcription`
        template uses this to raise the "does not support streaming" error
        *before* any parameter gating runs, so a non-streaming engine never
        surfaces a confusing wire-encoding / parameter error instead of the
        clear unsupported-streaming one.

        Returns:
            ``True`` if the concrete class overrides :meth:`_start_transcription`.
        """
        return type(self)._start_transcription is not EngineBase._start_transcription

    @final
    def start_transcription(
        self,
        *,
        audio_format: AudioFormat | None = None,
        params: RuntimeParams | None = None,
        audio: AudioInputLike | None = None,
        deadlines: StreamDeadlines | None = None,
    ) -> TranscriptionSession:
        """Validate the session request and call :meth:`EngineBase._start_transcription`.

        The core checks the requested input mode, language settings, frame format and options. For
        a whole recording it also prepares the audio before calling the hook. It then attaches
        initial diagnostics, binds the effective streaming capabilities and applies the caller's
        explicit deadline overrides.

        Args:
            audio_format: Format of incremental input. With neither input argument, the engine
                manages the format for incremental input.
            params: Options that apply throughout the session.
            audio: Complete recording for an engine that supports streaming output.
            deadlines: Overrides for selected fields of the engine's session deadlines.

        Returns:
            A session ready to enter. See :meth:`StandardASR.start_transcription` for the calling
            sequence and request errors.

        Raises:
            UnsupportedFeatureError: The engine lacks the requested mode, rejects the declared
                format or does not implement the session hook.
            EngineContractError: The hook returned an awaitable or a value of the wrong type.
            TypeError: The session subclass replaced a reserved attribute during construction.
            TranscriptionError: A Pydantic validation error escaped the hook.
        """
        # Same full engine gate as transcribe(), for the same reason: a
        # mismatched-line engine's streaming semantics are unknowable.
        require_engine_protocol(self)
        self.ensure_stream_inputs_exclusive(audio_format, audio)
        if audio_format is not None and not self.effective_capabilities.supports("streaming_input"):
            raise UnsupportedFeatureError(
                "start_transcription(audio_format=...) uses incremental PCM frame "
                "streaming mode and requires the streaming-input capability "
                "('streaming_input'); this engine does not declare streaming-input "
                "support.",
                param="audio_format",
                mode="streaming",
                hint=(
                    "Use an engine that declares 'streaming_input', or use "
                    "audio=... with an engine that declares 'streaming_output'."
                ),
            )
        if audio is not None and not self.effective_capabilities.supports("streaming_output"):
            raise UnsupportedFeatureError(
                "start_transcription(audio=...) uses whole-input streaming mode "
                "and requires the streaming-output capability ('streaming_output'); "
                "this engine does not declare streaming-output support.",
                param="audio",
                mode="streaming",
                hint=(
                    "Use an engine that declares 'streaming_output', or open an "
                    "audio_format=... session with an engine that declares "
                    "'streaming_input'."
                ),
            )
        if not self._overrides_streaming():
            raise UnsupportedFeatureError(
                f"Engine {self.properties.engine_id!r} does not support streaming.",
                mode="streaming",
                hint="Use an engine that declares 'streaming_input' or 'streaming_output'.",
            )
        # A bare call (neither audio_format nor audio) opens an INCREMENTAL session
        # for an engine that self-manages its wire format, which is
        # the streaming-input axis. Gate it on the same 'streaming_input' capability
        # as the audio_format path; otherwise a streaming_output-only engine that
        # implements the hook would hand back an incremental session it cannot feed
        # (audio_format=None, prepared_audio=None) -- undefined behavior instead of
        # the fail-closed UnsupportedFeatureError. Placed AFTER the hook-override
        # defense so a batch-only engine still reports the clearer "does not support
        # streaming" rather than this capability-specific message.
        if (
            audio_format is None
            and audio is None
            and not self.effective_capabilities.supports("streaming_input")
        ):
            raise UnsupportedFeatureError(
                "start_transcription() with no audio_format/audio opens an "
                "incremental (self-managed wire format) session, which requires "
                "the streaming-input capability ('streaming_input'); this engine "
                "does not declare streaming-input support.",
                param="audio_format",
                mode="streaming",
                hint=(
                    "Use an engine that declares 'streaming_input', or pass "
                    "audio=... with an engine that declares 'streaming_output'."
                ),
            )
        request = params or RuntimeParams()
        self._validate_language_config()
        if audio_format is not None:
            self.ensure_stream_format_supported(audio_format)
        gated, gate_diags = gate_params(
            request,
            self.effective_capabilities,
            "streaming",
            strict=self._strict,
            expected_provider_type=self.provider_params_type,
        )
        gated, lang_diags = self._resolve_language_axis(
            gated, "streaming", requested_language=request.language
        )
        prepared: PreparedAudio | None = None
        if audio is not None:
            prepared = self._prepare_audio(audio)
        try:
            session = self._start_transcription(
                gated_params=gated, audio_format=audio_format, prepared_audio=prepared
            )
            # Same seam as the batch hook: the template calls private methods
            # on this value on the very next lines, so a coroutine or a
            # wrong-typed object had to be classified here or not at all.
            require_sync_result(
                session, "_start_transcription()", expected_type=TranscriptionSession
            )
        except ValidationError as exc:
            # Same engine-fault seam as the batch wrap on _transcribe: params
            # were validated before this point, so a pydantic ValidationError
            # escaping the hook is the ENGINE constructing an invalid model.
            # Unwrapped it is a ValueError subclass and every transport
            # misattributes it as a client mistake (WS "unsupported" echoing
            # unsanitized pydantic detail; CLI usage-error exit 2).
            raise TranscriptionError(
                "Engine raised an unwrapped validation error inside its "
                "_start_transcription hook -- an engine/plugin fault, not a "
                "request error. See the chained ValidationError for the "
                "offending fields.",
                hint=(
                    "Report this to the engine plugin's author; a core/plugin "
                    "version mismatch is the usual cause."
                ),
            ) from exc
        # Friend API: validate the reserved-attribute guard now, before the base
        # seeds diagnostics / applies deadline overrides below -- so the check sees
        # the pristine post-__init__ snapshot and a subclass that clobbered base
        # state (for example, its own self._buffer) fails loudly here, not as a
        # cryptic crash deep in the producer.
        session._ensure_reserved_attrs_checked()  # pyright: ignore[reportPrivateUsage]
        # Friend API: the base engine seeds the session's standard-layer
        # diagnostics so they surface through the session's own diagnostics().
        session._attach_initial_diagnostics(  # pyright: ignore[reportPrivateUsage]
            [
                *gate_diags,
                *lang_diags,
                *(prepared.diagnostics if prepared is not None else []),
            ]
        )
        # Friend API: bind the effective capabilities, so the session checks
        # each event against them (bind_session_capabilities describes the
        # check). An application may rely on a declaration (for example, act
        # on a final because the engine declares no re-segmentation), so the
        # check runs where the application runs, not only in the compliance
        # suite. The fallback to the default domain is only a defense: every
        # path above requires streaming_input or streaming_output, and a
        # validated capability tree supports neither without a streaming
        # domain.
        session._bind_streaming_capabilities(  # pyright: ignore[reportPrivateUsage]
            self.effective_capabilities.streaming or StreamingCapabilities()
        )
        if deadlines is not None:
            session._apply_deadline_overrides(deadlines)  # pyright: ignore[reportPrivateUsage]
        return session

    def _start_transcription(
        self,
        *,
        gated_params: RuntimeParams,
        audio_format: AudioFormat | None,
        prepared_audio: PreparedAudio | None,
    ) -> TranscriptionSession:
        """Create a session without entering it. Override this synchronous method for streaming.

        For a complete recording, consume ``prepared_audio`` in your session. Otherwise read
        incoming chunks. If both audio arguments are ``None``, the engine must know how to
        interpret the chunks without a caller-supplied format.

        Args:
            gated_params: Options after capability checks and language selection, fixed for the
                session.
            audio_format: Format for incremental frames, when specified.
            prepared_audio: Recording prepared for the model, only for whole-input streaming.

        Returns:
            An instance of your :class:`~standard_asr.runtime.streaming.TranscriptionSession`
            subclass. Open resources when the caller enters it.

        Raises:
            UnsupportedFeatureError: The default implementation has no streaming session.
        """
        raise UnsupportedFeatureError(
            f"Engine {self.properties.engine_id!r} does not support streaming.",
            mode="streaming",
            hint="Use an engine that declares 'streaming_input' or 'streaming_output'.",
        )


__all__ = [
    "EngineBase",
    "StandardASR",
    "bind_session_capabilities",
    "finalize_result",
    "ensure_wire_format_supported",
    "require_engine_protocol",
]
