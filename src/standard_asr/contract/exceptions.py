# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Handle failures in discovery, configuration, transcription, streaming and subtitle export.

Catch a specific exception if your application can recover. Use :class:`StandardASRError` for
other errors in this family. Invalid arguments can also raise built-in exceptions or a Pydantic
validation error. After a streaming session opens, watch for error events as well.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Final, Literal

if TYPE_CHECKING:
    from standard_asr.contract.artifacts import ArtifactAction, ArtifactReport


class StandardASRError(Exception):
    """Base class for errors the Standard ASR protocol and library define.

    Several subclasses also inherit from a built-in exception. Catch this family before
    ``ValueError`` to keep a bad engine configuration separate from an invalid argument to your
    own code.

    The library does not convert every failure to this type. For example, building a request with
    an invalid language raises a Pydantic validation error before any engine method runs.
    """

    pass


class StructuredError(StandardASRError):
    """An error with optional fields that an application can read directly.

    Use the exception type to choose a response. Use ``param`` to identify a field in your form
    and ``hint`` to explain a remedy when one is available. Details can contain private data.
    Review them before logging or displaying them.

    Args:
        message: Explanation returned by ``str(error)``.
        param: Name of the affected parameter or setting.
        hint: Suggested action.
        details: Structured context, such as the problems found while validating a configuration.
    """

    def __init__(
        self,
        message: str = "",
        *,
        param: str | None = None,
        hint: str | None = None,
        details: list[dict[str, Any]] | None = None,
    ) -> None:
        self.param = param
        self.hint = hint
        self.details = details
        super().__init__(message)


class ProtocolCompatibilityError(StandardASRError):
    """The core cannot use the protocol version an engine declares.

    Check the direction of the mismatch before updating software. An older declaration can require
    a newer plugin. A newer one can require a newer core or a compatible plugin release.

    Args:
        message: Why the check failed.
        protocol_version: Declaration from the engine.
        feature: Key of the feature whose minimum version the engine missed, if applicable.
        required_protocol_version: Minimum for that feature. Both feature fields are ``None`` if
            the general version check failed.
    """

    def __init__(
        self,
        message: str,
        *,
        protocol_version: str,
        feature: str | None = None,
        required_protocol_version: str | None = None,
    ) -> None:
        self.protocol_version = protocol_version
        self.feature = feature
        self.required_protocol_version = required_protocol_version
        super().__init__(message)


class ConfigError(StructuredError, ValueError):
    """A setting supplied to an engine is invalid.

    Examples include a malformed URL in a configuration file and a default language the model
    cannot select. See :class:`StructuredError` for the constructor fields. Catch
    :class:`ConfigurationRequiredError` first if your application can ask for missing settings.

    The CLI user controls flags and environment variables, so configuration errors give exit code
    2. A client of the reference server has no control over the engine configuration. An invalid
    setting there normally gives HTTP 500 or a WebSocket ``internal_error``.

    Use :class:`EngineContractError` for a defect in the engine declaration that a new setting
    cannot fix.
    """

    pass


class ConfigurationRequiredError(ConfigError):
    """A required setting is absent, for example a credential.

    :meth:`~standard_asr.runtime.config.BaseConfig.from_env` raises this subclass only when every
    failure concerns a required top-level field that the environment could supply and no value was
    supplied for that field. A missing nested field in a supplied object counts as invalid
    configuration. Supply the value explicitly or set its documented environment variable before
    constructing the engine again.

    If construction requires a setting unavailable in the test environment, the compliance suite
    skips checks that need the instance. Other configuration errors fail construction checks. The
    reference server reports missing settings as HTTP 503 or a WebSocket ``service_unavailable``
    error without naming the settings.
    """

    pass


class TranscriptionError(StructuredError):
    """An engine failed during inference or built invalid data in a transcription hook.

    An engine author wraps batch inference, service and SDK failures with ``raise
    TranscriptionError(...) from exc``. ``EngineBase`` converts a Pydantic validation error
    escaping ``_transcribe`` or ``_start_transcription`` to this type. Other plugin exceptions can
    escape if the plugin does not wrap them. Artifact failures have their own exceptions.

    Args:
        message: What failed.
        param: Affected field or parameter, if known.
        hint: Suggested action.
        details: Structured context for the failure.
        retriable: Whether the engine thinks a retry could help. ``None`` means it has no advice.
            Even with ``True``, check the risk of duplicate work or charges.
    """

    def __init__(
        self,
        message: str = "",
        *,
        param: str | None = None,
        hint: str | None = None,
        details: list[dict[str, Any]] | None = None,
        retriable: bool | None = None,
    ) -> None:
        self.retriable = retriable
        super().__init__(message, param=param, hint=hint, details=details)


class ArtifactStatusError(StructuredError):
    """The engine could not complete an inspection of its model files.

    A completed inspection can return an unknown state or a list of missing files. Use this
    exception when the inspection itself fails unexpectedly.
    """

    pass


#: Closed availability vocabulary; MUST mirror the ``reason`` ``Literal`` on
#: :class:`ArtifactUnavailableError`. Enforced at construction because the
#: annotation alone does not run: consumers branch on the token (the CLI exit
#: split, wire mappings), so a typo'd or wrong-typed value from an engine's
#: ``raise`` would misclassify the failure silently -- and a value that cannot
#: be hashed crashes the consumer's membership test instead of the engine hook
#: that authored it.
_ARTIFACT_UNAVAILABLE_REASONS: Final = frozenset(
    {"missing", "incomplete", "corrupt", "unknown", "action_required", "downloads_disabled"}
)

#: Closed acquisition vocabulary; MUST mirror the ``reason`` ``Literal`` on
#: :class:`ArtifactAcquisitionError` (protocol.md AR.5 keeps it portable).
_ARTIFACT_ACQUISITION_REASONS: Final = frozenset(
    {"downloads_disabled", "action_required", "unsupported", "busy", "failed"}
)


def _check_artifact_reason(reason: object, allowed: frozenset[str]) -> None:
    """Require a closed-vocabulary artifact ``reason`` token at construction.

    Args:
        reason: Engine-supplied reason token.
        allowed: The closed vocabulary the owning exception declares.

    Returns:
        None.

    Raises:
        TypeError: If ``reason`` is not a string.
        ValueError: If ``reason`` is not in the closed vocabulary.
    """
    if not isinstance(reason, str):
        raise TypeError(f"reason must be one of {sorted(allowed)}, not {type(reason).__name__}.")
    if reason not in allowed:
        raise ValueError(f"reason {reason!r} is not one of {sorted(allowed)}.")


def _checked_artifact_report(report: object) -> ArtifactReport:
    """Re-validate an artifact ``report`` payload at construction.

    Consumers dereference the report structurally (the CLI renders
    ``report.requirements``, and each requirement's actions, inside its
    exception handler), so a wrong-typed payload would crash the reporting
    boundary instead of the code that attached it. An ``isinstance`` check
    proves the class, not the contents: ``model_copy(update=...)`` skips
    validation by design, so an engine that adjusts one field of a status
    report can attach an ``ArtifactReport`` whose ``requirements`` never met a
    validator. The report is therefore rebuilt from a plain-data dump of its
    fields. A bare ``model_validate(report)`` would not do: pydantic reruns
    only the model-level validator on an existing instance, and that validator
    itself reads the requirements.

    Args:
        report: Engine-supplied report payload.

    Returns:
        The re-validated report.

    Raises:
        TypeError: If the payload is not an ``ArtifactReport``.
        ValueError: If the report fails re-validation (pydantic's
            ``ValidationError``).
    """
    # Imported here, not at module top: the exception hierarchy is the bottom
    # layer of the contract package and must stay importable without pulling
    # in the artifact data models (which is also why the top-level import is
    # TYPE_CHECKING-only). The exception constructors are cold paths.
    from standard_asr.contract.artifacts import ArtifactReport

    if report is None:
        raise TypeError("report must be an ArtifactReport, not None.")
    if not isinstance(report, ArtifactReport):
        raise TypeError(f"report must be an ArtifactReport, not {type(report).__name__}.")
    # ``warnings=False`` on the intermediate dump only, for the reason
    # DeclaredEngineMetadata.to_protocol_dict() gives: serializing a field whose
    # value is not its declared type emits a pydantic serializer warning, and
    # the ValidationError below carries everything that warning would.
    return ArtifactReport.model_validate(report.model_dump(mode="python", warnings=False))


def _checked_required_actions(actions: Iterable[object]) -> tuple[ArtifactAction, ...]:
    """Re-validate directly attached artifact actions at construction.

    ``ArtifactAction`` re-validates itself when nested in a report, but an
    action attached straight to an exception crosses no model boundary: a
    ``model_copy(update=...)`` value that skipped the HTTPS/user-information
    validators would otherwise ride the error into the CLI's action rendering
    (protocol.md AR.8: an artifact error's actions must never carry
    credentials).

    Args:
        actions: Engine-supplied actions.

    Returns:
        The re-validated actions as a tuple.

    Raises:
        TypeError: If ``actions`` is not iterable or an item is not an
            ``ArtifactAction``.
        ValueError: If an action fails re-validation (pydantic's
            ``ValidationError``).
    """
    # See _checked_artifact_report for why this import is function-local.
    from standard_asr.contract.artifacts import ArtifactAction

    validated: list[ArtifactAction] = []
    for action in tuple(actions):
        if not isinstance(action, ArtifactAction):
            raise TypeError(
                f"required_actions items must be ArtifactAction, not {type(action).__name__}."
            )
        validated.append(ArtifactAction.model_validate(action))
    return tuple(validated)


class ArtifactUnavailableError(StructuredError):
    """Inference or warm-up needs files that the engine cannot use.

    Read ``report.requirements`` to identify the affected items and any actions the operator needs
    to take. A report can contain optional items as well. After fixing the problem, check the
    status again.

    Args:
        message: What prevented inference or warm-up.
        reason: ``"missing"``, ``"incomplete"``, ``"corrupt"``, ``"unknown"``,
            ``"action_required"`` or ``"downloads_disabled"``.
        report: Required artifact report. The constructor validates a fresh copy.
        hint: Suggested remedy.

    Raises:
        TypeError: The reason is not a string or the report has the wrong type.
        ValueError: The reason is unknown or the report fails validation.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: Literal[
            "missing",
            "incomplete",
            "corrupt",
            "unknown",
            "action_required",
            "downloads_disabled",
        ],
        report: ArtifactReport,
        hint: str | None = None,
    ) -> None:
        _check_artifact_reason(reason, _ARTIFACT_UNAVAILABLE_REASONS)
        self.reason = reason
        self.report = _checked_artifact_report(report)
        super().__init__(message, hint=hint)


class ArtifactAcquisitionError(StructuredError):
    """An explicit or automatic attempt to acquire model files failed or could not begin.

    Files can change before an error occurs. If an engine's acquisition hook raised this error
    without a report, ``EngineBase`` attaches the report from before the attempt. Check the status
    again to see which files are now usable.

    Args:
        message: Why the operation could not complete.
        reason: ``"downloads_disabled"``, ``"action_required"``, ``"unsupported"``, ``"busy"`` or
            ``"failed"``.
        report: Artifact report, if available.
        required_actions: Steps the operator needs to take, in display order.
        retriable_after: Suggested wait in seconds before trying again, if known.
        hint: Suggested remedy.

    Raises:
        TypeError: A reason, report or action has the wrong type.
        ValueError: The reason is unknown, an action or report fails validation, or the retry
            delay is negative or not finite.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: Literal[
            "downloads_disabled",
            "action_required",
            "unsupported",
            "busy",
            "failed",
        ],
        report: ArtifactReport | None = None,
        required_actions: tuple[ArtifactAction, ...] = (),
        retriable_after: float | None = None,
        hint: str | None = None,
    ) -> None:
        if retriable_after is not None and (
            not math.isfinite(retriable_after) or retriable_after < 0
        ):
            raise ValueError("retriable_after must be finite and nonnegative.")
        _check_artifact_reason(reason, _ARTIFACT_ACQUISITION_REASONS)
        self.reason = reason
        self.report = None if report is None else _checked_artifact_report(report)
        self.required_actions = _checked_required_actions(required_actions)
        self.retriable_after = retriable_after
        super().__init__(message, hint=hint)


class ArtifactProgressCallbackError(StandardASRError):
    """Acquisition and the final check succeeded, but the progress callback failed.

    The runtime stops delivering updates after the first callback failure. It reports that failure
    only if the operation otherwise succeeds. Check ``report`` before trying to download anything
    again.

    Args:
        message: What failed while reporting progress.
        report: Final artifact report from the successful operation.
    """

    def __init__(self, message: str, *, report: ArtifactReport) -> None:
        self.report = report
        super().__init__(message)


class AudioProcessingError(StandardASRError):
    """The library could not read, decode or convert the audio.

    Check the input source, size limits and installed decoders. For an array, check its shape,
    sample rate and sample values. Some operating system and decoder exceptions can also reach a
    caller directly.
    """

    pass


class IncompatibleAudioInputError(AudioProcessingError):
    """No available conversion can deliver this audio to the selected engine.

    For example, the application has a local array and the model requires a URL it can fetch
    remotely. The library does not upload the array to make one.

    Args:
        provided: Description of the supplied input.
        accepted: Input kinds the model accepts.
        hint: Suggested change to the input or model.
    """

    def __init__(self, provided: str, accepted: object, hint: str) -> None:
        self.provided = provided
        self.accepted = accepted
        self.hint = hint
        super().__init__(f"Cannot deliver {provided} to an engine that accepts {accepted}. {hint}")


class UnsupportedFeatureError(StructuredError):
    """The selected model cannot honor a request in this mode.

    Strict checking rejects unsupported options. Best effort can drop an option and record a
    diagnostic. Some requests still fail under either policy. An engine without streaming input
    cannot start accepting live audio by ignoring the format.

    Args:
        message: Reason for rejecting the request.
        param: Affected parameter, such as ``"diarization"`` or ``"audio_format"``, if known.
        mode: ``"batch"`` or ``"streaming"``, when the error concerns a mode.
        hint: Suggested change to the request or choice of engine.
    """

    def __init__(
        self,
        message: str,
        *,
        param: str | None = None,
        mode: str | None = None,
        hint: str | None = None,
    ) -> None:
        self.mode = mode
        super().__init__(message, param=param, hint=hint)


class InvalidProviderParamError(StructuredError, ValueError):
    """The engine cannot use the supplied ``provider_params``.

    This can happen when you switch models and keep options from the previous plugin. Remove them
    or use the selected engine's parameter type. Best effort still rejects invalid provider
    parameters. See :class:`StructuredError` for the optional context.
    """

    pass


class EngineContractError(StandardASRError):
    """An engine broke a rule that the application relies on.

    For example, a synchronous method returned a coroutine, or a factory constructed an engine
    whose properties differ from its declaration. Report the method or declaration and plugin
    version to the engine author. Changing the recording or relaxing the request policy cannot fix
    these defects.

    The CLI treats this as an engine failure. The reference server normally returns a generic HTTP
    500 or a WebSocket ``internal_error``.
    """

    pass


class SubtitleRenderingError(StandardASRError, ValueError):
    """At least one segment with visible text lacks a usable time interval.

    With the default policy, :func:`~standard_asr.renderers.to_srt` and
    :func:`~standard_asr.renderers.to_vtt` reject missing endpoints and spans that round to zero
    milliseconds. Use ``"omit"`` to drop those segments or ``"collapse"`` to keep the transcript
    in one cue without the original timing or speakers.

    Args:
        message: Why the output cannot represent the transcript.
        unrenderable: Number of segments with visible text that lack a usable interval, if known.
        total: Number of segments with visible text, if known. The renderers exclude empty and
            whitespace-only segments from both counts.
    """

    def __init__(
        self,
        message: str = "",
        *,
        unrenderable: int | None = None,
        total: int | None = None,
    ) -> None:
        self.unrenderable = unrenderable
        self.total = total
        super().__init__(message)


class StreamClosedError(StandardASRError):
    """Audio input has ended or the synchronous session can no longer run the operation.

    Stop sending audio after ``end_audio()`` or a terminal event. When using ``SyncSession``,
    enter its context before reading events. Leaving the context or a timeout that shuts down its
    event loop can also make later calls fail with this error.
    """

    pass


class InvalidSessionUseError(StandardASRError, ValueError):
    """The application tried to use the same session in incompatible ways.

    Choose either ``feed()`` or manual input. Call ``feed()`` at most once and give the event
    stream one reader. Asking for a second iterator also fails after the first reader finishes.
    This error alone cannot tell you whether the stream has ended.
    """

    pass


class FFmpegNotFoundError(AudioProcessingError, FileNotFoundError):
    """Decoding requires FFmpeg and the executable could not be found.

    Install FFmpeg and make the ``ffmpeg`` command available on the process's ``PATH``.
    """

    pass


class FFprobeNotFoundError(AudioProcessingError, FileNotFoundError):
    """Audio inspection requires FFprobe and the executable could not be found.

    Install the FFmpeg utilities and make the ``ffprobe`` command available on the process's
    ``PATH``.
    """

    pass


class DiscoveryError(StandardASRError):
    """Base class for invalid plugin registrations, model lookups and failures to load a factory."""

    pass


class EntrypointValidationError(DiscoveryError, ValueError):
    """An entry point, model key or lookup failed validation.

    Check the installed presets for a matching ``engine_id/model_name``. Strict discovery also
    reports invalid registrations and conflicts together in this exception.
    """

    pass


class FactoryLoadError(DiscoveryError, ImportError):
    """The registry could not load an entry point or read the engine declaration it needs.

    Check that the plugin imports, the target is callable and a factory declares the concrete
    engine class it returns. A request for the configuration schema can also fail if the engine's
    ``config_type`` cannot produce JSON Schema.
    """

    pass


__all__ = [
    "AudioProcessingError",
    "ArtifactAcquisitionError",
    "ArtifactProgressCallbackError",
    "ArtifactStatusError",
    "ArtifactUnavailableError",
    "ConfigError",
    "ConfigurationRequiredError",
    "DiscoveryError",
    "EngineContractError",
    "EntrypointValidationError",
    "FFmpegNotFoundError",
    "FFprobeNotFoundError",
    "FactoryLoadError",
    "IncompatibleAudioInputError",
    "InvalidProviderParamError",
    "InvalidSessionUseError",
    "ProtocolCompatibilityError",
    "StandardASRError",
    "StreamClosedError",
    "StructuredError",
    "SubtitleRenderingError",
    "TranscriptionError",
    "UnsupportedFeatureError",
]
