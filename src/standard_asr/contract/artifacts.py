# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Describe the resources one request needs and the progress of an acquisition.

Pass an :class:`ArtifactContext` to the engine before transcription. Inspect each
:class:`ArtifactRequirement` when the report says the required files are missing or their state is
unknown. The report describes only the mode, options and configuration you checked.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Annotated, Final

from pydantic import (
    AnyUrl,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    UrlConstraints,
    field_validator,
    model_validator,
)

from standard_asr.contract.capabilities import ModeName
from standard_asr.contract.params import RuntimeParams
from standard_asr.contract.results import Diagnostic

_CODE_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"
_ARTIFACT_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"

ArtifactState = Annotated[str, StringConstraints(pattern=_CODE_PATTERN)]
"""Open vocabulary for one logical artifact requirement's state."""

ArtifactReadiness = Annotated[str, StringConstraints(pattern=_CODE_PATTERN)]
"""Open vocabulary for aggregate inference readiness."""

ArtifactActionKind = Annotated[str, StringConstraints(pattern=_CODE_PATTERN)]
"""Open vocabulary for an external action required from an operator."""

ArtifactAcquisitionBlocker = Annotated[str, StringConstraints(pattern=_CODE_PATTERN)]
"""Open vocabulary for a reason that prevents explicit acquisition."""

ArtifactProgressPhase = Annotated[str, StringConstraints(pattern=_CODE_PATTERN)]
"""Open vocabulary for an artifact operation's current phase."""

ArtifactProgressUnit = Annotated[str, StringConstraints(pattern=_CODE_PATTERN)]
"""Open vocabulary for artifact progress-count units."""

HttpsUrl = Annotated[
    AnyUrl,
    UrlConstraints(allowed_schemes=["https"], host_required=True),
]
"""An HTTPS display URL that Standard ASR never dereferences."""

_ArtifactId = Annotated[str, StringConstraints(pattern=_ARTIFACT_ID_PATTERN)]


#: The engine can use this item for inference.
ARTIFACT_READY: Final = "ready"
#: The item is absent.
ARTIFACT_MISSING: Final = "missing"
#: Only part of the item is present.
ARTIFACT_INCOMPLETE: Final = "incomplete"
#: The item failed an integrity or layout check.
ARTIFACT_CORRUPT: Final = "corrupt"
#: Inspection could not establish the state of this item.
ARTIFACT_UNKNOWN: Final = "unknown"

#: All items required for this request are ready. Missing optional items do not prevent
#: readiness.
ARTIFACTS_READY: Final = "ready"
#: A required item is missing, incomplete or corrupt.
ARTIFACTS_UNAVAILABLE: Final = "unavailable"
#: The report cannot confirm readiness and has no known failure of a required item.
ARTIFACTS_UNKNOWN: Final = "unknown"
#: Artifact management does not apply to this request.
ARTIFACTS_NOT_APPLICABLE: Final = "not_applicable"

#: The operator must accept terms before proceeding.
ARTIFACT_ACTION_ACCEPT_TERMS: Final = "accept_terms"
#: The operator must supply credentials or sign in.
ARTIFACT_ACTION_AUTHENTICATE: Final = "authenticate"
#: The provider requires approval for access.
ARTIFACT_ACTION_REQUEST_ACCESS: Final = "request_access"
#: The operator must supply the required files.
ARTIFACT_ACTION_PROVIDE_ARTIFACTS: Final = "provide_artifacts"
#: The operator must install an external dependency.
ARTIFACT_ACTION_INSTALL_EXTERNAL: Final = "install_external"
#: Read the accompanying message for the required action.
ARTIFACT_ACTION_OTHER: Final = "other"

#: The active download policy prevents acquisition.
ARTIFACT_BLOCKER_DOWNLOADS_DISABLED: Final = "downloads_disabled"
#: The operator must complete one or more actions before acquisition.
ARTIFACT_BLOCKER_ACTION_REQUIRED: Final = "action_required"
#: The engine cannot acquire this item itself.
ARTIFACT_BLOCKER_UNSUPPORTED: Final = "unsupported"

#: The engine is identifying what it needs to acquire.
ARTIFACT_PROGRESS_RESOLVING: Final = "resolving"
#: Artifact data is in transit.
ARTIFACT_PROGRESS_TRANSFERRING: Final = "transferring"
#: The engine is unpacking files.
ARTIFACT_PROGRESS_EXTRACTING: Final = "extracting"
#: The engine is converting files into a usable format.
ARTIFACT_PROGRESS_CONVERTING: Final = "converting"
#: The engine is checking the acquired files.
ARTIFACT_PROGRESS_VERIFYING: Final = "verifying"
#: The engine is finishing installation.
ARTIFACT_PROGRESS_FINALIZING: Final = "finalizing"
#: Progress counts bytes.
ARTIFACT_PROGRESS_UNIT_BYTES: Final = "bytes"
#: Progress counts files.
ARTIFACT_PROGRESS_UNIT_FILES: Final = "files"

_KNOWN_READINESS_VALUES = frozenset(
    {ARTIFACTS_READY, ARTIFACTS_UNAVAILABLE, ARTIFACTS_UNKNOWN, ARTIFACTS_NOT_APPLICABLE}
)
_KNOWN_UNAVAILABLE_STATES = frozenset({ARTIFACT_MISSING, ARTIFACT_INCOMPLETE, ARTIFACT_CORRUPT})
_KNOWN_BLOCKERS = frozenset(
    {
        ARTIFACT_BLOCKER_ACTION_REQUIRED,
        ARTIFACT_BLOCKER_DOWNLOADS_DISABLED,
        ARTIFACT_BLOCKER_UNSUPPORTED,
    }
)


class ArtifactContext(BaseModel):
    """Identify the request to check before sending audio.

    Use the same mode and options you intend to use for transcription. For example, requesting
    word timestamps may require an additional model for alignment.

    Attributes:
        mode: Select batch or streaming explicitly. If omitted, the engine normally prefers batch
            when available.
        params: Options that can change what the engine needs. Each new context gets its own empty
            request by default.

    Raises:
        ValidationError: The mode, parameters or other input fields are invalid.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: ModeName | None = None
    params: RuntimeParams = Field(default_factory=RuntimeParams)


class ArtifactAction(BaseModel):
    """Tell an operator what to do before an artifact can become available.

    Attributes:
        kind: Action code. Display the message even if the application does not recognize the
            code.
        message: Explanation of the step to take. Keep credentials out of it.
        url: Optional HTTPS link for display. The core never opens it. Leave out usernames,
            passwords and tokens.

    Raises:
        ValidationError: A field is invalid, including an invalid code or a URL without an HTTPS
            host or with user information.
    """

    # ``revalidate_instances`` because pydantic's default accepts an existing
    # instance of this class verbatim when it is nested in another model: only
    # MODEL-level validators rerun, so a field-level constraint (the ``kind``
    # token shape, the HTTPS ``url``) never gets a second look. An engine reaches
    # that state without any exotic API -- ``model_copy(update=...)`` skips
    # validation by design, and adjusting one field of a template action is the
    # obvious thing to write. Re-validating here keeps "nested in a report" and
    # "constructed directly" the same contract.
    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    kind: ArtifactActionKind
    message: str
    url: HttpsUrl | None = None

    @field_validator("url")
    @classmethod
    def _url_has_no_user_information(cls, value: AnyUrl | None) -> AnyUrl | None:
        """Reject credentials embedded in an action URL.

        Args:
            value: Validated HTTPS URL, or ``None``.

        Returns:
            The validated URL unchanged.

        Raises:
            ValueError: If the URL contains a username or password.
        """
        if value is not None and (value.username is not None or value.password is not None):
            raise ValueError("Artifact action URLs must not contain user information.")
        return value


class ArtifactRequirement(BaseModel):
    """One dependency of a request, which can span several files.

    Match reports and progress updates by ID within the same engine. Several items can share
    files, so adding the sizes can overstate disk usage. A path or ID does not give permission to
    delete anything.

    Attributes:
        artifact_id: Up to 128 characters. Start with an ASCII letter or digit. Later characters
            may also include ``.``, ``_``, ``:`` and ``-``.
        label: Display name for this item.
        state: What the engine knows about the local copy. Treat unfamiliar values like
            ``"unknown"``.
        required_for_inference: Whether this item affects readiness for the request.
        can_acquire_now: Whether the engine can obtain this item on request now.
        may_acquire_during_inference: Whether transcription itself can obtain the item.
        source_is_mutable: Whether the source can change, as a branch name can. Refresh can apply
            even when the item is ready.
        acquisition_blocker: What prevents explicit acquisition. Treat an unfamiliar blocker as
            preventing acquisition.
        required_actions: Steps for the operator. Of the standard blockers, only
            ``"action_required"`` takes actions and requires at least one.
        location: Absolute path to a file or directory, if known.
        size_bytes: Current logical size in bytes, if known.
        expected_size_bytes: Size of a complete copy in bytes, if known.
        artifact_version: Revision or version string for the engine to interpret.

    Raises:
        ValidationError: A field is invalid, a size is negative, the location is relative or the
            state conflicts with acquisition details. A ready item has no blocker or actions and
            sets ``can_acquire_now=False``. For other states, the item needs either a blocker
            or immediate acquisition without actions.
    """

    # ``revalidate_instances`` for the reason given on :class:`ArtifactAction`:
    # without it, only the model-level validator below reruns when a requirement
    # is nested in a report, so a negative size, a malformed ``artifact_id``, or
    # a RELATIVE ``location`` -- which the protocol states MUST be absolute --
    # reaches the report and its JSON projection unchallenged. The template maps
    # the resulting ValidationError to EngineContractError, which is the fault
    # ownership AR.2 assigns to a hook that returns an invalid requirement.
    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    artifact_id: _ArtifactId
    label: str
    state: ArtifactState
    required_for_inference: bool
    can_acquire_now: bool
    may_acquire_during_inference: bool
    source_is_mutable: bool
    acquisition_blocker: ArtifactAcquisitionBlocker | None = None
    required_actions: tuple[ArtifactAction, ...] = ()
    location: Path | None = None
    size_bytes: int | None = Field(default=None, ge=0)
    expected_size_bytes: int | None = Field(default=None, ge=0)
    artifact_version: str | None = None

    @field_validator("location")
    @classmethod
    def _location_is_absolute(cls, value: Path | None) -> Path | None:
        """Require an absolute location when one is reported.

        Args:
            value: Logical artifact root, or ``None``.

        Returns:
            The validated path unchanged.

        Raises:
            ValueError: If the path is relative.
        """
        if value is not None and not value.is_absolute():
            raise ValueError("Artifact locations must be absolute paths.")
        return value

    @model_validator(mode="after")
    def _validate_acquisition_state(self) -> ArtifactRequirement:
        """Reject contradictory state, blocker, and action combinations.

        Returns:
            The validated requirement.

        Raises:
            ValueError: If the requirement carries an invalid combination.
        """
        if self.state == ARTIFACTS_NOT_APPLICABLE:
            raise ValueError(
                "ArtifactRequirement.state cannot be 'not_applicable'; use report applicability."
            )

        if self.state == ARTIFACT_READY:
            if self.can_acquire_now or self.acquisition_blocker is not None:
                raise ValueError(
                    "A ready artifact cannot be acquired now and cannot carry a blocker."
                )
            if self.required_actions:
                raise ValueError("A ready artifact cannot carry required actions.")
            return self

        if self.can_acquire_now != (self.acquisition_blocker is None):
            raise ValueError(
                "For a non-ready artifact, can_acquire_now must be true exactly "
                "when acquisition_blocker is absent."
            )
        if self.can_acquire_now and self.required_actions:
            raise ValueError("An artifact that can be acquired now cannot carry required actions.")
        if self.acquisition_blocker in _KNOWN_BLOCKERS and bool(self.required_actions) != (
            self.acquisition_blocker == ARTIFACT_BLOCKER_ACTION_REQUIRED
        ):
            raise ValueError(
                "Required actions must be present exactly when acquisition_blocker "
                "is the standard 'action_required' blocker."
            )
        return self


def _derive_readiness(
    applicable: bool, requirements: tuple[ArtifactRequirement, ...]
) -> ArtifactReadiness:
    """Derive aggregate readiness from required artifact states.

    Args:
        applicable: Whether artifact management applies to the resolved context.
        requirements: The logical artifact requirements resolved for the context.

    Returns:
        A canonical readiness token.
    """
    if not applicable:
        return ARTIFACTS_NOT_APPLICABLE
    required = tuple(item for item in requirements if item.required_for_inference)
    if all(item.state == ARTIFACT_READY for item in required):
        return ARTIFACTS_READY
    if any(item.state in _KNOWN_UNAVAILABLE_STATES for item in required):
        return ARTIFACTS_UNAVAILABLE
    return ARTIFACTS_UNKNOWN


class ArtifactReport(BaseModel):
    """Summarize whether the files needed for one request are available.

    Use :meth:`from_requirements` to compute readiness. Direct construction requires a readiness
    value. Recognized values must match the requirements. Preserve an unknown value when
    forwarding a report, and do not assume the model is ready.

    Attributes:
        mode: Resolved inference mode for this report.
        applicable: Whether artifact management applies to this request.
        requirements: Required and optional items in the order reported by the engine.
        diagnostics: Information such as changes to requested options.
        readiness: Combined status of required items. This cannot establish whether inference
            itself succeeds.

    Raises:
        ValidationError: The report contains duplicate IDs, has requirements when
            ``applicable=False``, gives an inconsistent known readiness value or fails field
            validation.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: ModeName
    applicable: bool
    requirements: tuple[ArtifactRequirement, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()
    readiness: ArtifactReadiness

    @model_validator(mode="after")
    def _readiness_matches_requirements(self) -> ArtifactReport:
        """Check applicability, unique identifiers, and known readiness values.

        Returns:
            The validated report.

        Raises:
            ValueError: If the report is internally inconsistent.
        """
        if not self.applicable and self.requirements:
            raise ValueError("A non-applicable artifact report cannot carry requirements.")
        artifact_ids = [requirement.artifact_id for requirement in self.requirements]
        if len(artifact_ids) != len(set(artifact_ids)):
            raise ValueError("Artifact identifiers must be unique within one report.")

        expected = _derive_readiness(self.applicable, self.requirements)
        if self.readiness in _KNOWN_READINESS_VALUES and self.readiness != expected:
            raise ValueError(
                f"Artifact report readiness {self.readiness!r} does not match "
                f"the derived readiness {expected!r}."
            )
        return self

    @classmethod
    def from_requirements(
        cls,
        *,
        mode: ModeName,
        applicable: bool,
        requirements: Iterable[ArtifactRequirement] = (),
        diagnostics: Iterable[Diagnostic] = (),
    ) -> ArtifactReport:
        """Compute readiness from the required items and construct a report.

        Any missing, incomplete or corrupt required item makes a request unavailable. Otherwise
        the state is unknown unless every required item is ready. With no required items the
        result is ready, provided artifact management applies.

        Args:
            mode: Resolved batch or streaming mode.
            applicable: Pass ``False`` with no requirements for ``"not_applicable"``.
            requirements: Items with unique IDs. The method consumes the iterable once.
            diagnostics: Diagnostics to keep with the report.

        Returns:
            A report with the supplied items and diagnostics stored as tuples.

        Raises:
            ValidationError: The items or other inputs violate the report's field or consistency
                checks.
        """
        requirement_tuple = tuple(requirements)
        return cls(
            mode=mode,
            applicable=applicable,
            requirements=requirement_tuple,
            diagnostics=tuple(diagnostics),
            readiness=_derive_readiness(applicable, requirement_tuple),
        )


class ArtifactProgress(BaseModel):
    """One update delivered to a synchronous acquisition callback.

    The callback can run on another thread. Updates arrive in order without overlapping. A count
    can be useful even when the total is unknown. Show a percentage only when the completed count
    and a positive total are both available.

    Attributes:
        phase: Current step, for example ``"transferring"``. An unfamiliar phase is for display.
        artifact_id: The item this step concerns, if any.
        completed_units: Amount completed, if known.
        total_units: Expected total, if known.
        unit: What the counts measure, such as ``"bytes"`` or ``"files"``.

    Raises:
        ValidationError: A count is negative, the completed count exceeds the total, a code or ID
            is invalid, or a unit is present without a count or missing when a count is present.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: ArtifactProgressPhase
    artifact_id: _ArtifactId | None = None
    completed_units: int | None = Field(default=None, ge=0)
    total_units: int | None = Field(default=None, ge=0)
    unit: ArtifactProgressUnit | None = None

    @model_validator(mode="after")
    def _validate_counts(self) -> ArtifactProgress:
        """Require coherent progress counts and units.

        Returns:
            The validated progress update.

        Raises:
            ValueError: If counts and their unit disagree or completed units
                exceed total units.
        """
        has_count = self.completed_units is not None or self.total_units is not None
        if has_count != (self.unit is not None):
            raise ValueError("Progress unit must be present exactly when a count is present.")
        if (
            self.completed_units is not None
            and self.total_units is not None
            and self.completed_units > self.total_units
        ):
            raise ValueError("completed_units cannot exceed total_units.")
        return self


ArtifactProgressCallback = Callable[[ArtifactProgress], None]
"""A synchronous callback that accepts one validated update and returns ``None``.

If it raises, the runtime stops sending updates and continues the acquisition. A successful
operation and final check then raise ``ArtifactProgressCallbackError`` with the final report.
"""


__all__ = [
    "ARTIFACTS_NOT_APPLICABLE",
    "ARTIFACTS_READY",
    "ARTIFACTS_UNAVAILABLE",
    "ARTIFACTS_UNKNOWN",
    "ARTIFACT_ACTION_ACCEPT_TERMS",
    "ARTIFACT_ACTION_AUTHENTICATE",
    "ARTIFACT_ACTION_INSTALL_EXTERNAL",
    "ARTIFACT_ACTION_OTHER",
    "ARTIFACT_ACTION_PROVIDE_ARTIFACTS",
    "ARTIFACT_ACTION_REQUEST_ACCESS",
    "ARTIFACT_BLOCKER_ACTION_REQUIRED",
    "ARTIFACT_BLOCKER_DOWNLOADS_DISABLED",
    "ARTIFACT_BLOCKER_UNSUPPORTED",
    "ARTIFACT_CORRUPT",
    "ARTIFACT_INCOMPLETE",
    "ARTIFACT_MISSING",
    "ARTIFACT_PROGRESS_CONVERTING",
    "ARTIFACT_PROGRESS_EXTRACTING",
    "ARTIFACT_PROGRESS_FINALIZING",
    "ARTIFACT_PROGRESS_RESOLVING",
    "ARTIFACT_PROGRESS_TRANSFERRING",
    "ARTIFACT_PROGRESS_UNIT_BYTES",
    "ARTIFACT_PROGRESS_UNIT_FILES",
    "ARTIFACT_PROGRESS_VERIFYING",
    "ARTIFACT_READY",
    "ARTIFACT_UNKNOWN",
    "ArtifactAcquisitionBlocker",
    "ArtifactAction",
    "ArtifactActionKind",
    "ArtifactContext",
    "ArtifactProgress",
    "ArtifactProgressCallback",
    "ArtifactProgressPhase",
    "ArtifactProgressUnit",
    "ArtifactReadiness",
    "ArtifactReport",
    "ArtifactRequirement",
    "ArtifactState",
    "HttpsUrl",
]
