# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Options for a single transcription or streaming session.

Pass :class:`RuntimeParams` in Python. Use :class:`WireRuntimeParams` for untyped JSON. Both check
the shape of the request. The engine checks support in the selected mode.
"""

from __future__ import annotations

from enum import Enum
from typing import Final, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import PydanticCustomError

from standard_asr.contract.capabilities import WordTimestampGranularityName
from standard_asr.contract.language import AUTO, is_valid_bcp47, normalize_bcp47


class WordTimestampGranularity(str, Enum):
    """Unit to time when the engine supports the requested granularity.

    Check the mode's ``word_timestamps.granularities`` before requesting a unit.

    Attributes:
        WORD: Time each word.
        SEGMENT: Time each segment.
        CHAR: Request character timings. The protocol reserves this value.
    """

    WORD = "word"
    SEGMENT = "segment"
    CHAR = "char"


# Enforce the single-source-of-truth link at import time. The request
# enum (`WordTimestampGranularity`) and the capability `Literal`
# (`WordTimestampGranularityName`) historically defined the same vocabulary in
# two places with no link; an additive change to one could silently desync the
# other. This invariant makes such a drift a hard import-time failure (a drift
# test asserts the same), so the two are guaranteed to stay identical.
assert {g.value for g in WordTimestampGranularity} == set(get_args(WordTimestampGranularityName)), (
    "WordTimestampGranularity desynced from capabilities.WordTimestampGranularityName"
)


class ProviderParams(BaseModel):
    """Base class for one engine's Python options.

    Define a distinct subclass for each engine and declare that class on the engine. Applications
    construct the subclass and pass the instance in ``RuntimeParams.provider_params``. Switching
    engines can require a new instance of a different class.

    The engine checks the exact class even in best-effort mode. It raises
    :class:`~standard_asr.contract.exceptions.InvalidProviderParamError` for a different class,
    including a subclass with extra fields. The base class itself cannot serve as an engine's
    declared type or as the value in a request.
    """

    # Engine params subclasses may carry `model_*` fields; opt out of pydantic's
    # `model_` protected namespace so they do not warn (the warning fires on
    # older pydantic, for example, the lower-bounds 2.5).
    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())


class DiarizationRequest(BaseModel):
    """Ask the engine to label speakers in the transcript.

    Pass :data:`DIARIZE` or a new instance to ``RuntimeParams(diarization=...)``. The request has
    no settings for speaker count or granularity. In JSON, use ``{}`` to request labels. Omit the
    key or send ``null`` to leave the choice to the engine.

    Raises:
        ValidationError: The object contains any field.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")


#: Request speaker labels with ``RuntimeParams(diarization=DIARIZE)``. The shared request object
#: is immutable.
DIARIZE: Final[DiarizationRequest] = DiarizationRequest()


class RuntimeParams(BaseModel):
    """Options for one batch call or the lifetime of one streaming session.

    Construct this object before calling the engine. Pydantic checks the fields even if the engine
    would ignore an option. It preserves the spelling of valid language tags. Treat the lists as
    read-only after construction.

    Attributes:
        language: Override the configured language with a BCP 47 tag or ``"auto"`` for detection.
            Leave unset to use the engine's default.
        candidate_languages: Limit automatic detection to these languages, in preference order.
            ``None`` inherits the configured list. An empty list clears it for this request.
            A fixed language makes the list irrelevant, but each entry must still be valid.
        word_timestamps: Ask for timings in one of the mode's ``word_timestamps.granularities``.
            Use :attr:`WordTimestampGranularity.SEGMENT` for segment times without word alignment.
        diarization: Pass :data:`DIARIZE` to request speaker labels.
        prompt: Context that may help recognition. Even an empty string requests prompt support.
        phrase_hints: Terms the engine should listen for. Pass ``[]`` to clear the list, even on
            an engine without hint support. A term can still be absent from the transcript.
        on_unsupported: Set ``"degrade_to_prompt"`` to let the runtime append unsupported phrase
            hints to a supported prompt. The default ``"fail"`` leaves the choice to the call's
            strict or best-effort policy.
        provider_params: Instance of the engine's own :class:`ProviderParams` subclass. Pass it
            only to an engine that accepts that class.

    Raises:
        ValidationError: A field is unknown or invalid. Examples include malformed language tags,
            ``"auto"`` in the candidates, a blank phrase hint, or a bare ``ProviderParams``
            instance.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    language: str | None = Field(
        default=None, description="Per-request language (BCP-47 or 'auto')."
    )
    candidate_languages: list[str] | None = Field(
        default=None, description="Candidate languages (auto mode only)."
    )
    word_timestamps: WordTimestampGranularity | None = Field(
        default=None, description="Requested word-timestamp granularity."
    )
    diarization: DiarizationRequest | None = Field(
        default=None,
        description="Speaker-diarization request marker (presence = enable).",
    )
    prompt: str | None = Field(default=None, description="Free-text guidance prompt.")
    phrase_hints: list[str] | None = Field(default=None, description="Phrase-hint boost terms.")
    on_unsupported: Literal["fail", "degrade_to_prompt"] = Field(
        default="fail",
        description=(
            "Guidance degradation policy (opt-in one-way to prompt). This is a "
            "policy directive, not a capability-gated channel. 'fail' means do "
            "NOT degrade. The unsupported channel then follows the standard "
            "strict/best_effort gate: strict raises, best_effort drops with a "
            "diagnostic. 'fail' does NOT force the whole request to fail. "
            "'degrade_to_prompt' opts into the one-way rich->prompt fallback."
        ),
    )
    provider_params: ProviderParams | None = Field(
        default=None, description="Engine-specific typed parameters."
    )

    @field_validator("language")
    @classmethod
    def _validate_language(cls, value: str | None) -> str | None:
        """Reject a malformed language tag at construction (fail-fast).

        A malformed tag is an invalid *value*, not an unsupported feature, so --
        like ``provider_params`` errors -- it always raises,
        independent of the strict / best_effort policy. This keeps a common
        mistake (passing ``"english"`` instead of ``"en"``) from silently
        reaching the engine. ``"auto"`` (auto-detect) and ``None`` are permitted;
        membership against an engine's languages is enforced separately.

        Args:
            value: The provided language tag, ``"auto"``, or ``None``.

        Returns:
            The validated value unchanged.

        Raises:
            ValueError: If ``value`` is a non-empty, non-``"auto"`` string that
                is not a well-formed BCP-47 tag.
        """
        return _validate_language_tag(value)

    @field_validator("candidate_languages")
    @classmethod
    def _validate_candidate_languages(cls, value: list[str] | None) -> list[str] | None:
        """Reject a malformed / ``"auto"`` candidate at construction (fail-fast).

        See :func:`_validate_candidate_language_list`: this gives each
        candidate the same always-raise well-formedness contract the scalar
        ``language`` field already has, so a code bug (a native name, ``"auto"``
        in the candidate list) fails loudly at construction instead of lying
        dormant until the engine/mode happens to reach candidate-language
        resolution in auto mode.

        Args:
            value: The provided candidate-language list, ``[]``, or ``None``.

        Returns:
            The validated value unchanged.

        Raises:
            ValueError: If any item is malformed or is the reserved ``"auto"``.
        """
        return _validate_candidate_language_list(value)

    @field_validator("phrase_hints")
    @classmethod
    def _validate_phrase_hints(cls, value: list[str] | None) -> list[str] | None:
        """Reject empty / whitespace-only phrase-hint terms at construction.

        See :func:`_validate_phrase_hints_list`: a blank term carries no boost
        signal, would fool the degrade survival check (``"" in x`` is always
        true), and could be handed to the engine as an empty string. ``None`` and
        ``[]`` (the requested-but-empty sentinel) pass through.

        Args:
            value: The provided phrase-hint list, ``[]``, or ``None``.

        Returns:
            The validated value unchanged.

        Raises:
            ValueError: If any term is empty or whitespace-only.
        """
        return _validate_phrase_hints_list(value)

    @field_validator("provider_params")
    @classmethod
    def _reject_bare_provider_params(cls, value: ProviderParams | None) -> ProviderParams | None:
        """Reject the bare :class:`ProviderParams` base at construction (fail-fast).

        ``provider_params`` is typed ``ProviderParams | None``, so pydantic would
        otherwise coerce an empty mapping (``provider_params={}``) into a bare
        ``ProviderParams()`` instance -- which then reaches the gate and trips the
        swap-safety check with a misleading swapped-engine message about
        a wrong-engine model, when the real mistake was passing a dict (or the
        base class) instead of the engine's concrete params subclass. The bare
        base carries no fields and is never a valid concrete params model, so it
        is refused here with a message that names the real fix. A concrete
        subclass instance passes through unchanged.

        Args:
            value: The provided provider params, ``None``, or (coerced) a bare
                base instance.

        Returns:
            The validated value unchanged.

        Raises:
            ValueError: If ``value`` is exactly a bare ``ProviderParams`` instance
                (including one coerced from a mapping) rather than ``None`` or a
                concrete subclass.
        """
        if value is not None and type(value) is ProviderParams:
            raise PydanticCustomError(
                "standard_asr_provider_params_base",
                "provider_params must be the engine's concrete ProviderParams "
                "subclass, not the bare ProviderParams base (or a mapping coerced "
                "into it). Pass an instance of the engine's published params type.",
            )
        return value


def _validate_language_tag(value: str | None) -> str | None:
    """Validate a per-request language tag (shared by the params models).

    ``"auto"`` and ``None`` are permitted; any other value must be a well-formed
    BCP-47 tag (membership against an engine's languages is enforced separately).

    Args:
        value: The provided language tag, ``"auto"``, or ``None``.

    Returns:
        The validated value unchanged.

    Raises:
        ValueError: If ``value`` is a non-empty, non-``"auto"`` string that is
            not a well-formed BCP-47 tag.
    """
    if value is None or value == "auto":
        return value
    if not is_valid_bcp47(value):
        # The raw value MUST NOT be embedded in the message: this error is
        # surfaced verbatim by every transport (CLI, logs, the server's
        # unauthenticated 422 body, where validation errors never echo the
        # request input), and a mis-pasted secret sent as `language`
        # would otherwise be reflected back.
        raise PydanticCustomError(
            "standard_asr_language_tag",
            "language tag is not a well-formed BCP-47 language tag "
            "(for example, 'en', 'en-US', 'zh-Hans') or 'auto'.",
        )
    return value


def _validate_candidate_language_list(value: list[str] | None) -> list[str] | None:
    """Validate per-request candidate-language *well-formedness* at construction.

    Mirrors the scalar ``language`` validator's fail-fast contract for each list
    item: a malformed BCP-47 tag or the reserved ``"auto"`` token is an invalid
    *value* (a caller code bug), so it ALWAYS raises here -- independent of the
    strict / best_effort policy (a malformed value MUST always raise, never be
    dropped). Without this, a malformed candidate slipped silently past
    construction and -- because candidate resolution short-circuits an
    *unsupported* candidate axis to ``None`` + a diagnostic BEFORE the per-item
    well-formedness check -- could lie dormant until the caller later switched to
    ``language="auto"`` on a
    supporting engine, defeating fail-fast.

    Only well-formedness and the ``"auto"`` ban are enforced here (the same two
    checks that already always-raise inside
    :func:`~standard_asr.contract.language.effective_candidate_languages`). Membership
    against an engine's ``detectable_languages`` and the ``max`` limit remain
    owned by ``language.py`` (they need engine capabilities, unavailable at
    construction). ``None`` and the empty list ``[]`` (the requested-but-empty
    sentinel) carry no item to validate and pass through.

    Args:
        value: The provided candidate-language list, ``[]``, or ``None``.

    Returns:
        The validated value unchanged.

    Raises:
        ValueError: If any item is not a well-formed BCP-47 tag, or is the
            reserved ``"auto"`` token.
    """
    if not value:  # None or [] -- nothing to validate.
        return value
    for tag in value:
        # is_valid_bcp47 is checked before the 'auto' comparison so an
        # empty/whitespace entry is attributed as malformed (not tripping the
        # normalizer's empty-tag error); 'auto' is well-formed by that guard, so
        # it survives to the reserved-word check below. This matches the ordering
        # in language.effective_candidate_languages exactly.
        if not is_valid_bcp47(tag):
            # The raw value MUST NOT be embedded in the message (same reasoning as
            # the scalar `language` validator: it is echoed verbatim by the
            # server's unauthenticated 422 body and logs).
            raise PydanticCustomError(
                "standard_asr_candidate_language_tag",
                "candidate_languages contains an entry that is not a well-formed "
                "BCP-47 language tag (for example, 'en', 'en-US', 'zh-Hans').",
            )
        if normalize_bcp47(tag) == AUTO:
            raise PydanticCustomError(
                "standard_asr_candidate_language_auto",
                "candidate_languages cannot contain 'auto' (it is a directive, "
                "not a candidate language).",
            )
    return value


def _validate_phrase_hints_list(value: list[str] | None) -> list[str] | None:
    """Reject empty / whitespace-only phrase-hint terms at construction.

    A blank term (``""`` or all whitespace) carries no boost signal and is a
    caller mistake (for example, a stray trailing element from a form). Worse, it breaks
    downstream invariants: the opt-in ``phrase_hints -> prompt`` degrade checks
    whether any term *survived* truncation with ``term in surviving_frame``, and
    ``"" in anything`` is always ``True`` -- so a single ``""`` term would make
    the standard layer falsely report a successful degrade even when every real
    term was truncated away (never silently degrade). The
    per-term character/word limits could also shrink a term to ``""`` and hand a
    blank string to the engine (undefined input). Refusing blank terms here, at
    construction, removes the whole class loudly.

    ``None`` and the empty list ``[]`` (the requested-but-empty sentinel) carry
    no term and pass through unchanged; a non-empty list with only real terms
    passes through unchanged.

    Args:
        value: The provided phrase-hint list, ``[]``, or ``None``.

    Returns:
        The validated value unchanged.

    Raises:
        ValueError: If any term is empty or whitespace-only.
    """
    if not value:  # None or [] -- nothing to validate.
        return value
    if any(not term.strip() for term in value):
        # The raw values are not echoed (a phrase hint could carry sensitive
        # text); the message names the rule, not the offending entry.
        raise PydanticCustomError(
            "standard_asr_phrase_hint_blank",
            "phrase_hints must not contain empty or whitespace-only terms "
            "(use [] to request no hints).",
        )
    return value


class WireRuntimeParams(BaseModel):
    """Portable request fields accepted as JSON by the reference server.

    Use :meth:`to_runtime_params` to pass these options to a Python engine. A client can inspect
    the schema for engine-specific options, but only a Python caller can supply a typed
    ``provider_params`` instance.

    Attributes:
        language: A BCP 47 tag such as ``"en"``, or ``"auto"`` for detection. Omit the field or
            send ``null`` to use the engine's default.
        candidate_languages: Ordered language tags for detection. Omission and ``null`` keep the
            configured list. Send ``[]`` to clear it. No entry may be ``"auto"``.
        word_timestamps: Request a unit the model lists under ``word_timestamps.granularities``.
            See :class:`WordTimestampGranularity` for the JSON values.
        diarization: Send ``{}`` to request speaker labels. Omission and ``null`` mean no request.
        prompt: Context for the engine. Even ``""`` requests prompt support.
        phrase_hints: Terms to favor during recognition. Send ``[]`` to clear them. A term must
            contain at least one character other than whitespace.
        on_unsupported: Send ``"degrade_to_prompt"`` to allow conversion of unsupported hints
            into a prompt. The default ``"fail"`` disables conversion. The engine can still drop
            the hints with a diagnostic in best-effort mode. This field rejects ``null``.

    Raises:
        ValidationError: A field fails validation or the request contains an unknown key,
            including ``provider_params`` even when its value is ``null``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    language: str | None = Field(
        default=None, description="Per-request language (BCP-47 or 'auto')."
    )
    candidate_languages: list[str] | None = Field(
        default=None, description="Candidate languages (auto mode only)."
    )
    word_timestamps: WordTimestampGranularity | None = Field(
        default=None, description="Requested word-timestamp granularity."
    )
    diarization: DiarizationRequest | None = Field(
        default=None,
        description="Speaker-diarization request marker (presence = enable).",
    )
    prompt: str | None = Field(default=None, description="Free-text guidance prompt.")
    phrase_hints: list[str] | None = Field(default=None, description="Phrase-hint boost terms.")
    on_unsupported: Literal["fail", "degrade_to_prompt"] = Field(
        default="fail",
        description=(
            "Guidance degradation policy (opt-in one-way to prompt). This is a "
            "policy directive, not a capability-gated channel. 'fail' means do "
            "NOT degrade. The unsupported channel then follows the standard "
            "strict/best_effort gate: strict raises, best_effort drops with a "
            "diagnostic. 'fail' does NOT force the whole request to fail. "
            "'degrade_to_prompt' opts into the one-way rich->prompt fallback."
        ),
    )

    @field_validator("language")
    @classmethod
    def _validate_language(cls, value: str | None) -> str | None:
        """Reject a malformed language tag at construction (fail-fast).

        Args:
            value: The provided language tag, ``"auto"``, or ``None``.

        Returns:
            The validated value unchanged.

        Raises:
            ValueError: If the tag is malformed (see :func:`_validate_language_tag`).
        """
        return _validate_language_tag(value)

    @field_validator("candidate_languages")
    @classmethod
    def _validate_candidate_languages(cls, value: list[str] | None) -> list[str] | None:
        """Reject a malformed / ``"auto"`` candidate at construction (fail-fast).

        Mirrors :class:`RuntimeParams` so the wire view rejects a malformed or
        ``"auto"`` candidate with a **422** at request validation time, instead of
        carrying it silently into a session where it would only surface on a later
        ``auto``-mode request (see :func:`_validate_candidate_language_list`).

        Args:
            value: The provided candidate-language list, ``[]``, or ``None``.

        Returns:
            The validated value unchanged.

        Raises:
            ValueError: If any item is malformed or is the reserved ``"auto"``.
        """
        return _validate_candidate_language_list(value)

    @field_validator("phrase_hints")
    @classmethod
    def _validate_phrase_hints(cls, value: list[str] | None) -> list[str] | None:
        """Reject empty / whitespace-only phrase-hint terms at construction.

        Mirrors :class:`RuntimeParams` so a wire request carrying a blank term is
        rejected with a **422** (see :func:`_validate_phrase_hints_list`).

        Args:
            value: The provided phrase-hint list, ``[]``, or ``None``.

        Returns:
            The validated value unchanged.

        Raises:
            ValueError: If any term is empty or whitespace-only.
        """
        return _validate_phrase_hints_list(value)

    def to_runtime_params(self) -> RuntimeParams:
        """Convert a validated request to Python options.

        Returns:
            A new :class:`RuntimeParams` with the same portable values and
            ``provider_params=None``.
        """
        return RuntimeParams.model_validate(self.model_dump())


# D5 drift guard: the wire view is exactly the portable set, that is, RuntimeParams
# minus the discover-only ``provider_params`` escape hatch. Defining the two
# field sets independently risks them desyncing as the portable set evolves; this
# import-time invariant (and a drift test) makes such a desync a hard failure.
assert set(WireRuntimeParams.model_fields) == (
    set(RuntimeParams.model_fields) - {"provider_params"}
), "WireRuntimeParams desynced from the portable RuntimeParams field set"


__all__ = [
    "DIARIZE",
    "DiarizationRequest",
    "ProviderParams",
    "RuntimeParams",
    "WireRuntimeParams",
    "WordTimestampGranularity",
]
