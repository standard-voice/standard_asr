# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Identify a preset and describe the inputs it accepts.

Engine classes declare :class:`BaseProperties` before the application chooses a configuration. For
features that depend on the mode or the configuration, check the engine instance's capabilities.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from standard_asr.audio.input import InputKind
from standard_asr.contract.exceptions import EntrypointValidationError
from standard_asr.contract.identifiers import validate_engine_id, validate_model_name
from standard_asr.contract.language import AUTO, is_valid_bcp47, normalize_bcp47
from standard_asr.contract.protocol_version import parse_protocol_version


class SampleRateRange(BaseModel):
    """A continuous range of sample rates in Hz, including both ends.

    Use a range only if every integer rate between the limits works. Use a list for a device that
    accepts only specific rates.

    Attributes:
        min: Lowest accepted rate.
        max: Highest accepted rate. It can equal the minimum.

    Raises:
        ValidationError: A rate is zero or negative, the minimum exceeds the maximum or another
            field check fails.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    min: int = Field(..., gt=0, description="Lowest accepted sample rate in Hz (inclusive).")
    max: int = Field(..., gt=0, description="Highest accepted sample rate in Hz (inclusive).")

    @model_validator(mode="after")
    def _validate_order(self) -> SampleRateRange:
        """Require ``min <= max``.

        Returns:
            The validated range.

        Raises:
            ValueError: If ``min`` exceeds ``max``.
        """
        if self.min > self.max:
            raise ValueError(f"SampleRateRange min ({self.min}) must be <= max ({self.max}).")
        return self

    def contains(self, rate: int) -> bool:
        """Check one rate against both endpoints.

        Args:
            rate: Input rate in Hz.

        Returns:
            Whether the rate lies in the inclusive range.
        """
        return self.min <= rate <= self.max


#: List individual rates, give an inclusive range or accept any positive rate.
AcceptedSampleRates = list[int] | SampleRateRange | Literal["any"]


def sample_rate_accepted(accepted: AcceptedSampleRates, rate: int) -> bool:
    """Check membership in the declared set of sample rates.

    Args:
        accepted: The list of rates, :class:`SampleRateRange` or ``"any"``.
        rate: A positive sample rate in Hz. Validate this before calling.

    Returns:
        Whether the list or range includes the rate. With ``"any"`` the result is always true.
        This test ignores any separate ``required_input_sample_rate``.
    """
    if isinstance(accepted, SampleRateRange):
        return accepted.contains(rate)
    if isinstance(accepted, list):
        return rate in accepted
    return True  # "any"


def nearest_accepted_sample_rate(accepted: AcceptedSampleRates, source: int) -> int:
    """Find the closest rate in a list or range.

    When resampling, the runtime chooses the required rate first and the native rate second,
    even when another accepted rate is closer.

    Args:
        accepted: A nonempty list of rates or a :class:`SampleRateRange`.
        source: Original rate in Hz.

    Returns:
        The nearest list member, choosing the lower rate on a tie. For a range, return the source
        rate inside the range and the nearest endpoint outside it.

    Raises:
        ValueError: The declaration is ``"any"`` or the list is empty.
    """
    if isinstance(accepted, SampleRateRange):
        # Clamp into the range: the nearest reachable in-range point.
        return min(accepted.max, max(accepted.min, source))
    if isinstance(accepted, list):
        # Nearest member, preferring a non-upsampling rate on ties.
        return min(accepted, key=lambda rate: (abs(rate - source), rate > source))
    raise ValueError("nearest_accepted_sample_rate is undefined for 'any'.")


def _normalize_language_list(value: list[str], *, field: str, allow_auto: bool) -> list[str]:
    """Validate, canonicalize, and de-duplicate a declared language list.

    Shared by the ``selectable_languages`` and ``detectable_languages``
    validators. BCP-47 matching is case-insensitive, so the reserved ``auto``
    token MUST be recognized *after* normalization -- otherwise an upper-case
    ``"AUTO"`` would pass the literal pre-normalization guard, be canonicalized to
    ``"auto"`` by :func:`normalize_bcp47` (``"AUTO"`` validates as a 4-letter
    primary subtag), and land in the list despite the reserved-token ban
    (``auto`` MUST NOT appear in a candidate list, and ``detectable_languages``
    is the candidate-validation source). For the same
    reason duplicates are detected on the *canonical* form so case-only variants
    (``"en-US"`` / ``"EN-US"``) are caught; a duplicate is a declaration error and
    is rejected (mirroring ``wire_encodings``), naming the colliding original
    spellings so the author can find the copy-paste mistake. Order is preserved.

    Args:
        value: The raw declared tags.
        field: The field name, for error messages.
        allow_auto: Whether the canonical ``auto`` token is permitted (``True``
            for ``selectable_languages``, ``False`` for ``detectable_languages``).

    Returns:
        The canonical tags, order preserved, with ``auto`` kept verbatim when
        allowed.

    Raises:
        ValueError: If a tag is not valid BCP-47, if ``auto`` appears where it is
            not allowed, or if two tags collapse to the same canonical form.
    """
    normalized: list[str] = []
    # Map each canonical tag to the original spelling that first produced it, so a
    # collision message can show both conflicting inputs.
    seen: dict[str, str] = {}
    for tag in value:
        # Normalize FIRST, then test against the reserved token: a case variant of
        # "auto" must be recognized as the reserved token, not a BCP-47 tag.
        canonical = AUTO if tag == AUTO else (normalize_bcp47(tag) if is_valid_bcp47(tag) else None)
        if canonical is None:
            raise ValueError(f"Invalid BCP 47 language tag: {tag!r}")
        if canonical == AUTO and not allow_auto:
            raise ValueError(f"{field} must not contain 'auto'.")
        if canonical in seen:
            raise ValueError(
                f"{field} has a duplicate language: {tag!r} and {seen[canonical]!r} both "
                f"normalize to {canonical!r}."
            )
        seen[canonical] = tag
        normalized.append(canonical)
    return normalized


class BaseProperties(BaseModel):
    """Identify the preset and declare its audio requirements and language choices.

    Use the same model key as discovery. Validation checks the ID's spelling but preserves
    separators such as underscores. Supply the normalized ID yourself. The protocol version passes
    a syntax check here. Compatibility with the installed core is a separate check.

    Attributes:
        engine_id: Engine portion of the key, for example ``"my-engine"``.
        model_name: Case-sensitive preset name within that engine.
        protocol_version: Version the plugin implements, in ``MAJOR.MINOR.PATCH`` form.
        accepted_input: Nonempty set of audio representations the engine accepts.
        native_sample_rate: Model's own rate in Hz. It must be positive and accepted.
        accepted_sample_rates: Nonempty list of distinct positive integer rates, an inclusive
            :class:`SampleRateRange` or ``"any"``.
        required_input_sample_rate: Rate the engine requires even if the accepted set is wider. It
            must be a positive member of that set.
        max_file_size: Limit on file or encoded payload size in bytes.
        max_audio_duration: Duration limit in seconds. The engine checks this when the core passes
            encoded data through without decoding.
        wire_encodings: Nonempty list of streaming encodings. Names are trimmed and lowercased.
            ``None`` skips the encoding check alone.
        selectable_languages: Choices for the application. An empty list means the preset exposes
            no language setting. Include ``"auto"`` to offer detection.
        detectable_languages: Tags the engine can detect. Required when ``"auto"`` is selectable.
            The list cannot contain ``"auto"``.
        description: Display text. Declare support and restrictions in structured fields.

    Raises:
        ValidationError: A value fails the checks above or a key is unknown. Limits must be
            positive. Language tags must pass the syntax check. Each list of tags or encodings
            needs distinct, nonempty entries after normalization.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
        # Plugins declare properties as a subclass with class-level defaults (the
        # documented pattern in adapt-an-asr-system.md).
        # pydantic skips field validators on defaults unless this is set, which
        # would let every declaration-time check below be bypassed on that most
        # common path -- illegal engine_id, negative sample rates, or
        # un-normalized wire_encodings would flow through silently.
        validate_default=True,
        # `model_name` is a deliberate, central field of this protocol. Opt out of
        # pydantic's `model_` protected namespace so it does not warn (the warning
        # fires on older pydantic, for example, the lower-bounds lane's 2.5).
        protected_namespaces=(),
    )

    engine_id: str = Field(
        ...,
        description=(
            "Engine identifier. Validated here for surface syntax (lowercase "
            "alphanumerics plus '._-'); canonicalized to its PEP 503 routing "
            "identity at discovery."
        ),
    )
    model_name: str = Field(..., description="Model preset name within the engine.")
    protocol_version: str = Field(
        ..., description="Standard ASR protocol version supported by the engine."
    )

    # Audio I/O boundaries.
    accepted_input: set[InputKind] = Field(..., description="Audio shapes the engine accepts.")
    native_sample_rate: int = Field(..., gt=0, description="The model's native sample rate in Hz.")
    accepted_sample_rates: list[int] | SampleRateRange | Literal["any"] = Field(
        ...,
        description="Accepted input sample rates in Hz: a discrete list, a "
        "{min,max} range, or 'any'.",
    )
    required_input_sample_rate: int | None = Field(
        default=None,
        gt=0,
        description="Sample rate the wire protocol hard-requires, if any.",
    )
    max_file_size: int | None = Field(
        default=None, gt=0, description="Maximum file/payload size in bytes, if any."
    )
    max_audio_duration: float | None = Field(
        default=None, gt=0, description="Maximum audio duration in seconds, if any."
    )
    wire_encodings: list[str] | None = Field(
        default=None, description="Wire encodings supported for streaming, if any."
    )

    # Language identity.
    selectable_languages: list[str] = Field(
        default_factory=list,
        description="Languages the application may select (BCP-47 plus 'auto').",
    )
    detectable_languages: list[str] = Field(
        default_factory=list,
        description="Languages detectable in 'auto' mode.",
    )

    description: str | None = Field(
        default=None,
        description=(
            "Optional human-readable, display-only description. MUST NOT carry "
            "machine-readable negotiation/gating data (use Capabilities)."
        ),
    )

    @field_validator("accepted_input")
    @classmethod
    def _validate_accepted_input(cls, value: set[InputKind]) -> set[InputKind]:
        """Ensure the engine declares at least one accepted input shape.

        Args:
            value: The accepted input kinds.

        Returns:
            The validated set.

        Raises:
            ValueError: If empty.
        """
        if not value:
            raise ValueError("accepted_input must not be empty.")
        return value

    @field_validator("protocol_version")
    @classmethod
    def _validate_protocol_version(cls, value: str) -> str:
        """Require a canonical protocol version.

        Args:
            value: Declared protocol version.

        Returns:
            The validated version unchanged.

        Raises:
            ValueError: If the value is not canonical ``MAJOR.MINOR.PATCH``
                syntax.
        """
        parse_protocol_version(value)
        return value

    @field_validator("accepted_sample_rates")
    @classmethod
    def _validate_sample_rates(
        cls, value: list[int] | SampleRateRange | Literal["any"]
    ) -> list[int] | SampleRateRange | Literal["any"]:
        """Validate the accepted sample-rate declaration.

        Args:
            value: A list of positive rates, a :class:`SampleRateRange`, or
                ``"any"``.

        Returns:
            The validated value.

        Raises:
            ValueError: If a list is empty, holds non-positive entries, or holds
                a duplicate rate (a declaration error). A ``SampleRateRange`` and
                ``"any"`` self-validate / need no list checks.
        """
        if isinstance(value, SampleRateRange):
            # A range self-validates (min>0, max>0, min<=max) in its own model.
            return value
        if not isinstance(value, list):
            # Defensive: pydantic's union coercion has already rejected any
            # non-"any" string before this after-validator runs, so the inner
            # guard is unreachable via normal validation.
            if value != "any":  # pragma: no cover - unreachable post-coercion
                raise ValueError("accepted_sample_rates string value must be 'any'.")
            return value
        if not value:
            raise ValueError("accepted_sample_rates must not be empty (or use 'any').")
        if any(rate <= 0 for rate in value):
            raise ValueError("accepted_sample_rates entries must be positive.")
        # A repeated rate is a declaration error (a copy-paste slip), rejected
        # like the duplicate guards on wire_encodings and the language lists
        # -- same declaration-hygiene contract across the module.
        if len(set(value)) != len(value):
            raise ValueError(f"accepted_sample_rates has duplicate entries: {value}.")
        return value

    @field_validator("wire_encodings")
    @classmethod
    def _validate_wire_encodings(cls, value: list[str] | None) -> list[str] | None:
        """Validate and normalize the streaming wire-encoding allowlist.

        ``wire_encodings`` is the fail-closed gate that
        :meth:`~standard_asr.runtime.interface.EngineBase.ensure_stream_format_supported`
        checks at session establishment. ``None`` means "unconstrained"; a
        concrete list MUST therefore be usable:

        - An empty ``[]`` (distinct from ``None``) would reject every encoding,
          silently bricking streaming -- rejected here.
        - Entries are stripped and lowercased so a declared ``"PCM_S16LE"`` and a
          requested ``"pcm_s16le"`` do not falsely mismatch (encodings are
          case-insensitive identifiers).
        - Blank and duplicate entries are rejected as declaration errors.

        Args:
            value: The declared wire encodings, or ``None``.

        Returns:
            The normalized list, or ``None`` when unconstrained.

        Raises:
            ValueError: If the list is empty, or holds a blank or duplicate
                entry.
        """
        if value is None:
            return None
        if not value:
            raise ValueError(
                "wire_encodings must not be an empty list (use None for "
                "'unconstrained'; an empty list rejects every streaming encoding)."
            )
        normalized: list[str] = []
        for encoding in value:
            cleaned = encoding.strip().lower()
            if not cleaned:
                raise ValueError("wire_encodings entries must not be blank.")
            if cleaned in normalized:
                raise ValueError(f"wire_encodings has a duplicate entry: {cleaned!r}.")
            normalized.append(cleaned)
        return normalized

    @field_validator("selectable_languages")
    @classmethod
    def _validate_selectable(cls, value: list[str]) -> list[str]:
        """Validate and normalize selectable languages (BCP-47 plus 'auto').

        Args:
            value: Selectable language tags.

        Returns:
            Normalized list preserving the reserved ``auto`` token, with no
            (post-normalization) duplicates.

        Raises:
            ValueError: If any tag is invalid, or two entries collapse to the
                same tag after normalization (a declaration error).
        """
        return _normalize_language_list(value, field="selectable_languages", allow_auto=True)

    @field_validator("detectable_languages")
    @classmethod
    def _validate_detectable(cls, value: list[str]) -> list[str]:
        """Validate and normalize detectable languages (BCP-47 only).

        Args:
            value: Detectable language tags.

        Returns:
            Normalized list of tags with no (post-normalization) duplicates.

        Raises:
            ValueError: If any tag is invalid, is the reserved ``auto`` token, or
                two entries collapse to the same tag after normalization.
        """
        return _normalize_language_list(value, field="detectable_languages", allow_auto=False)

    @model_validator(mode="after")
    def _validate_auto_requires_detectable(self) -> BaseProperties:
        """Require ``detectable_languages`` when ``auto`` is selectable.

        Returns:
            The validated model.

        Raises:
            ValueError: If ``auto`` is selectable but no detectable languages
                are declared.
        """
        if AUTO in self.selectable_languages and not self.detectable_languages:
            raise ValueError("detectable_languages is required when 'auto' is selectable.")
        return self

    @model_validator(mode="after")
    def _validate_required_rate_reachable(self) -> BaseProperties:
        """Require ``required_input_sample_rate`` to be an accepted rate.

        The standard resamples wire/array input to ``required_input_sample_rate``
        when set (for example, ``required=24000`` with ``accepted=[24000]``). If a
        concrete ``accepted_sample_rates`` (a list OR a range) does not admit the
        required rate, the engine's own contract is contradictory (the resample
        target is unreachable), so this fails loudly at declaration time rather
        than at a session establishment far from the bug. ``"any"`` admits every
        rate and so skips the check.

        Returns:
            The validated model.

        Raises:
            ValueError: If a finite ``required_input_sample_rate`` is not admitted
                by a concrete ``accepted_sample_rates`` (list or range).
        """
        req = self.required_input_sample_rate
        rates = self.accepted_sample_rates
        if req is not None and rates != "any" and not sample_rate_accepted(rates, req):
            raise ValueError(
                f"accepted_sample_rates {rates!r} must include required_input_sample_rate={req} "
                f"(the standard resamples to the required rate)."
            )
        return self

    @model_validator(mode="after")
    def _validate_native_rate_reachable(self) -> BaseProperties:
        """Require ``native_sample_rate`` to be an accepted rate.

        An engine whose ``native_sample_rate`` is not admitted by a concrete
        ``accepted_sample_rates`` (list or range) is self-contradictory: an 8 kHz
        telephony model that declares ``native_sample_rate=8000`` but excludes
        8000 from ``accepted_sample_rates`` would have its own native input
        silently upsampled (for example, to 16 kHz), degrading quality. An
        8 kHz model is a distinct native model, not a low-rate variant. Mirror the
        ``required_input_sample_rate`` reachability invariant and fail loudly at
        declaration time. ``"any"`` accepts every rate and so skips the check.

        Returns:
            The validated model.

        Raises:
            ValueError: If ``native_sample_rate`` is not admitted by a concrete
                ``accepted_sample_rates`` (list or range).
        """
        native = self.native_sample_rate
        rates = self.accepted_sample_rates
        if rates != "any" and not sample_rate_accepted(rates, native):
            raise ValueError(
                f"accepted_sample_rates {rates!r} must include native_sample_rate={native} "
                f"(otherwise the engine's own native-rate input would be "
                "silently resampled; an 8 kHz telephony model is a distinct native "
                "model, not a low-rate variant)."
            )
        return self

    @field_validator("engine_id")
    @classmethod
    def _validate_engine_id_field(cls, value: str) -> str:
        """Validate the engine identifier.

        Args:
            value: Engine identifier string.

        Returns:
            Validated engine identifier.

        Raises:
            ValueError: If the engine identifier is invalid.
        """
        try:
            validate_engine_id(value)
        except EntrypointValidationError as exc:
            raise ValueError(str(exc)) from exc
        return value

    @field_validator("model_name")
    @classmethod
    def _validate_model_name_field(cls, value: str) -> str:
        """Validate the model name.

        Args:
            value: Model name string (may be empty for defaults).

        Returns:
            Validated model name.

        Raises:
            ValueError: If the model name is invalid.
        """
        try:
            validate_model_name(value)
        except EntrypointValidationError as exc:
            raise ValueError(str(exc)) from exc
        return value

    @property
    def has_language_axis(self) -> bool:
        """Whether the preset declares at least one selectable language."""
        return bool(self.selectable_languages)

    @property
    def supports_auto(self) -> bool:
        """Whether the application can select ``"auto"`` for language detection."""
        return AUTO in self.selectable_languages

    @property
    def accepts_any_sample_rate(self) -> bool:
        """Whether ``accepted_sample_rates`` is ``"any"``.

        A required input rate can still apply. Check ``required_input_sample_rate`` before sending
        audio.
        """
        return self.accepted_sample_rates == "any"

    @property
    def model_id(self) -> str:
        """Join the stored engine ID and preset name with ``/``, preserving their spelling."""
        return f"{self.engine_id}/{self.model_name}"


__all__ = [
    "BaseProperties",
    "SampleRateRange",
    "nearest_accepted_sample_rate",
    "sample_rate_accepted",
]
