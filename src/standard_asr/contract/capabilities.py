# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Find out which features a preset offers and which a request can use.

A class declares the widest set of features any configuration may offer. An instance can offer
fewer features or tighter limits. Check ``engine.supports(path)`` on the instance. When you have its
effective capability tree, use :meth:`Capabilities.can_request` to check whether the application
can ask for the feature.

Start a path with the mode, for example ``"batch.guidance.prompt"``. Three traits live at the root
and apply across modes. They describe incremental input, incremental output and resampling inside
the engine.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from standard_asr.contract._json_extra import JsonExtraModel

#: Units an engine can advertise for time-aligned text.
WordTimestampGranularityName = Literal["word", "segment", "char"]

#: The two inference modes. A feature available in one mode can be unavailable in the other.
ModeName = Literal["batch", "streaming"]

#: Mode values that count as "not supported" for nodes of the enum/mode shape.
_UNSUPPORTED_MODES = frozenset({"none", "unsupported"})

#: A requestable feature has a corresponding request field. A trait describes engine behavior,
#: such as whether it emits partials. Constraints give the limits on a request, such as the
#: number of phrase hints. A container has no role. An extension can declare one explicitly.
CapabilityRole = Literal["requestable", "trait", "constraints"]

#: Reserved prefix for experimental extension capabilities
#: (``x_<vendor>_<feature>``). An *extra* (non-field) key on a typed standard node
#: is a recognized capability only when it carries this prefix.
_EXTENSION_PREFIX = "x_"


def _is_extension_key(key: object) -> bool:
    """Return whether an extra key on a typed node is an ``x_*`` extension.

    Typed capability containers parse with ``extra="allow"`` so an unknown key
    (a future standard field, or a typo) does not fail validation -- forward
    compatibility ("tolerate unknown keys"). But only the reserved
    ``x_<vendor>_<feature>`` namespace is a real, queryable
    capability. Every other unknown key MUST be fail-closed when probed via
    :meth:`Capabilities.supports` / excluded from
    :meth:`Capabilities.iter_supported_paths`, so a typo'd path segment
    (for example, ``"word_timestmaps"``) never reads as a supported capability and
    weakens the gating contract. Serialization (:meth:`to_protocol_dict`) is
    separate and still round-trips every extra.

    Args:
        key: A model-extra key.

    Returns:
        ``True`` if ``key`` is a string in the ``x_`` extension namespace.
    """
    return isinstance(key, str) and key.startswith(_EXTENSION_PREFIX)


def _reject_separator_keys_on_node_surface(extras: Mapping[str, object]) -> None:
    """Reject a queryable-surface key that embeds the dot-path separator.

    The dot-path grammar is the protocol's ONE query surface:
    :meth:`Capabilities.supports`, ``iter_queryable_paths`` /
    ``iter_supported_paths``, ``covers`` and the compliance sweep all join
    and split node names on ``"."``. A node key containing the separator
    breaks that bijection both ways: the joined path can never resolve
    (``supports`` splits it into segments the tree does not have, so the
    sweep would fail a compliant plugin whose hand-written ``supports``
    honestly answers ``True`` for its own declared vendor capability), and
    two DISTINCT trees (``{"a.b": node}`` vs ``{"a": {"b": node}}``) join
    to the SAME path string, letting ``covers``'s set containment conflate
    them. A dotted key is legal JSON, so it is rejected HERE, loudly,
    naming the key -- never silently mis-resolved later.

    Only the node-traversal surface is constrained -- exactly the keys
    :func:`_children` / :func:`_get_child` walk: ``x_*`` extension keys and
    every key of a dict reachable by dict nesting from one. Dicts inside
    lists are field internals (never nodes), and non-extension extras are
    not queryable; their keys stay free, so value data keyed by a string such
    as ``"v1.2"`` remains representable outside the path space.

    Args:
        extras: A model's extra keys (values already key-vetted as exact
            ``str`` at every depth by ``require_json_string_keys``).

    Raises:
        ValueError: If a queryable-surface key contains ``"."``.
    """
    stack: list[tuple[str, object]] = [
        (key, value) for key, value in extras.items() if _is_extension_key(key)
    ]
    while stack:
        key, value = stack.pop()
        if "." in key:
            raise ValueError(
                f"capability key {key!r} contains '.', the dot-path separator: "
                "its path could never resolve via supports() and would collide "
                "with a genuinely nested spelling. Rename the key (for example, use "
                "'_'), or move dotted-name data into a list or scalar value, "
                "which is outside the queryable path space."
            )
        if isinstance(value, dict):
            stack.extend(cast("dict[str, object]", value).items())


def granularity_offers_all(granularities: Sequence[str]) -> bool:
    """Check whether a declaration leaves the choice of timestamp unit open.

    This convention applies to untyped extension dictionaries when comparing declarations. A
    supported :class:`WordTimestampsCapability` always lists its units. Use that list to check
    requests.

    Args:
        granularities: Units from the declaration being compared.

    Returns:
        Whether the sequence is empty, meaning that the declaration sets no limit.
    """
    return not granularities


class _JsonExtraModel(JsonExtraModel):
    """Apply capability dot-path rules to the shared JSON-extra base."""

    # ``to_protocol_dict()`` writes every field, defaults included, so the
    # serialization-mode JSON Schema can list every field as required and
    # show ``role`` as a required ``const``. A validation-mode schema leaves
    # a defaulted field optional. The schema covers fields only. The
    # ``supported`` key that ``to_protocol_dict()`` adds to every present
    # container and mode domain, and to every enum/mode node such as
    # ``FinalityCapability``, is not a field of any class, so the schema lacks it.
    # A complete schema of the capability endpoint is item 29 of the
    # roadmap (issue #27).
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    @classmethod
    def _validate_extra_keys(cls, extras: Mapping[str, object]) -> None:
        """Reject separators in queryable capability-extension keys.

        Args:
            extras: Unknown capability fields with validated string keys.

        Returns:
            None.
        """
        _reject_separator_keys_on_node_surface(extras)


class _CapabilityNode(_JsonExtraModel):
    """Base class for all capability nodes.

    A capability node may still carry children, as ``diarization`` carries
    ``always_on`` and ``constraints``. Subclasses MUST expose an
    ``is_supported`` boolean property derived from their shape
    (flag/bounded -> ``supported``; enum/mode -> ``mode``). Each concrete
    subclass also fixes ``role`` to ``requestable`` or ``trait`` with a
    single-value ``Literal`` and a default. That makes the wrong role a
    validation error, and it renders as a ``const`` in the generated schema.
    The shared :data:`CapabilityRole` type would accept a valid but wrong
    value, such as a trait node that declares ``requestable``.
    """

    # The shared type lets code that holds any node read ``node.role``.
    # Each subclass narrows it to one value. Pyright reports that narrowing
    # as an incompatible override, because it cannot see that the models are
    # frozen (``frozen=True`` in ``JsonExtraModel``) and so never reassigned.
    # Every narrowed ``role`` field therefore carries an ignore for that one
    # rule.
    role: CapabilityRole

    @property
    def is_supported(self) -> bool:  # pragma: no cover - overridden
        """Whether this capability is supported.

        Returns:
            ``True`` if the engine supports the capability.
        """
        raise NotImplementedError


class _FlagLikeNode(_CapabilityNode):
    """Base for the flag and bounded shapes: nodes that carry a ``supported`` bool."""

    supported: bool = False

    @property
    def is_supported(self) -> bool:
        """Read the node's ``supported`` flag."""
        return self.supported


def _mode_supported(mode: str) -> bool:
    """Derive ``is_supported`` for an enum/mode node from its ``mode``.

    Args:
        mode: The node's mode value.

    Returns:
        ``True`` unless ``mode`` is ``"none"`` or ``"unsupported"``.
    """
    return mode not in _UNSUPPORTED_MODES


# --------------------------------------------------------------------------- #
# Constraint submodels (machine-checkable bounds, live with their feature).
# --------------------------------------------------------------------------- #
class _ConstraintNode(_JsonExtraModel):
    """Base class for the constraint submodels; their ``role`` is ``constraints``.

    A constraint submodel holds the machine-checkable bounds of one
    requestable feature, such as the maximum number of phrase-hint terms. It
    is not a capability node: it has no ``supported``, and
    :meth:`Capabilities.supports` answers ``False`` for its path.
    :meth:`Capabilities.role_at` answers ``"constraints"`` for it.
    """

    role: Literal["constraints"] = "constraints"


class CandidateLanguagesConstraints(_ConstraintNode):
    """Limit the number of candidate languages for automatic detection.

    Attributes:
        role: Limits :attr:`RuntimeParams.candidate_languages` during detection.
        max: Positive maximum after normalization, removal of duplicates and filtering for
            detectable languages. Omit the entire constraints object for no declared limit.
    """

    max: int = Field(..., gt=0, description="Maximum number of candidate languages.")


class PromptConstraints(_ConstraintNode):
    """Limit prompt length, including any text added from phrase hints.

    Attributes:
        role: Applies to the prompt the engine receives, including any added hints.
        max_tokens: Positive upper bound on the runtime's estimate, or ``None`` for no declared
            limit. The runtime counts runs of non-whitespace text and adds units for characters in
            selected scripts. A long URL can count as one unit here but many tokens in the engine.
            Leave room below the engine's own limit.
    """

    max_tokens: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Maximum prompt tokens. Enforced by the standard against a "
            "conservative, script-aware approximation (whitespace words + "
            "space-less codepoints), not the engine's exact tokenizer."
        ),
    )


class PhraseHintsConstraints(_ConstraintNode):
    """Limit the number and size of terms supplied as phrase hints.

    Each limit is a positive integer when set. Omit a limit to leave it open.

    Attributes:
        role: Limits the list passed as :attr:`RuntimeParams.phrase_hints`.
        max_terms: Maximum number of entries in the list.
        max_chars_per_term: Maximum Unicode code points in one entry.
        max_words_per_term: Maximum words in one entry, splitting at whitespace.
    """

    max_terms: int | None = Field(default=None, gt=0, description="Maximum hint terms.")
    max_chars_per_term: int | None = Field(
        default=None, gt=0, description="Maximum characters per term."
    )
    max_words_per_term: int | None = Field(
        default=None, gt=0, description="Maximum words per term."
    )


class DiarizationConstraints(_ConstraintNode):
    """Describe how many speakers the engine can distinguish.

    Attributes:
        role: Describes the engine's limit. A caller cannot request a speaker count here.
        max_speakers: Positive maximum, if known. The standard request has no speaker count field.
    """

    max_speakers: int | None = Field(default=None, gt=0, description="Maximum speakers.")


# --------------------------------------------------------------------------- #
# Capability nodes.
# --------------------------------------------------------------------------- #
class TraitFlagCapability(_FlagLikeNode):
    """Describe behavior that the application can observe.

    Attributes:
        role: The engine controls this behavior. There is no matching request field.
        supported: Whether the behavior is possible, such as producing partial transcripts.
    """

    role: Literal["trait"] = "trait"  # pyright: ignore[reportIncompatibleVariableOverride]


class LanguageOverrideCapability(_FlagLikeNode):
    """Allow an application to choose a language for one request.

    Attributes:
        role: The request field is :attr:`RuntimeParams.language`.
        supported: Whether a request can override the configured language in this mode. The
            language must still be selectable.
    """

    role: Literal["requestable"] = "requestable"  # pyright: ignore[reportIncompatibleVariableOverride]


class CandidateLanguagesCapability(_FlagLikeNode):
    """Restrict automatic detection to a list of languages.

    Attributes:
        role: The request field is :attr:`RuntimeParams.candidate_languages`.
        supported: Whether the engine can use a candidate list in this mode. An unsupported list
            in automatic mode produces a diagnostic even with strict checking.
        constraints: Maximum list size, if limited.
    """

    role: Literal["requestable"] = "requestable"  # pyright: ignore[reportIncompatibleVariableOverride]
    constraints: CandidateLanguagesConstraints | None = None


class WordTimestampsCapability(_FlagLikeNode):
    """List the timing units a request can select.

    Attributes:
        role: The request field is :attr:`RuntimeParams.word_timestamps`.
        supported: Whether this mode accepts a ``word_timestamps`` option.
        granularities: Every supported unit, once each. The runtime checks membership directly. An
            unsupported node can leave the list empty.

    Raises:
        ValidationError: The list contains duplicates or unknown units, or the engine claims
            support without naming a unit.
    """

    role: Literal["requestable"] = "requestable"  # pyright: ignore[reportIncompatibleVariableOverride]
    granularities: list[WordTimestampGranularityName] = Field(
        default_factory=lambda: cast("list[WordTimestampGranularityName]", [])
    )

    @model_validator(mode="after")
    def _validate_granularities(self) -> WordTimestampsCapability:
        """Reject an unenumerated supported capability or duplicate granularities.

        Returns:
            The validated capability.

        Raises:
            ValueError: If ``supported`` is ``True`` but ``granularities`` is
                empty, or if ``granularities`` contains a duplicate.
        """
        if self.supported and not self.granularities:
            raise ValueError(
                "WordTimestampsCapability.granularities MUST be non-empty when supported=True "
                "(enumerate at least one of 'word'/'segment'/'char')."
            )
        # granularities is an enumerated SET of offered levels; a repeat is a
        # declaration error, rejected like the duplicate guards on the language
        # lists / accepted_sample_rates / wire_encodings.
        if len(set(self.granularities)) != len(self.granularities):
            raise ValueError(
                "WordTimestampsCapability.granularities has duplicate entries: "
                f"{self.granularities}."
            )
        return self


class PromptCapability(_FlagLikeNode):
    """Accept a text prompt to guide recognition.

    Attributes:
        role: The request field is :attr:`RuntimeParams.prompt`.
        supported: Whether this mode can use a prompt. The engine can still choose different
            words.
        constraints: Limit on prompt length, if any.
    """

    role: Literal["requestable"] = "requestable"  # pyright: ignore[reportIncompatibleVariableOverride]
    constraints: PromptConstraints = Field(default_factory=PromptConstraints)


class PhraseHintsCapability(_FlagLikeNode):
    """Accept a list of terms to favor during recognition.

    Attributes:
        role: The request field is :attr:`RuntimeParams.phrase_hints`.
        supported: Whether this mode can use hints directly. An application can separately allow
            conversion to a supported prompt.
        constraints: Limits on the list and each term.
    """

    role: Literal["requestable"] = "requestable"  # pyright: ignore[reportIncompatibleVariableOverride]
    constraints: PhraseHintsConstraints = Field(default_factory=PhraseHintsConstraints)


class DiarizationCapability(_FlagLikeNode):
    """Describe requested and automatic speaker labeling separately.

    If the engine can disable speaker labels, leave them off when the application makes no
    request. Set ``always_on.supported=True`` only when the engine cannot turn labeling off. In
    that case it can also honor an explicit request.

    Attributes:
        role: The request field is :attr:`RuntimeParams.diarization`.
        supported: Whether the application can request speaker labels.
        always_on: Whether the engine labels speakers even without a request.
        constraints: Maximum number of distinguishable speakers, if known.

    Raises:
        ValidationError: ``always_on`` claims support while ``supported`` is false.
    """

    role: Literal["requestable"] = "requestable"  # pyright: ignore[reportIncompatibleVariableOverride]
    always_on: TraitFlagCapability = Field(
        default_factory=TraitFlagCapability,
        description=(
            "Trait: whether diarization is architecturally "
            "non-disableable. When supported, speaker labels may appear even "
            "when diarization is not requested."
        ),
    )
    constraints: DiarizationConstraints = Field(default_factory=DiarizationConstraints)

    # As a TraitFlagCapability child, ``always_on`` participates in covers() by standard set
    # containment: a declared=false -> effective=true change is auto-rejected as
    # a widening, so no special _node_narrows branch is needed.

    @model_validator(mode="after")
    def _always_on_requires_supported(self) -> DiarizationCapability:
        """Reject the contradictory ``always_on`` supported + ``supported=False`` shape.

        An engine that cannot disable diarization necessarily supports it;
        declaring the pair is a declaration bug, made unrepresentable here so
        the two signals can never disagree.

        Returns:
            The validated capability.

        Raises:
            ValueError: If ``always_on`` is supported while ``supported`` is
                ``False``.
        """
        if self.always_on.is_supported and not self.supported:
            raise ValueError(
                "DiarizationCapability.always_on is declared supported while supported=False "
                "(an engine that cannot disable diarization necessarily supports it)."
            )
        return self


class ReconnectCapability(_CapabilityNode):
    """Describe what the engine can preserve across a reconnect.

    Attributes:
        role: The engine decides how to reconnect. A caller cannot select a mode.
        mode: ``"seamless"`` promises lossless resumption. ``"lossy"`` allows a gap.
            ``"unsupported"`` offers no reconnect. The engine handles any reconnect.
    """

    role: Literal["trait"] = "trait"  # pyright: ignore[reportIncompatibleVariableOverride]
    mode: Literal["seamless", "lossy", "unsupported"] = "unsupported"

    @property
    def is_supported(self) -> bool:
        """Whether the mode is ``"seamless"`` or ``"lossy"``."""
        return _mode_supported(self.mode)


class FinalityCapability(_CapabilityNode):
    """State how far a segment must progress before a successful end to the session.

    Attributes:
        role: The engine sets this guarantee for its output.
        mode: With ``"final"`` the engine may close segments but makes no promise to do so. With
            ``"closed"`` it must close every final segment still in the transcript before
            ``done``. Segments retired by ``supersede`` no longer count. A session that knows this
            promise reports ``finality_level_not_reached`` for a surviving final left open.
    """

    role: Literal["trait"] = "trait"  # pyright: ignore[reportIncompatibleVariableOverride]
    mode: Literal["final", "closed"] = "final"

    @property
    def is_supported(self) -> bool:
        """Always true for a declared level. Read ``mode`` to distinguish the guarantees."""
        return _mode_supported(self.mode)


class StreamTimestampsCapability(_CapabilityNode):
    """Identify the source of timing information for streaming results.

    Attributes:
        role: Describes how the engine obtains times. Callers request timing units
            separately through :attr:`RuntimeParams.word_timestamps`.
        mode: ``"native_frame_aligned"`` for timings aligned to the original frames,
            ``"post_align"`` for a subsequent alignment step, or ``"none"`` for no timings.
    """

    role: Literal["trait"] = "trait"  # pyright: ignore[reportIncompatibleVariableOverride]
    mode: Literal["native_frame_aligned", "post_align", "none"] = "none"

    @property
    def is_supported(self) -> bool:
        """Whether the engine supplies native or subsequently aligned timestamps."""
        return _mode_supported(self.mode)


# --------------------------------------------------------------------------- #
# Containers (they group nodes and are not capabilities themselves).
# --------------------------------------------------------------------------- #
class _Container(_JsonExtraModel):
    """Base for grouping containers; tolerant of unknown / ``x_*`` keys, except ``role``."""

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Refuse a container subclass that declares a ``role`` field.

        A container groups nodes and states no role (design D4 in
        ``docs/internal/feat_plan/capability-kinds.md``), so ``role_at()``
        answers ``None`` for its path. ``to_protocol_dict()``
        writes every declared field, so a ``role`` field on a subclass would
        publish a role that Python does not report.
        :meth:`_validate_extra_keys` cannot catch the field, because it sees
        only keys that no field declares. This check runs when the class is
        defined, so it catches the field even when it has a default and no
        input ever passes it. Pydantic calls this hook once ``model_fields``
        is complete; ``__init_subclass__`` runs before the fields exist.

        Args:
            kwargs: Keyword arguments from the class definition that
                pydantic does not use itself.

        Raises:
            TypeError: If the subclass declares a ``role`` field.
        """
        super().__pydantic_init_subclass__(**kwargs)
        if "role" in cls.model_fields:
            raise TypeError(
                f"{cls.__name__} declares a 'role' field, but a container groups nodes "
                "and states no role; only a capability node or a constraints "
                "submodel carries role. Remove the field."
            )

    @classmethod
    def _validate_extra_keys(cls, extras: Mapping[str, object]) -> None:
        """Reject an extra ``role`` key on a container, then apply the node-surface rules.

        A container groups nodes and states no role (design D4). This check
        sees only the extras of the input, the keys that no field of the
        class declares. An extra ``role`` would be published by
        ``to_protocol_dict()`` while ``role_at()`` answers ``None`` for the
        same path, so it is rejected at construction. A ``role`` field that
        a subclass declares is not an extra:
        :meth:`__pydantic_init_subclass__` refuses that class when it is
        defined.

        Args:
            extras: Unknown capability fields with validated string keys.

        Raises:
            ValueError: If ``extras`` carries a ``role`` key.
        """
        if "role" in extras:
            raise ValueError(
                f"{cls.__name__} carries a 'role' key, but a container groups nodes "
                "and states no role; only a capability node or a constraints "
                "submodel carries role. Remove the key."
            )
        super()._validate_extra_keys(extras)


class LanguageCapabilities(_Container):
    """Group language choices for one mode.

    Attributes:
        runtime_override: Whether a request can override the configured language.
        candidate_languages: Whether automatic detection can use a list of candidates, and how
            many.
    """

    runtime_override: LanguageOverrideCapability = Field(default_factory=LanguageOverrideCapability)
    candidate_languages: CandidateLanguagesCapability = Field(
        default_factory=CandidateLanguagesCapability
    )


class GuidanceCapabilities(_Container):
    """Describe the two ways to help the engine recognize particular words.

    Attributes:
        prompt: Support and limits for a text prompt.
        phrase_hints: Support and limits for individual terms.
    """

    prompt: PromptCapability = Field(default_factory=PromptCapability)
    phrase_hints: PhraseHintsCapability = Field(default_factory=PhraseHintsCapability)


class StreamingGuidanceCapabilities(GuidanceCapabilities):
    """Describe how a streaming engine uses guidance during a session.

    Attributes:
        prompt: Support and limits for a text prompt.
        phrase_hints: Support and limits for individual terms.
        mutable_mid_stream: Whether the engine can accept new guidance after the session starts.
            The standard session interface defines no method to send an update.
    """

    mutable_mid_stream: TraitFlagCapability = Field(default_factory=TraitFlagCapability)


class BatchCapabilities(_Container):
    """Group features available when transcribing a recording.

    Attributes:
        language: Language overrides and restrictions on detection.
        word_timestamps: Timing units a caller can request.
        guidance: Prompt and phrase hint support.
        diarization: Speaker labels on request or throughout inference.
    """

    language: LanguageCapabilities = Field(default_factory=LanguageCapabilities)
    word_timestamps: WordTimestampsCapability = Field(default_factory=WordTimestampsCapability)
    guidance: GuidanceCapabilities = Field(default_factory=GuidanceCapabilities)
    diarization: DiarizationCapability = Field(default_factory=DiarizationCapability)


class StreamingCapabilities(_Container):
    """Group features and event guarantees for a streaming session.

    Check ``streaming_input`` and ``streaming_output`` on :class:`Capabilities` before choosing
    how to supply audio. The presence of this group alone cannot answer that question.

    Attributes:
        language: Language selection for the session.
        word_timestamps: Timing units a caller can request.
        diarization: Speaker labels on request or throughout inference.
        guidance: Support for prompts, phrase hints and any later updates. The model converts a
            :class:`GuidanceCapabilities` value to :class:`StreamingGuidanceCapabilities`.
        emits_partials: Whether a segment can have a provisional transcript.
        re_segments: Whether ``supersede`` can retire and replace segments.
        partial_stability: Whether a partial can include nonempty stable text.
        reconnect: Availability and possible loss of audio on reconnect.
        finality_level: Promise about closing final segments before ``done``.
        timestamps: Source of timing information in this mode.
    """

    language: LanguageCapabilities = Field(default_factory=LanguageCapabilities)
    word_timestamps: WordTimestampsCapability = Field(default_factory=WordTimestampsCapability)
    diarization: DiarizationCapability = Field(default_factory=DiarizationCapability)
    # Typed as the base GuidanceCapabilities so an engine that declares a plain
    # GuidanceCapabilities still validates (backward tolerance), but ``_coerce_streaming_
    # guidance`` below normalizes every provided value to the StreamingGuidanceCapabilities
    # subtype so the queryable ``mutable_mid_stream`` flag is a real typed node on
    # EVERY construction path (default, typed instance, plain-base instance, and
    # dict / model_validate / JSON input). Without that, a value supplied as a dict or a
    # plain GuidanceCapabilities would land the flag in ``model_extra``, vanishing from
    # supports()/covers() while still advertised by to_protocol_dict() -- a two-layer
    # desync and a covers() declared=false -> effective=true
    # widening bypass.
    guidance: GuidanceCapabilities = Field(default_factory=StreamingGuidanceCapabilities)
    emits_partials: TraitFlagCapability = Field(default_factory=TraitFlagCapability)
    re_segments: TraitFlagCapability = Field(default_factory=TraitFlagCapability)
    partial_stability: TraitFlagCapability = Field(default_factory=TraitFlagCapability)
    reconnect: ReconnectCapability = Field(default_factory=ReconnectCapability)
    finality_level: FinalityCapability = Field(default_factory=FinalityCapability)
    timestamps: StreamTimestampsCapability = Field(default_factory=StreamTimestampsCapability)

    @field_validator("guidance", mode="before")
    @classmethod
    def _coerce_streaming_guidance(cls, value: object) -> object:
        """Normalize the streaming guidance node to :class:`StreamingGuidanceCapabilities`.

        The field is annotated as the base :class:`GuidanceCapabilities` for backward
        tolerance, but the runtime node MUST be the streaming subtype on every
        construction path so that ``mutable_mid_stream`` is a real typed field
        rather than an invisible ``model_extra``. Without this, a value supplied
        as a dict (the ``model_validate`` path, which JSON input takes) or as a
        plain :class:`GuidanceCapabilities` instance would be coerced to the base type and
        the flag would vanish from ``supports()`` / ``covers()`` while still being
        advertised by ``to_protocol_dict()`` -- a two-layer desync
        and a ``covers()`` ``declared=false -> effective=true`` widening bypass.

        Args:
            value: The raw guidance input (subtype instance, base instance, dict,
                or anything else).

        Returns:
            A :class:`StreamingGuidanceCapabilities` for any recognized input -- a plain
            :class:`GuidanceCapabilities` is re-homed via its dump so its fields and
            ``x_*`` extras are preserved and ``mutable_mid_stream`` defaults to
            fail-closed. Any other value is returned unchanged for pydantic to
            validate (and reject) natively.
        """
        if isinstance(value, StreamingGuidanceCapabilities):
            return value
        if isinstance(value, GuidanceCapabilities):
            return StreamingGuidanceCapabilities.model_validate(value.model_dump())
        if isinstance(value, dict):
            return StreamingGuidanceCapabilities.model_validate(value)
        return value


class Capabilities(_Container):
    """Features, limits and guarantees for a preset or an engine instance.

    A present mode such as ``batch`` has its own group of standard nodes. For example,
    ``Capabilities(batch=BatchCapabilities())`` supports batch transcription. It makes no promise
    to return word timestamps.

    Use ``x_<vendor>_<feature>`` for an experimental capability. Unknown fields must contain JSON
    values with string keys. Only names starting with ``x_`` make unknown fields queryable. Do not
    put dots in keys on a queryable path.

    Attributes:
        batch: Features available for recordings. Omit if the engine cannot process recordings in
            batch mode.
        streaming: Features available for sessions. Required for incremental input or output.
        streaming_input: Whether a session can accept audio one chunk at a time.
        streaming_output: Whether the engine can return events while processing audio.
        self_resamples: Whether the engine can resample internally. A required input rate still
            applies.

    Raises:
        ValidationError: A streaming flag claims support without a streaming group, a node is
            invalid, an extra value violates the JSON rules or a container declares a role.
    """

    batch: BatchCapabilities | None = None
    streaming: StreamingCapabilities | None = None
    streaming_input: TraitFlagCapability = Field(default_factory=TraitFlagCapability)
    streaming_output: TraitFlagCapability = Field(default_factory=TraitFlagCapability)
    self_resamples: TraitFlagCapability = Field(default_factory=TraitFlagCapability)

    @model_validator(mode="after")
    def _require_streaming_domain_for_streaming_flags(self) -> Capabilities:
        """Reject a supported streaming axis flag without a ``streaming`` domain.

        An omitted ``streaming`` domain means streaming is unsupported
        (fail-closed), so declaring ``streaming_input`` / ``streaming_output``
        as supported alongside it is self-contradictory: the flags advertise a
        transport axis for a mode the tree says does not exist (streaming input
        without a streaming-events domain is equally meaningless). Making the
        combination unrepresentable keeps the two signals from disagreeing.

        Returns:
            The validated capability tree.

        Raises:
            ValueError: If ``streaming_input`` or ``streaming_output`` is
                supported while ``streaming`` is ``None``.
        """
        if self.streaming is None:
            contradictory = [
                name
                for name, flag in (
                    ("streaming_input", self.streaming_input),
                    ("streaming_output", self.streaming_output),
                )
                if flag.is_supported
            ]
            if contradictory:
                raise ValueError(
                    f"{' and '.join(contradictory)} declared supported, but the "
                    "'streaming' capabilities domain is omitted -- an omitted domain "
                    "means streaming is unsupported (fail-closed), so the declaration "
                    "is self-contradictory. Declare streaming=StreamingCapabilities(...) "
                    "or drop the flag(s)."
                )
        return self

    def supports(self, dot_path: str) -> bool:
        """Check whether a path exists and the feature is available.

        Use ``"batch.diarization"`` to check for speaker labels. The group ``"batch"`` alone says
        nothing about speaker labels. A trait such as ``"streaming.emits_partials"`` can be
        supported even though the application cannot request it.

        Args:
            dot_path: Case-sensitive path from the root, without a leading dot or a final
                ``.supported``.

        Returns:
            True for a supported capability or a present standard group. Missing paths, scalar
            fields, constraints and disabled features return false. In extension dictionaries an
            explicit ``supported`` must be the boolean true. Otherwise a string ``mode`` enables
            support unless it is ``"none"`` or ``"unsupported"``.
        """
        node: object = self
        for part in dot_path.split("."):
            node = _get_child(node, part)
            if node is None:
                return False
        return _derive_supported(node)

    def role_at(self, dot_path: str) -> CapabilityRole | None:
        """Look up the purpose of a path, regardless of support.

        Args:
            dot_path: Case-sensitive path such as ``"batch.guidance.prompt"``.

        Returns:
            ``"requestable"`` for a request option, ``"trait"`` for engine behavior or
            ``"constraints"`` for limits. A group, a scalar or a missing path has no role and
            returns ``None``. An extension needs a recognized role and either ``supported`` or
            ``mode``.
        """
        return _derive_role(self._resolve(dot_path))

    def can_request(self, dot_path: str) -> bool:
        """Check whether a caller can ask for a supported feature.

        Args:
            dot_path: Path to the feature, such as ``"batch.word_timestamps"``.

        Returns:
            Whether the path is both supported and requestable. Check any limits and allowed units
            before choosing a value. An experimental request still needs engine-specific
            parameters.
        """
        node = self._resolve(dot_path)
        return _derive_supported(node) and _derive_role(node) == "requestable"

    def node_at(self, dot_path: str) -> _CapabilityNode | None:
        """Get the typed node to inspect a feature's limits or mode.

        Args:
            dot_path: Path to a standard capability, such as ``"streaming.reconnect"``.

        Returns:
            The node, even when disabled. Groups, constraints, extension dictionaries, scalars and
            absent paths return ``None``. Read ``constraints`` on the parent node when available.
        """
        node = self._resolve(dot_path)
        return node if isinstance(node, _CapabilityNode) else None

    def iter_supported_paths(self) -> Iterator[str]:
        """List the supported paths, including standard groups.

        The iterator skips a disabled standard node and its children. It descends into extension
        dictionaries even when the dictionary itself has no support flag.

        Yields:
            Paths suitable for :meth:`supports`. Use :meth:`can_request` to select request
            options.
        """
        yield from _iter_paths(self, prefix="")

    def iter_queryable_paths(self) -> Iterator[str]:
        """Visit object paths even when the corresponding features are disabled.

        Yields:
            Paths to standard groups, nodes, constraints and queryable extension dictionaries.
            Absent objects, scalar fields and list items have no entries. Use :meth:`role_at` to
            classify a path.
        """
        yield from _iter_node_paths(self, prefix="")

    def covers(self, other: Capabilities) -> bool:
        """Check whether a configured engine stays within its declaration.

        Call ``declared.covers(effective)`` in that order. The instance can turn a feature off,
        offer fewer timestamp units, lower limits or weaken a guarantee. For example, a preset
        that offers lossless reconnects can report lossy reconnects with one configuration.

        The comparison uses the supported paths and standard limits. It cannot check arbitrary
        extension rules. In particular, an extension's empty effective list of units can pass even
        when the declared list was finite. A supported extension under a disabled standard node
        can also escape this comparison.

        Args:
            other: Effective capabilities to compare with this tree.

        Returns:
            False for added support, changed roles on shared paths or a detected increase in a
            limit, choice of units or mode guarantee. Otherwise true.
        """
        mine = set(self.iter_supported_paths())
        for path in other.iter_supported_paths():
            if path not in mine:
                return False
        # A node's role is data (design D3 in
        # docs/internal/feat_plan/capability-kinds.md), and it does not depend on
        # support, so the role of every node both trees hold must agree,
        # supported or not: a change in either direction changes what
        # role_at() and can_request() answer, and neither direction narrows.
        # A path the effective tree omits is a narrowing the loop above
        # already allowed, so only shared paths are compared.
        for path in other.iter_queryable_paths():
            effective_node = other._resolve(path)
            declared_node = self._resolve(path)
            if declared_node is None:
                continue
            if _derive_role(declared_node) != _derive_role(effective_node):
                return False
        # Where both support a node, the effective node must not be looser.
        for path in other.iter_supported_paths():
            declared_node = self._resolve(path)
            effective_node = other._resolve(path)
            if declared_node is None or effective_node is None:  # pragma: no cover
                # Defensive: set-containment above guarantees every `other` path
                # also resolves here, so neither side resolves to None in
                # practice. Kept as a guard against a future traversal change.
                continue
            if not _node_narrows(declared_node, effective_node):
                return False
        return True

    def to_protocol_dict(self) -> dict[str, Any]:
        """Build the capabilities document that clients read over HTTP.

        Use this method to include calculated support for groups and mode choices. A Pydantic dump
        alone can omit those values. Keep extra ``supported`` keys off the root and constraint
        objects. The serializer can preserve them there even though the protocol gives them no
        meaning.

        Returns:
            A nested dictionary with missing modes set to ``None``, support and roles on standard
            capability nodes, and limits under ``constraints``. Unknown JSON fields survive.
            Extension dictionaries with ``supported`` or ``mode`` get a boolean ``supported``
            value.
        """
        return cast("dict[str, Any]", _to_canonical(self, inject_supported=False))

    def _resolve(self, dot_path: str) -> object:
        """Resolve a dot-path to its node object (not its ``supported`` bool).

        Args:
            dot_path: Dotted capability path.

        Returns:
            The resolved node, or ``None`` if any segment is absent.
        """
        node: object = self
        for part in dot_path.split("."):
            node = _get_child(node, part)
            if node is None:
                return None
        return node


def _get_child(node: object, part: str) -> object:
    """Resolve a single path segment on a model or dict node.

    Args:
        node: A pydantic model or dict to descend into.
        part: The path segment.

    Returns:
        The child node, or ``None`` if absent.
    """
    if isinstance(node, BaseModel):
        if part in type(node).model_fields:
            return getattr(node, part)
        # An extra key on a typed node resolves only inside the ``x_*`` extension
        # namespace. A non-extension unknown segment (for example, a typo of
        # a real field) is fail-closed -- treated as absent -- so it never reads
        # as a supported capability. Keys *inside* a raw ``x_*`` subtree (the dict
        # branch below) are the vendor's own and are not filtered.
        if not _is_extension_key(part):
            return None
        extra: dict[str, Any] = node.model_extra or {}
        return extra.get(part)
    if isinstance(node, dict):
        return cast("dict[str, object]", node).get(part)
    return None


def _derive_supported(node: object) -> bool:
    """Derive the ``is_supported`` boolean for a resolved node.

    Args:
        node: A capability node, container, or raw dict/value.

    Returns:
        ``True`` if the node represents a supported capability or a present
        container.
    """
    if isinstance(node, _CapabilityNode):
        return node.is_supported
    if isinstance(node, _Container):
        # A present container (mode domain or grouping) counts as supported.
        return True
    if isinstance(node, BaseModel):
        # A non-capability BaseModel (a `constraints` submodel) is NOT a
        # capability node: `supports("<feature>.constraints")` must
        # be fail-CLOSED, never report the feature as supported via its limits.
        return False
    if isinstance(node, dict):
        mapping = cast("dict[str, object]", node)
        # An explicit `supported` is the authoritative flag for the flag and
        # bounded shapes and is read as a STRICT boolean: only a real ``True`` counts
        # as supported. A non-bool (for example, the STRING "false", truthy in Python, or
        # a number) is a malformed declaration and is fail-closed to ``False`` --
        # never silently promoted to supported. An explicit `supported` is also
        # checked BEFORE `mode`: a `mode` sub-key on the same node MUST NOT raise
        # an explicit ``supported: false`` back to true (fail-closed).
        if "supported" in mapping:
            return mapping["supported"] is True
        if "mode" in mapping:
            mode = mapping["mode"]
            # A `mode` value MUST be a string mode token. A non-string (bool,
            # number, None, and so on) is a malformed declaration and is fail-CLOSED to
            # ``False`` -- never silently promoted to supported --
            # mirroring the strict-boolean reading of `supported` above. Without
            # the ``isinstance`` guard, ``True``/``1`` would pass ``not in`` (a
            # frozenset of strings) and be wrongly reported as supported.
            return isinstance(mode, str) and mode not in _UNSUPPORTED_MODES
        # A raw dict with neither `supported` nor `mode` is NOT a
        # capability node -- it is non-capability data (a bare `constraints` dict
        # like {"max": 5}, a structural grouping, or a malformed vendor node that
        # forgot its flag). Probing it is fail-CLOSED (``False``), the same stance
        # taken for a typed `constraints` submodel above and the same predicate
        # `_to_canonical` uses (it injects `supported` only when `mode`/`supported`
        # is present). Previously this returned ``True`` ("present container
        # dict"), so `supports("batch.x_thing")` read ``True`` while
        # `to_protocol_dict()` emitted no `supported` key for the same node -- the
        # two layers disagreed (violating the two-layer isomorphism) and a
        # flag-less malformed x_* node read as supported. A vendor
        # that wants a queryable x_* node MUST mark it `supported`/`mode`
        # explicitly (x_* gating rules are the same as standard).
        return False
    return False


def _derive_role(node: object) -> CapabilityRole | None:
    """Derive the role of a resolved node, or ``None`` when it states none.

    Args:
        node: A capability node, constraint submodel, container, raw dict,
            or ``None``.

    Returns:
        The node's role, or ``None``. A typed node answers the value its
        class fixes.
        A raw dict answers its ``role`` key only when the dict is a
        capability node (it carries ``supported`` or ``mode``) and the key
        holds exactly one of the three values. A bare grouping dict and any
        other value answer ``None``, so a vendor node never reads as
        requestable by accident.
    """
    if isinstance(node, (_CapabilityNode, _ConstraintNode)):
        return node.role
    if isinstance(node, dict):
        mapping = cast("dict[str, object]", node)
        # Only a capability node states a role: a dict is one exactly when it carries
        # ``supported`` or ``mode``, the same predicate _derive_supported and
        # _to_canonical use. A bare grouping dict groups nodes and states
        # nothing, whatever keys it carries.
        if "supported" not in mapping and "mode" not in mapping:
            return None
        role = mapping.get("role")
        if role in ("requestable", "trait", "constraints"):
            return role
    return None


def _to_canonical(node: object, *, inject_supported: bool) -> Any:
    """Recursively convert a capability tree, or part of one, to its JSON-ready form.

    Mirrors ``model_dump(mode="json")`` but injects a derived ``supported``
    boolean at every capability node (``_CapabilityNode``) and present container
    (``_Container``). Constraint submodels are not capabilities and get no
    ``supported`` key. See :meth:`Capabilities.to_protocol_dict`.

    Args:
        node: A model, container, list, dict, or scalar to convert.
        inject_supported: Whether to add ``supported`` to this node if it is a
            capability node or container (``False`` only for the root).

    Returns:
        A JSON-serializable representation of ``node``.
    """
    if isinstance(node, BaseModel):
        out: dict[str, Any] = {}
        for name in type(node).model_fields:
            out[name] = _to_canonical(getattr(node, name), inject_supported=True)
        for key, value in (node.model_extra or {}).items():
            out[key] = _to_canonical(value, inject_supported=True)
        if inject_supported and isinstance(node, (_CapabilityNode, _Container)):
            out["supported"] = _derive_supported(node)
        return out
    if isinstance(node, list):
        return [_to_canonical(item, inject_supported=True) for item in cast("list[object]", node)]
    if isinstance(node, dict):
        mapping = cast("dict[str, object]", node)
        out_dict: dict[str, Any] = {
            key: _to_canonical(value, inject_supported=True) for key, value in mapping.items()
        }
        # A JSON-sourced x_* capability lands here as a raw dict (not a
        # typed _CapabilityNode). Inject the derived `supported` so cross-language
        # clients get the same uniform probe the typed path provides.
        # A dict is a capability node iff it carries `mode` or `supported`; a bare
        # `constraints` dict (for example, {"max": 5}) has neither and is left untouched.
        if inject_supported and ("mode" in mapping or "supported" in mapping):
            out_dict["supported"] = _derive_supported(mapping)
        return out_dict
    return node


def _iter_paths(node: object, prefix: str) -> Iterator[str]:
    """Recursively yield supported dot-paths under ``node``.

    A *typed* node's children are only descended into when the node itself is
    supported, so nothing under an *unsupported* feature, such as an ``x_*``
    extra on it, joins the set used for the ``effective ⊆ declared``
    comparison. Its ``constraints`` submodel would add no path either way:
    :func:`_derive_supported` answers ``False`` for it.

    A *raw dict* child is descended into unconditionally: a
    JSON-sourced ``x_*`` subtree has no always-present inert submodels, and
    :meth:`to_protocol_dict` likewise recurses into every dict child, so matching
    that descent keeps the in-process query and the capability JSON document
    isomorphic -- a nested explicit capability (``{"supported": true}``) under
    a bare grouping dict (which itself is *not* a capability, so its own path
    is not yielded) stays discoverable on both layers. A bare ``constraints``
    dict is reached this way too, but contributes no path because every key
    under it is non-capability data (``_derive_supported`` is fail-closed for
    it).

    Args:
        node: A pydantic model or dict to walk.
        prefix: The accumulated dot-path prefix.

    Yields:
        Supported dot-paths.
    """
    for name, child in _children(node):
        if child is None:
            continue
        path = f"{prefix}.{name}" if prefix else name
        supported = _derive_supported(child)
        if supported:
            yield path
        # Descend into a supported typed node, OR into any dict child (whose own
        # support is irrelevant to whether it *contains* supported capabilities --
        # mirroring to_protocol_dict's unconditional dict recursion). An unsupported
        # typed node is not descended, so nothing under it counts as supported.
        descend = supported or isinstance(child, dict)
        if descend:
            # `child` stays a plain object here (the dict-narrowing above is only a
            # descent predicate); _iter_paths re-dispatches on its runtime type.
            yield from _iter_paths(cast("object", child), path)


def _iter_node_paths(node: object, prefix: str) -> Iterator[str]:
    """Recursively yield every node path under ``node``, supported or not.

    A node is any :class:`~pydantic.BaseModel` or dict child reachable through
    :func:`_children` (which applies the ``x_*`` gate to model extras) --
    the same object set :meth:`Capabilities.to_protocol_dict` renders
    as JSON objects. Scalars and lists are field internals, ``None`` children
    are absent domains; neither is a node.

    Args:
        node: A pydantic model or dict to walk.
        prefix: The accumulated dot-path prefix.

    Yields:
        Every node dot-path, in traversal order.
    """
    for name, child in _children(node):
        if not isinstance(child, (BaseModel, dict)):
            continue
        path = f"{prefix}.{name}" if prefix else name
        yield path
        yield from _iter_node_paths(cast("object", child), path)


def _children(node: object) -> list[tuple[str, object]]:
    """Return ``(name, child)`` pairs for a model or dict node.

    Args:
        node: A pydantic model or dict.

    Returns:
        A list of named children (declared fields plus extras).
    """
    if isinstance(node, BaseModel):
        items: list[tuple[str, object]] = [
            (name, getattr(node, name)) for name in type(node).model_fields
        ]
        extra: dict[str, Any] = node.model_extra or {}
        # Only ``x_*`` extension extras are queryable capabilities;
        # other unknown keys (forward-compat tolerated on parse, or a typo) MUST
        # NOT pollute the supported-path set used by the ``effective ⊆ declared``
        # comparison. Mirror the same gate as :func:`_get_child`.
        items.extend((key, value) for key, value in extra.items() if _is_extension_key(key))
        return items
    if isinstance(node, dict):
        return list(cast("dict[str, object]", node).items())
    return []


#: Constraint fields whose semantics are an *upper bound* (effective ≤ declared).
#: REGISTRY-DRIFT INVARIANT: this hand-maintained set MUST list every
#: upper-bound (``gt``-constrained ``int``) field across all ``*Constraints``
#: submodels. A new ``max_*`` field that is added but not registered here would
#: make :func:`_node_narrows` SILENTLY stop rejecting a widening of it -- a
#: fail-open the compliance suite would then miss (adding new constraint fields
#: is an expected evolution path). The guard
#: ``test_max_constraint_fields_registry_covers_every_bounded_field`` walks the
#: submodels and fails if any bounded field is unregistered (or stale).
_MAX_CONSTRAINT_FIELDS = frozenset(
    {"max", "max_tokens", "max_terms", "max_chars_per_term", "max_words_per_term", "max_speakers"}
)

#: enum/mode reductions: declared mode -> the set of modes that are no looser.
#: A mapping value is the set of effective modes accepted for that declared mode
#: (always includes the declared mode itself plus any strictly weaker mode).
#:
#: GLOBAL-TOKEN INVARIANT: reductions are keyed by the *bare* token,
#: not by node type, so this is sound ONLY while the standard enum/mode families
#: have **disjoint** token sets (they do today). A future enum node that reuses an
#: existing token (for example, ``none`` / ``final``) with a *different* strength order
#: would silently inherit the order below. A new standard enum node therefore MUST
#: NOT reuse an existing token with a different order; the guard
#: ``test_mode_reduction_tokens_are_globally_unique_per_enum_family`` enforces
#: token disjointness and that this map stays in lockstep with the declared enum
#: tokens. (``x_*`` experimental enum nodes that reuse a token are vendor risk and
#: are out of scope; an unknown token is fail-closed in :func:`_node_narrows`.)
_MODE_REDUCTIONS: dict[str, frozenset[str]] = {
    # reconnect: seamless is strongest; lossy is weaker; unsupported is off.
    "seamless": frozenset({"seamless", "lossy", "unsupported"}),
    "lossy": frozenset({"lossy", "unsupported"}),
    "unsupported": frozenset({"unsupported"}),
    # timestamps: native_frame_aligned strongest; post_align weaker; none off.
    "native_frame_aligned": frozenset({"native_frame_aligned", "post_align", "none"}),
    "post_align": frozenset({"post_align", "none"}),
    "none": frozenset({"none"}),
    # finality_level: closed is the stronger guarantee; final is weaker.
    "closed": frozenset({"closed", "final"}),
    "final": frozenset({"final"}),
}


def _node_narrows(declared: object, effective: object) -> bool:
    """Return whether ``effective`` is no looser than ``declared`` for one node.

    Implements the per-node half of the ``effective ⊆ declared`` invariant for
    bounded (``constraints``) and enum/mode nodes. Flag-only nodes always pass
    (set containment already covered them).

    Args:
        declared: The declared node (or sub-value).
        effective: The corresponding effective node (or sub-value).

    Returns:
        ``True`` if ``effective`` does not widen ``declared``.
    """
    # enum/mode nodes: the effective mode must be a reduction of the declared.
    declared_mode = _read_attr(declared, "mode")
    effective_mode = _read_attr(effective, "mode")
    if (
        isinstance(declared_mode, str)
        and isinstance(effective_mode, str)
        and declared_mode != effective_mode
    ):
        # An identical mode is trivially a non-widening; a CHANGE must be a
        # provably weaker mode. Tokens outside _MODE_REDUCTIONS (an x_*
        # experimental enum node, or an unknown future token) have no known
        # strength order, so a change between them is fail-CLOSED: it MUST NOT
        # silently pass as a legal narrowing.
        allowed = _MODE_REDUCTIONS.get(declared_mode)
        if allowed is None or effective_mode not in allowed:
            return False

    # granularities: effective set MUST be a subset of declared set. An empty
    # declared list means "unbounded (all)" (see granularity_offers_all), so any
    # effective list is a valid narrowing of it -- skip the subset check then.
    declared_grans = _read_attr(declared, "granularities")
    effective_grans = _read_attr(effective, "granularities")
    if isinstance(declared_grans, list) and isinstance(effective_grans, list):
        if not granularity_offers_all(cast("list[str]", declared_grans)) and not set(
            cast("list[object]", effective_grans)
        ).issubset(set(cast("list[object]", declared_grans))):
            return False

    # bounded constraints: each numeric upper-bound MUST NOT increase.
    declared_c = _read_attr(declared, "constraints")
    effective_c = _read_attr(effective, "constraints")
    if declared_c is not None and effective_c is not None:
        for field in _MAX_CONSTRAINT_FIELDS:
            d_val = _read_attr(declared_c, field)
            e_val = _read_attr(effective_c, field)
            # A declared finite bound must not be loosened. An effective bound
            # may not appear where the declared one was unbounded (None) and
            # then claim a value -- that is also a widening of an open bound.
            if isinstance(d_val, int) and isinstance(e_val, int):
                if e_val > d_val:
                    return False
            elif d_val is not None and e_val is None:
                # Declared bounded, effective claims unbounded -> widening.
                return False
    elif declared_c is not None and effective_c is None:
        # Dropping the WHOLE constraints submodel is semantically
        # identical to nulling each bounded field (the `d_val is not None and
        # e_val is None` case above): it claims "unbounded" where the declared
        # set was bounded. The only typed node whose `constraints` may be None is
        # CandidateLanguagesCapability (None == no max); raw x_*/dict nodes may likewise
        # omit the key. For both, a declared finite upper bound that vanishes is a
        # widening and MUST be rejected, otherwise `effective ⊆ declared` is
        # bypassable through compliance (which
        # enforces the invariant via covers()). A declared constraints submodel
        # that carries no finite bound (for example, an all-None PromptConstraints) is
        # genuinely unbounded, so losing it widens nothing -- fall through to True.
        if any(isinstance(_read_attr(declared_c, field), int) for field in _MAX_CONSTRAINT_FIELDS):
            return False
    # The remaining case -- declared_c is None -- means the declared bound was
    # already unbounded, so any effective constraints (present or absent) is a
    # valid narrowing; nothing to reject.
    return True


def _read_attr(node: object, name: str) -> object:
    """Read ``name`` from a model (field or extra) or dict, else ``None``.

    Args:
        node: A pydantic model, dict, or other value.
        name: The attribute / key name.

    Returns:
        The value, or ``None`` if absent.
    """
    if isinstance(node, BaseModel):
        if name in type(node).model_fields:
            return getattr(node, name)
        extra: dict[str, Any] = node.model_extra or {}
        return extra.get(name)
    if isinstance(node, dict):
        return cast("dict[str, object]", node).get(name)
    return None


__all__ = [
    "BatchCapabilities",
    "CandidateLanguagesCapability",
    "CandidateLanguagesConstraints",
    "CapabilityRole",
    "Capabilities",
    "DiarizationCapability",
    "DiarizationConstraints",
    "FinalityCapability",
    "TraitFlagCapability",
    "GuidanceCapabilities",
    "granularity_offers_all",
    "LanguageCapabilities",
    "ModeName",
    "PhraseHintsCapability",
    "PhraseHintsConstraints",
    "PromptCapability",
    "PromptConstraints",
    "ReconnectCapability",
    "LanguageOverrideCapability",
    "StreamTimestampsCapability",
    "StreamingCapabilities",
    "StreamingGuidanceCapabilities",
    "WordTimestampGranularityName",
    "WordTimestampsCapability",
]
