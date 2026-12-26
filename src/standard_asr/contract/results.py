# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Read transcripts, individual words, segments, channels and diagnostics.

Batch and streaming results use the same :class:`TranscriptionResult`. A list can be empty after
the engine processed silence. ``None`` means the data was not requested or does not apply. A
streaming result can also lack a word list if no event supplied one. To check support for a
feature, ask the engine.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, cast

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

#: At least one segment lacks a measured start or end time. Check
#: :attr:`Segment.timestamp_status` before rendering subtitles.
DIAG_SEGMENT_TIMESTAMPS_UNAVAILABLE = "segment_timestamps_unavailable"

#: The top-level text or a channel's text differs from its segments joined in list order. See
#: :func:`text_segments_diagnostics`.
DIAG_TEXT_SEGMENTS_MISMATCH = "text_segments_mismatch"

#: The result or a channel omitted its own word list although a segment supplied one, even an
#: empty list. The diagnostic says whether the core filled the gap.
DIAG_FLAT_WORDS_MISSING = "flat_words_missing"


def to_json_value(value: object) -> JsonValue:
    """Prepare a model or an existing JSON value for a diagnostic or an ``extra`` field.

    For a Pydantic model this calls ``model_dump(mode="json")``. Check any mapping keys before
    that conversion. A serializer can turn both ``1`` and ``"1"`` into the same key and lose an
    entry.

    Other inputs pass through unchanged. This lets typed lists and dictionaries satisfy the return
    annotation. The receiving model validates the data. Calling this function alone cannot tell
    you whether an arbitrary object is valid JSON.

    Args:
        value: Model to serialize or data you can already represent as JSON.

    Returns:
        The model's JSON-compatible data or the original value. A serialization error from the
        model propagates to the caller.
    """
    if isinstance(value, BaseModel):
        return cast("JsonValue", value.model_dump(mode="json"))
    return cast("JsonValue", value)


def require_json_string_keys(value: object) -> object:
    """Reject any non-string object key anywhere in a wire-visible JSON value.

    JSON object keys are strings, full stop. pydantic's lax ``dict[str, ...]``
    validation, however, COERCES a ``bytes`` key to ``str`` -- at every nesting
    level -- so a Python caller could construct ``extra={b"x": 1}`` (a key no
    JSON document can express) and have it silently become ``"x"``. Worse,
    ``{"x": 1, b"x": 2}`` COLLAPSES to a single ``"x"`` (last wins): two
    distinct Python keys silently become one -- the exact silent wrong result
    a wire-visible slot must never produce, and a break of the Python/JSON
    two-layer isomorphism (a Python-only key rewriting wire-visible content).

    Applied as a ``mode="before"`` validator on every wire-visible JSON slot
    (the ``extra`` mappings, :attr:`Diagnostic.provided` / :attr:`effective`)
    BEFORE that coercion, this walks the whole structure and rejects any key
    that is not an EXACT ``str``. A ``str`` SUBCLASS is refused too: a hostile
    one can define ``__eq__`` / ``__hash__`` so two subclass keys that both
    serialize to ``"x"`` do NOT collide in the input mapping, reintroducing
    the very wire collision the exact-type check exists to deny. Object keys
    from an actual wire document are always strings, so this only ever fires
    for a Python caller reaching past the key domain the wire defines
    (fail-loud, never a silent rewrite).

    The walk is iterative (an explicit stack, no recursion limit to blow on a
    deep structure) and cycle-safe (an identity memo over the containers it
    descends), so a self-referential mapping terminates instead of hanging the
    validator.

    Args:
        value: The raw field input (any JSON-shaped Python value).

    Returns:
        ``value`` unchanged when every object key is an exact string.

    Raises:
        PydanticCustomError: On the first non-string object key, with a fixed,
            input-echo-free message (the offending key -- possibly ``bytes``
            carrying credential-shaped data -- is never echoed).
    """
    stack: list[object] = [value]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if isinstance(node, Mapping):
            mapping = cast("Mapping[object, object]", node)
            ident = id(mapping)
            if ident in seen:
                continue
            seen.add(ident)
            for key, item in mapping.items():
                if type(key) is not str:
                    raise PydanticCustomError(
                        "standard_asr_json_object_key",
                        "JSON object keys must be strings.",
                    )
                stack.append(item)
        elif isinstance(node, (list, tuple)):
            sequence = cast("Sequence[object]", node)
            ident = id(sequence)
            if ident in seen:
                continue
            seen.add(ident)
            stack.extend(sequence)
    return value


#: A wire-visible ``extra`` mapping: ``dict[str, JsonValue]`` whose object keys
#: are enforced to be exact strings at every depth
#: (:func:`require_json_string_keys`), so the Python and JSON layers share one
#: key domain. Shared by every ``extra`` field across the result and streaming
#: models so the rule lives in exactly one place.
WireExtra = Annotated[dict[str, JsonValue], BeforeValidator(require_json_string_keys)]

#: A wire-visible free JSON slot (:attr:`Diagnostic.provided` / ``effective``):
#: any :data:`~pydantic.JsonValue`, with the same exact-string-key rule applied
#: to any object it contains at any depth.
WireJsonValue = Annotated[JsonValue, BeforeValidator(require_json_string_keys)]


class Diagnostic(BaseModel):
    """Explain a change, limitation or inconsistency without failing the request.

    Use ``code`` to decide what to do. Show ``message`` to a person. For example, a warning can
    explain that the engine omitted word details or that the core filled them in.

    Attributes:
        level: ``"info"`` for context or ``"warning"`` for a problem worth checking.
        code: Stable identifier, such as ``"text_segments_mismatch"``.
        message: What happened and, when possible, how to address it.
        param: Name of the parameter involved, if any.
        provided: Original value, if relevant and available as JSON.
        effective: Value used for this request, if available as JSON.

    Raises:
        ValidationError: A field is invalid, including a value that fails JSON validation.
    """

    # allow_inf_nan=False for the same reason JsonValue is used above: NaN
    # and Infinity are Python floats but not JSON, so a diagnostic carrying
    # one would construct and then fail the wire projection.
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    level: Literal["info", "warning"] = Field(default="info")
    code: str = Field(..., description="Stable machine-readable diagnostic code.")
    message: str = Field(..., description="Human-readable explanation.")
    param: str | None = Field(default=None, description="Parameter concerned, if any.")
    provided: WireJsonValue = Field(default=None, description="Value provided, if any.")
    effective: WireJsonValue = Field(default=None, description="Value applied, if any.")


def validate_speaker_label(value: str | None) -> str | None:
    """Check a speaker label without changing its spelling or spacing.

    Args:
        value: Speaker identifier for this result, or ``None`` for no label.

    Returns:
        The original string or ``None``. Internal spaces and line breaks are allowed.

    Raises:
        PydanticCustomError: The label is empty, contains only whitespace or has whitespace at
            either end. Model construction reports this as a validation error.
    """
    if value is None:
        return value
    # The raw value is NOT echoed in the message: a speaker label can carry a
    # personal name and this error surfaces verbatim through server 422 bodies
    # and logs (the same redaction stance as the language-tag validator).
    if not value.strip():
        raise PydanticCustomError(
            "standard_asr_speaker_label_blank",
            "speaker label must not be empty or whitespace-only (use None for "
            "'no speaker attribution').",
        )
    if value != value.strip():
        raise PydanticCustomError(
            "standard_asr_speaker_label_whitespace",
            "speaker label must not have leading or trailing whitespace (two "
            "labels differing only in edge whitespace would read as two "
            "different speakers).",
        )
    return value


class Word(BaseModel):
    """A word with measured start and end times.

    Use seconds from the first sample submitted for this recording or session. A word can extend
    beyond a segment's measured span. Use the segment's own word list to determine which words
    belong to it.

    Attributes:
        start: Time the word begins, in seconds.
        end: Time the word ends, at or after ``start``.
        text: Word as the engine returned it.
        probability: Confidence from zero to one, inclusive.
        logprob: Log probability, when the engine reports one.
        speaker: Speaker label. In a segment, ``None`` inherits that segment's speaker for
            display. The stored value stays ``None``.
        channel: Nonnegative index of the source channel.
        extra: Engine-specific data with plain string keys and JSON values.

    Raises:
        ValidationError: A required field is missing, a time is negative or out of order, or a
            field is invalid. Numbers must be finite. See :func:`validate_speaker_label` for label
            rules.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    start: float = Field(..., ge=0.0, description="Word start time in seconds (>= 0).")
    end: float = Field(..., ge=0.0, description="Word end time in seconds (>= 0, >= start).")
    text: str = Field(..., description="Word text.")
    probability: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Confidence in [0, 1]."
    )
    logprob: float | None = Field(
        default=None, description="Log-probability (separate from probability)."
    )
    speaker: str | None = Field(
        default=None, description="Optional speaker label (non-empty, no edge whitespace)."
    )
    channel: int | None = Field(default=None, ge=0, description="Optional channel index (>= 0).")
    extra: WireExtra = Field(default_factory=dict, description="Engine-specific extra data.")

    @field_validator("speaker")
    @classmethod
    def _check_speaker(cls, value: str | None) -> str | None:
        """Reject a malformed speaker label at construction (fail-fast).

        Delegates to :func:`validate_speaker_label` -- the shared rule for
        every ``speaker`` field, so batch and streaming accept exactly the
        same labels.

        Args:
            value: The candidate speaker label, or ``None``.

        Returns:
            The validated value unchanged.

        Raises:
            ValueError: If the label is empty, whitespace-only, or padded.
        """
        return validate_speaker_label(value)

    @model_validator(mode="after")
    def _check_span(self) -> Word:
        """Reject an inverted span (``end < start``) at construction.

        ``ge=0`` and ``allow_inf_nan=False`` already constrain each bound to a
        non-negative finite value; this enforces the remaining invariant
        that a span never runs backwards. Equal bounds (zero duration) are
        allowed.

        Returns:
            The validated word.

        Raises:
            ValueError: If ``end`` is earlier than ``start``.
        """
        if self.end < self.start:
            raise PydanticCustomError(
                "standard_asr_span_inverted", "Word end must be >= start (the span runs backwards)."
            )
        return self


class Segment(BaseModel):
    """A portion of a transcript, including any spaces that join it to its neighbors.

    For ``"Hello world."`` an engine can send ``"Hello"`` and ``" world."``. Each space occurs
    once. List order determines reading order even when timing is incomplete.

    Both time fields are required. Supply ``None`` for an unmeasured time. A start without an end
    is valid. An end without a start is invalid. Times use the same origin as :class:`Word`.

    Attributes:
        start: Seconds from the first sample or ``None``.
        end: Seconds from the first sample, at or after ``start``, or ``None``.
        text: All characters this segment contributes to the transcript.
        words: Words the engine assigned to this segment. If present, even as an empty list, these
            must appear in the same order in the containing result's word list.
        speaker: Label for this speaker within the result. A word can have its own label.
        channel: Nonnegative index of the source channel.
        avg_logprob: Average log probability reported by the engine.
        no_speech_prob: Engine's estimate of the probability of no speech.
        temperature: Temperature used to decode the segment.
        compression_ratio: Compression ratio reported by the engine.
        extra: Engine-specific data with plain string keys and JSON values.

    Raises:
        ValidationError: A field is missing or invalid. Times must be nonnegative and in order.
            Numbers must be finite. See :func:`validate_speaker_label` for label rules.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    start: float | None = Field(
        ...,
        ge=0.0,
        description="Segment start time in seconds (>= 0), or null when unmeasured.",
    )
    end: float | None = Field(
        ...,
        ge=0.0,
        description=(
            "Segment end time in seconds (>= 0, >= start), or null when "
            "unmeasured; requires a non-null start."
        ),
    )
    text: str = Field(
        ..., description="Segment text, including the spaces that join it to its neighbors."
    )
    words: list[Word] | None = Field(
        default=None, description="Word-level details for this segment."
    )
    speaker: str | None = Field(
        default=None,
        description="Optional speaker label (non-empty, no edge whitespace).",
    )
    channel: int | None = Field(default=None, ge=0, description="Optional channel index (>= 0).")
    avg_logprob: float | None = Field(default=None, description="Optional average log-probability.")
    no_speech_prob: float | None = Field(
        default=None, description="Optional no-speech probability."
    )
    temperature: float | None = Field(default=None, description="Optional decoding temperature.")
    compression_ratio: float | None = Field(
        default=None, description="Optional compression-ratio metric."
    )
    extra: WireExtra = Field(default_factory=dict, description="Engine-specific extra data.")

    @field_validator("speaker")
    @classmethod
    def _check_speaker(cls, value: str | None) -> str | None:
        """Reject a malformed speaker label at construction (fail-fast).

        Delegates to :func:`validate_speaker_label` -- the shared rule for
        every ``speaker`` field. ``Segment.speaker`` is the authoritative
        diarization shape, so a malformed label here is the most
        damaging: it would flow into renderers and reducers as a phantom
        speaker.

        Args:
            value: The candidate speaker label, or ``None``.

        Returns:
            The validated value unchanged.

        Raises:
            ValueError: If the label is empty, whitespace-only, or padded.
        """
        return validate_speaker_label(value)

    @model_validator(mode="after")
    def _check_span(self) -> Segment:
        """Pin the legal timing shapes at construction.

        ``ge=0`` and ``allow_inf_nan=False`` already constrain each non-null
        bound to a non-negative finite value; this enforces the remaining
        shape invariants (see :attr:`timestamp_status`):

        * ``(float, float)`` with ``end >= start`` -- a measured span (equal
          bounds, that is, zero duration, allowed);
        * ``(float, None)`` -- a measured onset with no span (start-only);
        * ``(None, None)`` -- timing unavailable;
        * ``(None, float)`` -- REJECTED: an end without a start is not a
          representable measurement, and admitting it would force every
          consumer to define semantics for a shape no engine produces.

        Returns:
            The validated segment.

        Raises:
            ValueError: If ``end`` is set without ``start``, or is earlier
                than ``start``.
        """
        if self.end is not None:
            if self.start is None:
                raise PydanticCustomError(
                    "standard_asr_span_end_without_start",
                    "Segment end is set without a start; a measured end requires a "
                    "measured start (legal shapes: measured / start-only / "
                    "unavailable).",
                )
            if self.end < self.start:
                raise PydanticCustomError(
                    "standard_asr_span_inverted",
                    "Segment end must be >= start (the span runs backwards).",
                )
        return self

    @property
    def timestamp_status(self) -> Literal["measured", "start_only", "unavailable"]:
        """Identify which times the engine measured.

        Returns:
            ``"measured"`` if both times are present, even if they are equal. A start alone gives
            ``"start_only"``. Two ``None`` values give ``"unavailable"``. The status is derived
            from the times and does not appear in the serialized segment.
        """
        if self.start is None:
            return "unavailable"
        if self.end is None:
            return "start_only"
        return "measured"


def synthesize_segment_speaker(words: Sequence[Word] | None) -> str | None:
    """Choose the most frequent speaker label in a segment's words.

    Every labeled word counts once. The label that occurs first in list order wins a tie. For
    example, ``B, A, A, B`` gives ``B``. Use this only when the segment lacks its own label.

    Args:
        words: Words in this segment, in reading order.

    Returns:
        The selected label, or ``None`` if there are no labeled words. Neither the words nor the
        segment change.
    """
    if not words:
        return None
    counts: dict[str, int] = {}
    first_index: dict[str, int] = {}
    for index, word in enumerate(words):
        if word.speaker is None:
            continue
        counts[word.speaker] = counts.get(word.speaker, 0) + 1
        first_index.setdefault(word.speaker, index)
    if not counts:
        return None
    # Highest count wins; on a count tie the LOWER first_index (earlier word)
    # wins, hence the negated index in the key.
    return max(counts, key=lambda label: (counts[label], -first_index[label]))


class ChannelResult(BaseModel):
    """The transcript and details for one source channel.

    The corresponding records also belong in the combined :class:`TranscriptionResult`. Reuse the
    values from that list, including the spaces that join this channel's segments to another
    channel's. A channel transcript can therefore begin or end with a space.

    Attributes:
        channel: Nonnegative index, unique among the result's channels.
        text: Transcript for this channel. If there are segments, join their text without a
            separator.
        segments: This channel's segments in reading order.
        words: This channel's words in segment order or, without segments, in reading order.

    Raises:
        ValidationError: A required field is missing, the index is negative or a field is invalid.
            Construction does not compare the text with the segments.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    channel: int = Field(..., ge=0, description="Channel index (>= 0).")
    text: str = Field(
        ...,
        description="Channel transcript; the segment texts concatenated when segments is a list.",
    )
    segments: list[Segment] | None = Field(
        default=None, description="Segment-level details for this channel."
    )
    words: list[Word] | None = Field(
        default=None, description="Word-level details for this channel."
    )


class TranscriptionResult(BaseModel):
    """The complete transcript across all channels, with optional timing and speaker details.

    For the transcript alone, read ``text``. For word or segment details, read the top-level lists
    even when ``channels`` is present. Each list must include the data from every channel.

    When ``segments`` is a list, the engine must set ``text`` to ``"".join(s.text for s in
    segments)``. That includes ``text=""`` for an empty list. If the engine has text but no
    segmentation, use ``segments=None``.

    Construction checks field values, channel IDs and the presence of matching top-level lists. It
    does not compare the contents, check the reading order or enforce the text rule.
    :func:`~standard_asr.runtime.interface.finalize_result` reports text differences and fills
    missing word lists where possible.

    Attributes:
        text: Full transcript with the engine's spacing and punctuation.
        detected_language: Canonical BCP-47 tag detected in automatic mode, when available.
        language_confidence: Confidence in the detected language from zero to one, inclusive.
        duration: Length of the audio in seconds, if known.
        segments: Segments in reading order. Order those with a start by start time, then channel,
            then speaker. Missing channel or speaker sorts first. Keep ties in their original
            order and place untimed segments where they read correctly.
        words: All words supplied by the engine. Keep each segment's words together in segment
            order, even across overlapping channels. Without segments, use the engine's reading
            order. A flat word list alone cannot tell you which speaker a word inherits.
        channels: Separate transcripts when the engine distinguished the audio channels.
        diagnostics: Notices about this request or result in delivery order.
        extra: Engine-specific data with plain string keys and JSON values.

    Raises:
        ValidationError: A field is missing or invalid, two channels share an index or a channel
            supplies segments or words while the corresponding top-level list is ``None``.
            Duration must be finite and nonnegative. A detected language must be a well-formed tag
            other than ``"auto"``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    text: str = Field(
        ..., description="Full transcript; the segment texts concatenated when segments is a list."
    )
    detected_language: str | None = Field(
        default=None, description="Detected language (well-formed BCP-47) in auto mode."
    )
    language_confidence: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Detection confidence in [0, 1]."
    )
    duration: float | None = Field(
        default=None, ge=0.0, description="Audio duration in seconds, if known (>= 0)."
    )
    segments: list[Segment] | None = Field(
        default=None,
        description="Segments in reading order, if available; text is their texts concatenated.",
    )
    words: list[Word] | None = Field(
        default=None, description="Flattened word-level details, if available."
    )
    channels: list[ChannelResult] | None = Field(
        default=None, description="Per-channel results, if channel-separated."
    )
    diagnostics: list[Diagnostic] = Field(
        default_factory=lambda: cast("list[Diagnostic]", []),
        description="Non-fatal diagnostics.",
    )
    # No `metadata` pocket: the spec removed blanket metadata from Properties
    # and Capabilities ("no known use case, invites unstructured data, breaks
    # machine readability"), and a result-side "standardized metadata" dict with
    # no standardized keys, no writer, and no reader was the same disease.
    # Standardized result data gets a real field (additive-minor); everything
    # engine-specific goes in `extra`.
    extra: WireExtra = Field(
        default_factory=dict, description="Engine-specific / experimental data."
    )

    @field_validator("detected_language")
    @classmethod
    def _check_detected_language(cls, value: str | None) -> str | None:
        """Validate and canonicalize ``detected_language``.

        Delegates to the shared
        :func:`~standard_asr.contract.language.validate_detected_language` -- the same
        rule as ``TranscriptionEvent.detected_language``, because the event
        field feeds the next session's ``language`` (reconnect
        continuity) and the two sides MUST accept exactly the same tags. The
        import is deferred because :mod:`standard_asr.contract.language` imports from
        this module.

        Args:
            value: The candidate detected-language tag, or ``None``.

        Returns:
            The canonicalized tag, or ``None`` when not applicable.

        Raises:
            ValueError: If ``value`` is the reserved ``"auto"`` token or is not a
                well-formed BCP-47 tag.
        """
        from standard_asr.contract.language import validate_detected_language

        return validate_detected_language(value)

    @model_validator(mode="after")
    def _check_top_level_derivable_from_channels(self) -> TranscriptionResult:
        """Reject channel shapes the spec forbids: duplicates and lossy top level.

        Two construct-time invariants over ``channels`` (cheap to check in
        the single pass that already walks the list):

        1. **Unique channel index.** The standard defines ``channels`` as one
           ``ChannelResult`` *per channel*, so two entries with the same
           ``channel`` index is a semantically illegal shape (which channel's
           ``text`` wins? how does the "top level derivable from channels"
           invariant resolve the ambiguity?). A consumer keying a dict by
           ``channel`` index would silently lose one entry, so the model refuses
           to represent the duplicate.
        2. **Top level derivable from channels.** The standard promises that ignoring
           ``channels`` is always safe and lossless: when ``channels`` is
           present, the top-level fields are the time-merge of all channels. A
           result whose channel entries carry ``segments`` / ``words`` while the
           corresponding top-level field is ``None`` breaks that promise -- a
           channel-agnostic consumer (for example, the SRT/VTT renderers, built over the
           constant top-level ``segments``) would silently lose all per-channel
           detail. That shape is an engine bug, so the model refuses it.

        The complementary ordering invariant (top-level ``segments`` with a
        ``start`` sorted by ``(start, channel, speaker)``, monotonic within a
        channel; ``start=None`` segments keeping reading order) is
        intentionally *not* enforced here: the streaming reducer
        (:class:`~standard_asr.runtime.streaming.StreamReducer`) keeps the
        order in which the engine announced the segments and never re-sorts,
        so a strict ``(start, channel, speaker)`` construct-time check would
        reject a reduced result whenever the engine announced segments out
        of time order. For the same reason the compliance suite does not
        check ordering either; ordering is an engine obligation, and the
        renderers' defensive re-sort at their boundary is the only
        standard-layer safety net.

        Returns:
            The validated result.

        Raises:
            ValueError: If two ``channels`` entries share a ``channel`` index, or
                if any ``channels`` entry carries ``segments`` (or ``words``)
                while the top-level field is ``None``.
        """
        if self.channels is not None:
            seen: set[int] = set()
            for entry in self.channels:
                if entry.channel in seen:
                    raise PydanticCustomError(
                        "standard_asr_channel_duplicate",
                        "channels contains duplicate entries for one channel index; "
                        "the standard defines channels as one ChannelResult per "
                        "channel, so each channel index MUST be unique (a duplicate "
                        "makes the top-level merge ambiguous and silently drops data "
                        "for consumers keyed by channel).",
                    )
                seen.add(entry.channel)
            for name in ("segments", "words"):
                if getattr(self, name) is None and any(
                    getattr(entry, name) is not None for entry in self.channels
                ):
                    raise PydanticCustomError(
                        "standard_asr_channel_top_level_missing",
                        "channels entries carry "
                        + name
                        + " but the top-level "
                        + name
                        + " is None; the standard requires the top level to hold "
                        "every channel's "
                        + name
                        + " (ignoring channels must be lossless). Populate the "
                        "top-level "
                        + name
                        + " with every channel's "
                        + name
                        + " in the order TR.4 gives: segments in reading order, "
                        "words in segment order.",
                    )
        return self


def _text_segments_mismatch(
    owner: str, text: str, segments: Sequence[Segment] | None
) -> Diagnostic | None:
    """Describe a ``text`` that is not the segment texts concatenated in list order.

    The rule is exact: no separator, no stripping, no whitespace collapsing
    (spec TR.1). A segment's text carries the spaces and punctuation that
    join it to its neighbors, so the standard layer never inserts or removes
    a character. The message names the view, the first code point index at
    which the two strings differ, and both lengths. It quotes no transcript
    text, because a transcript can be long or private. An empty list gets
    its own message: there the remedy is ``segments=None`` when the engine
    has text, and the general remedy, building ``text`` from the segments,
    would drop the transcript.

    Args:
        owner: The view the message names (``TranscriptionResult`` or
            ``ChannelResult(channel=N)``).
        text: The view's ``text``.
        segments: The view's ``segments``; ``None`` means that ``text``
            stands alone, so there is nothing to check.

    Returns:
        A ``text_segments_mismatch`` warning diagnostic, or ``None`` when
        ``segments`` is ``None`` or ``text`` equals
        ``"".join(segment.text for segment in segments)``.
    """
    if segments is None:
        return None
    concatenated = "".join(segment.text for segment in segments)
    if text == concatenated:
        return None
    if not segments:
        return Diagnostic(
            level="warning",
            code=DIAG_TEXT_SEGMENTS_MISMATCH,
            message=(
                f"{owner}.segments is an empty list, but text is not empty. In code "
                f"points, text has length {len(text)} and the concatenated segment "
                "texts have length 0, so they differ at code point index 0, counting "
                "from 0. The standard layer delivers both values as the engine "
                "returned them, so an application that reads text and one that "
                "renders the segments show different transcripts. An empty list means "
                "that segmentation ran and found nothing, so the engine MUST set text "
                "to the empty string (spec TR.1). An engine that has text but no "
                "segments sets segments=None and keeps the text."
            ),
        )
    position = next(
        (i for i, (a, b) in enumerate(zip(text, concatenated, strict=False)) if a != b),
        min(len(text), len(concatenated)),
    )
    return Diagnostic(
        level="warning",
        code=DIAG_TEXT_SEGMENTS_MISMATCH,
        message=(
            f"{owner}.text is not the segment texts concatenated in list order. They "
            f"differ at code point index {position}, counting from 0. In code points, "
            f"text has length {len(text)} and the concatenated segment texts have "
            f"length {len(concatenated)}. The standard layer delivers both values as "
            "the engine returned them, so an application that reads text and one that "
            "renders the segments show different transcripts. The engine MUST build "
            'text as "".join(segment.text for segment in segments), with no separator '
            "and no stripping (spec TR.1). Each segment text therefore carries the "
            "spaces and punctuation that join it to its neighbors. The fix is in the "
            "engine: build text from the segments, or put the missing space into the "
            "segment text that should carry it."
        ),
    )


def text_segments_diagnostics(result: TranscriptionResult) -> list[Diagnostic]:
    """Find transcripts that differ from the text of their segments.

    Each comparison joins the segments in list order with no separator and preserves whitespace. A
    missing segment list skips the check. An empty list requires empty text.

    Args:
        result: Combined transcript and any individual channel transcripts.

    Returns:
        One ``text_segments_mismatch`` warning per mismatch, starting with the combined transcript
        and continuing in channel list order. The messages do not quote the transcript. The
        function leaves the result and its diagnostics unchanged.
    """
    found: list[Diagnostic] = []
    diagnostic = _text_segments_mismatch("TranscriptionResult", result.text, result.segments)
    if diagnostic is not None:
        found.append(diagnostic)
    for channel in result.channels or ():
        diagnostic = _text_segments_mismatch(
            f"ChannelResult(channel={channel.channel})", channel.text, channel.segments
        )
        if diagnostic is not None:
            found.append(diagnostic)
    return found


_FLAT_WORDS_MISSING_FACTS = (
    "The engine left {owner}.words as None, but {with_words} of its {total} "
    "segments carry a words list. An empty list counts, because it says that "
    "word timestamps ran. If words stays None, an application that reads only "
    "{owner}.words misses the words in the segments. It also reads None as "
    "'word timestamps were not requested' (spec TR.1). "
)
_FLAT_WORDS_MISSING_REMEDY = (
    "The engine MUST fill words with every Word it supplied, in segment order, "
    "and with [] when it supplied none (spec TR.4)."
)
_FLAT_WORDS_FILLED = (
    "The standard layer filled words by copying those segments' words in "
    "segment order, and checked nothing about them. "
)


def missing_words_counts(
    words: Sequence[Word] | None, segments: Sequence[Segment] | None
) -> tuple[int, int] | None:
    """Count the segments that carry a ``words`` list when a view's ``words`` is missing.

    Args:
        words: The view's own ``words``.
        segments: The view's ``segments``.

    Returns:
        ``(with_words, total)``: the number of segments whose ``words`` is a
        list, and the number of segments. ``None`` when nothing is missing:
        ``words`` is a list, ``segments`` is ``None`` or ``[]``, or no segment
        carries a ``words`` list.
    """
    if words is not None or not segments:
        return None
    with_words = sum(1 for segment in segments if segment.words is not None)
    if with_words == 0:
        return None
    return with_words, len(segments)


def flat_words_missing_diagnostic(
    owner: str, with_words: int, total: int, *, filled: bool
) -> Diagnostic:
    """Build the ``flat_words_missing`` diagnostic for one view.

    Args:
        owner: The view the message names (``TranscriptionResult`` or
            ``ChannelResult(channel=N)``).
        with_words: The number of the view's segments whose ``words`` is a list.
        total: The number of the view's segments.
        filled: Whether the standard layer filled the view's ``words``. The
            message says so when it did; otherwise it states the defect only.

    Returns:
        A warning diagnostic with code ``flat_words_missing``.
    """
    facts = _FLAT_WORDS_MISSING_FACTS.format(owner=owner, with_words=with_words, total=total)
    action = _FLAT_WORDS_FILLED if filled else ""
    return Diagnostic(
        level="warning",
        code=DIAG_FLAT_WORDS_MISSING,
        message=facts + action + _FLAT_WORDS_MISSING_REMEDY,
    )


def missing_words_diagnostics(result: TranscriptionResult) -> list[Diagnostic]:
    """Find missing word lists when at least one segment supplies a list.

    Even an empty segment word list counts. An existing combined or channel list passes this check
    regardless of its contents. Use :func:`~standard_asr.runtime.interface.finalize_result` to
    fill the gaps it can reconstruct.

    Args:
        result: Combined transcript and any individual channel transcripts.

    Returns:
        One ``flat_words_missing`` warning per affected transcript, starting with the combined
        transcript and continuing in channel list order. This checks the current data, so a list
        filled earlier no longer produces a warning. The function leaves the result unchanged.
    """
    found: list[Diagnostic] = []
    counts = missing_words_counts(result.words, result.segments)
    if counts is not None:
        found.append(flat_words_missing_diagnostic("TranscriptionResult", *counts, filled=False))
    for channel in result.channels or ():
        counts = missing_words_counts(channel.words, channel.segments)
        if counts is not None:
            owner = f"ChannelResult(channel={channel.channel})"
            found.append(flat_words_missing_diagnostic(owner, *counts, filled=False))
    return found


__all__ = [
    "ChannelResult",
    "DIAG_SEGMENT_TIMESTAMPS_UNAVAILABLE",
    "DIAG_FLAT_WORDS_MISSING",
    "DIAG_TEXT_SEGMENTS_MISMATCH",
    "Diagnostic",
    "Segment",
    "TranscriptionResult",
    "Word",
    "missing_words_diagnostics",
    "synthesize_segment_speaker",
    "text_segments_diagnostics",
    "to_json_value",
    "validate_speaker_label",
]
