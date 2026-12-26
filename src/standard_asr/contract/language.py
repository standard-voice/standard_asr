# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Check language tags and select the values for one request.

Applications normally pass language options in
:class:`~standard_asr.contract.params.RuntimeParams`. These helpers cover individual decisions.
The engine also checks the selection against its declared languages.
"""

from __future__ import annotations

import re
from collections.abc import Collection

from standard_asr.contract.capabilities import ModeName
from standard_asr.contract.exceptions import UnsupportedFeatureError
from standard_asr.contract.results import Diagnostic, to_json_value

#: Ask the engine to detect the language. This reserved value is not a language tag.
AUTO = "auto"

#: The engine could not use the requested candidate list.
DIAG_CANDIDATE_LANGUAGES_IGNORED = "candidate_languages_ignored"
#: The core removed a candidate the engine cannot detect.
DIAG_CANDIDATE_LANGUAGE_DROPPED = "candidate_language_dropped"
#: The list exceeded the engine's limit. Earlier surviving candidates take priority.
DIAG_CANDIDATE_LANGUAGES_TRUNCATED = "candidate_languages_truncated"
#: The mode does not support a language override. The engine uses the configured default.
DIAG_LANGUAGE_FELL_BACK = "language_fell_back"
#: The language did not match a selectable tag. The engine uses the configured default.
DIAG_LANGUAGE_NOT_SELECTABLE = "language_not_selectable"
#: A less specific tag matched. The full requested tag still reaches the engine.
DIAG_LANGUAGE_REFINEMENT_ACCEPTED = "language_refinement_accepted"

_BCP47_RE = re.compile(r"^[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*$")
_PRIVATE_USE_RE = re.compile(r"^(?:x|i)(?:-[A-Za-z0-9]{1,8})+$", re.IGNORECASE)

#: A BCP-47 *primary* language subtag is 2-3 alpha (ISO 639-1/-2/-3, for example, ``en``,
#: ``yue``) or 4 alpha (reserved) -- never a free-form word. Registered 5-8 long
#: primary subtags exist but are vanishingly rare in ASR; rejecting bare long
#: words (``"Chinese"``, ``"English"``) catches the common native-name
#: misconfiguration loudly while subtagged forms stay permissive (see
#: ``is_valid_bcp47``).
_PRIMARY_SUBTAG_RE = re.compile(r"^[A-Za-z]{2,4}$")


def _canonical_case_subtag(index: int, subtag: str) -> str:
    """Apply BCP-47 canonical casing to a single subtag at ``index``.

    Casing rules (RFC 5646 §2.1.1): the primary language subtag (index 0) is
    lowercase; a 4-alpha script subtag is Title-case; a 2-alpha or 3-digit
    region subtag is UPPERCASE; everything else (variants, 3-8 alpha extended
    subtags) is lowercase. These rules apply only to subtags BEFORE the first
    singleton (a 1-char subtag such as the ``u`` extension or ``x`` private-use
    marker); :func:`normalize_bcp47` lowercases everything after a singleton and
    never routes those subtags here. Casing is purely cosmetic -- membership
    comparisons remain exact because every tag is canonicalized identically.

    Args:
        index: The subtag's position (0 = primary language).
        subtag: The subtag text (no separators, not preceded by a singleton).

    Returns:
        The subtag in canonical casing.
    """
    lower = subtag.lower()
    if index == 0:
        return lower
    if len(subtag) == 4 and subtag.isalpha():
        return lower.capitalize()  # script subtag -> Titlecase (for example, ``Hans``)
    if subtag.isalpha() and len(subtag) == 2:
        return subtag.upper()  # alpha-2 region -> UPPERCASE (for example, ``US``)
    if subtag.isdigit() and len(subtag) == 3:
        return subtag  # numeric-3 region (for example, ``001``) -> unchanged
    return lower


def normalize_bcp47(tag: str) -> str:
    """Standardize separators and case, even for a tag that would fail validation.

    Before the first one-character subtag, a four-letter script uses title case and a two-letter
    region uses uppercase. Subsequent subtags in extensions and private use stay lowercase. For
    example, ``"ZH_hans_cn_u_CO_pinyin"`` becomes ``"zh-Hans-CN-u-co-pinyin"``.

    Args:
        tag: A language tag. Surrounding whitespace is allowed.

    Returns:
        The trimmed tag with hyphens in place of underscores and the casing described above.

    Raises:
        ValueError: The tag is empty or contains only whitespace.
    """
    normalized = tag.strip().replace("_", "-")
    if not normalized:
        raise ValueError("Language tag must not be empty.")
    canonical: list[str] = []
    seen_singleton = False
    for index, part in enumerate(normalized.split("-")):
        canonical.append(part.lower() if seen_singleton else _canonical_case_subtag(index, part))
        if len(part) == 1:
            seen_singleton = True
    return "-".join(canonical)


def is_valid_bcp47(tag: str) -> bool:
    """Check the tag's shape using the library's subset of BCP 47 rules.

    The check accepts ``"und"``, private tags such as ``"x-local"`` and the reserved word
    ``"auto"``. It rejects ``"English"``. A pass says nothing about registration of the tag or
    support in a particular engine.

    Args:
        tag: Value to check after normalizing case and separators.

    Returns:
        Whether the normalized tag passes the syntax checks. A tag without a hyphen needs two to
        four ASCII letters. Tags with hyphens start with 2 to 8 letters, ``x`` or ``i``. Each
        following part needs one to eight ASCII letters or digits.
    """
    try:
        normalized = normalize_bcp47(tag)
    except ValueError:
        return False

    if normalized == "und":
        return True
    if _PRIVATE_USE_RE.match(normalized):
        return True
    if _BCP47_RE.match(normalized) is None:
        return False
    # A lone subtag must look like a primary language subtag, not a word.
    if "-" not in normalized:
        return _PRIMARY_SUBTAG_RE.match(normalized) is not None
    return True


def validate_detected_language(value: str | None) -> str | None:
    """Check a language reported in a batch result or streaming event.

    Args:
        value: Detected tag, or ``None`` if the engine reported no language.

    Returns:
        The normalized tag or ``None``.

    Raises:
        ValueError: The value fails :func:`is_valid_bcp47` or normalizes to ``"auto"``.
    """
    if value is None:
        return None
    if not is_valid_bcp47(value):
        raise ValueError(
            f"detected_language is not a well-formed BCP-47 tag: {value!r} "
            "(for example, 'en', 'en-US', 'zh-Hans')."
        )
    normalized = normalize_bcp47(value)
    if normalized == AUTO:
        raise ValueError(
            "detected_language MUST be a concrete detected tag, not the reserved 'auto'."
        )
    return normalized


def effective_language(
    request_language: str | None,
    default_language: str | None,
    *,
    has_language_axis: bool,
    runtime_override_supported: bool,
) -> str | None:
    """Choose between a request and the engine's default, before matching tags.

    Args:
        request_language: Override supplied for this request, if any.
        default_language: Configured language or ``"auto"`` for detection.
        has_language_axis: Whether the engine lists any selectable languages.
        runtime_override_supported: Whether this mode allows an override.

    Returns:
        The request value unchanged if present and supported. This check takes precedence even if
        ``has_language_axis`` is false. Otherwise, return the default if the engine has selectable
        languages or ``None`` if it has none.
    """
    if runtime_override_supported and request_language is not None:
        return request_language
    if has_language_axis:
        return default_language
    return None


def effective_candidate_languages(
    effective_lang: str | None,
    request_candidates: list[str] | None,
    default_candidates: list[str] | None,
    *,
    candidate_supported: bool,
    detectable_languages: Collection[str],
    max_count: int | None,
    strict: bool,
    mode: ModeName | None = None,
) -> tuple[list[str] | None, list[Diagnostic]]:
    """Choose the languages the engine may consider during automatic detection.

    Only the exact value ``"auto"`` activates the list. If this mode lacks candidate support, a
    nonempty list produces one ``candidate_languages_ignored`` diagnostic even in strict mode. The
    function skips individual checks in both cases where it ignores the list. Construct
    :class:`~standard_asr.contract.params.RuntimeParams` to validate all candidates up front.

    For a supported list, the function normalizes the tags, keeps the first occurrence of each,
    checks membership and then applies the count limit. Matching requires the entire normalized
    tag. For example, ``"en"`` alone does not cover ``"en-US"`` here.

    Args:
        effective_lang: Resolved language for this request.
        request_candidates: Per-request list. ``None`` uses the default list. An empty list clears
            it.
        default_candidates: List from the engine configuration.
        candidate_supported: Whether this mode can restrict detection to a list.
        detectable_languages: Tags the engine can detect. The function normalizes these for
            comparison.
        max_count: Maximum number of candidates to keep, or ``None`` for no limit.
        strict: Raise for undetectable tags or excess candidates. With ``False``, report each tag
            dropped and any truncation.
        mode: Mode to include in an error, if known.

    Returns:
        The remaining tags in order and a list of diagnostics. The first item is ``None`` when no
        restriction applies or no tags remain.

    Raises:
        ValueError: During item checks, a candidate is malformed or normalizes to ``"auto"``, or a
            detectable tag is blank. These checks apply under either policy.
        UnsupportedFeatureError: In strict mode, a candidate is outside the detectable set or too
            many candidates remain.
    """
    diagnostics: list[Diagnostic] = []
    if effective_lang != AUTO:
        return None, diagnostics

    # Select the effective list (request overrides default) BEFORE the
    # supported check. The "candidate languages ignored" diagnostic
    # asserts that something *was* ignored, so it MUST NOT fire when nothing was
    # provided: with no list there is nothing to ignore, and emitting a warning
    # anyway injects a false diagnostic into the most common path (an
    # ``auto`` engine that does not support candidate languages -- for example, most
    # local Whisper-family engines -- gets this warning on every ordinary
    # request). The spec carve-out still holds: a list that *was* provided but is
    # unsupported is reported (never raised), independent of strict/best_effort.
    chosen = request_candidates if request_candidates is not None else default_candidates
    if not chosen:
        return None, diagnostics

    if not candidate_supported:
        diagnostics.append(
            Diagnostic(
                level="warning",
                code=DIAG_CANDIDATE_LANGUAGES_IGNORED,
                message=(
                    "Candidate languages ignored: this engine/mode does not "
                    "support candidate languages."
                ),
                param="candidate_languages",
                provided=to_json_value(list(chosen)),
                effective=None,
            )
        )
        return None, diagnostics

    # Ordering: dedup-preserving-order FIRST, then validate each
    # surviving entry. Deduplicating before membership ensures a repeated
    # non-detectable candidate is reported (or dropped) exactly once.
    deduped: list[str] = []
    deduped_seen: set[str] = set()
    for tag in chosen:
        # A malformed tag is an invalid *value*, not an unsupported feature, so
        # -- like the scalar `language` validator (params.py) and the
        # 'auto' guard below -- it ALWAYS raises, independent of strict/
        # best_effort. Validating here keeps a common mistake ('english' instead
        # of 'en') from being silently dropped or misreported as "not detectable".
        # This runs before the 'auto' check so an empty/whitespace tag (which is
        # not 'auto') is attributed as malformed rather than tripping the
        # normalizer's empty-tag ValueError; 'auto' is well-formed by this guard
        # (it is a real lowercase word), so it survives to the reserved-word check.
        if not is_valid_bcp47(tag):
            raise ValueError(
                f"candidate_languages contains a malformed BCP-47 tag {tag!r} "
                "(for example, 'en', 'en-US', 'zh-Hans')."
            )
        norm = normalize_bcp47(tag)
        # 'auto' is a directive, not a candidate; its presence is a caller bug,
        # so it ALWAYS raises -- independent of strict/best_effort -- mirroring
        # the provider_params "always-raise on a code bug" policy
        # (candidate_languages cannot contain 'auto').
        # Compare AFTER normalization so 'AUTO'/'Auto'/'auto' are all rejected
        # with this explicit reason, not misreported as "not detectable".
        if norm == AUTO:
            raise ValueError("candidate_languages cannot contain 'auto'.")
        if norm in deduped_seen:
            continue
        deduped_seen.add(norm)
        deduped.append(norm)

    # Canonicalize the DECLARED side exactly like the candidates above: direct
    # callers may pass detectable_languages as raw non-canonical declarations,
    # and a raw 'zh-hans' must not misreport a canonical 'zh-Hans' candidate as
    # non-detectable. normalize_bcp47 is idempotent on already-canonical tags,
    # so the engine base's pre-canonicalized set passes through unchanged (and,
    # having been ConfigError-checked there, can never trip the empty-tag
    # ValueError mid-request).
    detectable = {normalize_bcp47(t) for t in detectable_languages}
    result: list[str] = []
    for norm in deduped:
        if norm not in detectable:
            if strict:
                # Valid-but-unreachable: the standard strict-gate rejection
                # (spec §RT R2), NOT a bare ValueError -- a bare ValueError is
                # reserved for caller code bugs (malformed / 'auto' above) and
                # would surface as an internal-error 500 through the server.
                raise UnsupportedFeatureError(
                    f"Candidate language {norm!r} is not detectable by this engine.",
                    param="candidate_languages",
                    mode=mode,
                    hint=(
                        "Request only detectable_languages members, or use "
                        "best_effort to drop non-detectable candidates with a "
                        "diagnostic."
                    ),
                )
            diagnostics.append(
                Diagnostic(
                    level="warning",
                    code=DIAG_CANDIDATE_LANGUAGE_DROPPED,
                    message=f"Dropped non-detectable candidate {norm!r}.",
                    param="candidate_languages",
                    provided=norm,
                    effective=None,
                )
            )
            continue
        result.append(norm)

    if max_count is not None and len(result) > max_count:
        if strict:
            raise UnsupportedFeatureError(
                f"candidate_languages has {len(result)} entries; max is {max_count}.",
                param="candidate_languages",
                mode=mode,
                hint=(
                    f"Pass at most {max_count} candidates, or use best_effort "
                    "to truncate with a diagnostic."
                ),
            )
        kept = result[:max_count]
        dropped = result[max_count:]
        diagnostics.append(
            Diagnostic(
                level="warning",
                code=DIAG_CANDIDATE_LANGUAGES_TRUNCATED,
                message=(
                    f"Truncated candidate languages to {max_count}: kept {kept}, dropped {dropped}."
                ),
                param="candidate_languages",
                provided=to_json_value(result),
                effective=to_json_value(kept),
            )
        )
        result = kept

    return (result or None), diagnostics


__all__ = [
    "AUTO",
    "DIAG_CANDIDATE_LANGUAGES_IGNORED",
    "DIAG_CANDIDATE_LANGUAGES_TRUNCATED",
    "DIAG_CANDIDATE_LANGUAGE_DROPPED",
    "DIAG_LANGUAGE_FELL_BACK",
    "DIAG_LANGUAGE_NOT_SELECTABLE",
    "DIAG_LANGUAGE_REFINEMENT_ACCEPTED",
    "effective_candidate_languages",
    "effective_language",
    "is_valid_bcp47",
    "normalize_bcp47",
    "validate_detected_language",
]
