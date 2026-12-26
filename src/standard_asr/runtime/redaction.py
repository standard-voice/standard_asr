# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Remove raw validation inputs from error details, summaries and logs.

Pydantic can include a rejected value in both the structured error and its printed message. A
misplaced API key can then reach a client, a log or a bug report. Use
:func:`sanitize_validation_errors` for client details and :func:`log_exception_safely` when
handling an exception. These helpers depend on Pydantic and work without the server extra.

Installed plugins run as trusted code. Keep credentials out of field names, custom messages,
exception arguments and log arguments. The helpers recognize common accidents, such as a wrapper
copying a validation error into its message. They cannot reliably detect transformed values,
copies made after losing the original chain or secrets that look like ordinary field names.

Review operator output before sharing it. Short unknown keys can survive, and a validator's own
message can still span several lines. The rules for logging are stricter than the current
implementation in both respects.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Sequence
from typing import Any, cast

from pydantic import ValidationError

from standard_asr.contract.exceptions import ConfigError

#: Substring tokens that mark a field name as credential-like. A field whose
#: name contains any of these (case-insensitive) has its value redacted from
#: validation-error detail, so a mis-placed secret (for example, an ``api_key`` put in a
#: request body / ``options`` / ``--options``) is never reflected back to the
#: client / proxy / bug-report logs.
_CREDENTIAL_FIELD_TOKENS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "secret",
    "token",
    "password",
    "passwd",
    "authorization",
    "auth",
    "credential",
    "private_key",
    "access_key",
    "session_key",
    "bearer",
)

#: Placeholder substituted for a redacted credential value in error detail.
_REDACTED: str = "[redacted]"

#: Placeholder substituted for a ``loc`` component that does not look like a
#: schema field name (see :func:`_sanitize_loc_component`).
_REDACTED_KEY: str = "[redacted-key]"

#: The shape of a plausible schema field name: identifier-ish and short. A
#: pasted secret or key-material blob is long or carries punctuation
#: (``sk-...``, base64, a URL), so it fails this and is masked. Chosen loose
#: on purpose -- masking a real field name costs DX, while an
#: identifier-shaped sensitive value slipping through is an accepted limit
#: (see the module docstring).
_FIELD_NAME_SHAPED_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]{0,31}")

#: pydantic's own structural ``loc`` markers (for example, ``[key]`` for a mapping-key
#: error): schema machinery text, kept verbatim.
_PYDANTIC_LOC_MARKER = re.compile(r"\[[a-z_]+\]")

#: Length cap for one rendered chain link (see :func:`safe_exception_summary`).
_MAX_SUMMARY_CHARS = 400

#: Chain-link cap: a retry loop wrapping its failure each iteration builds an
#: arbitrarily long ``context`` chain; rendering stays bounded.
_MAX_CHAIN_LINKS = 8


def loc_to_list(loc: object) -> list[object]:
    """Copy a Pydantic error location into a list.

    Args:
        loc: The ``loc`` value from a validation error entry.

    Returns:
        A shallow copy of a list or tuple, or a one-item list containing any other value.
    """
    if isinstance(loc, (list, tuple)):
        return list(loc)  # pyright: ignore[reportUnknownArgumentType]
    return [loc]


def loc_is_credential(loc: list[object]) -> bool:
    """Check whether a location mentions a credential.

    Args:
        loc: Path components from one validation error.

    Returns:
        Whether a string component contains a known credential term, ignoring case. For example,
        both ``api_key`` and ``token_count`` match. The check uses names alone.
    """
    for part in loc:
        if isinstance(part, str):
            lowered = part.lower()
            if any(token in lowered for token in _CREDENTIAL_FIELD_TOKENS):
                return True
    return False


def _sanitize_loc_component(part: object) -> object:
    """Mask a ``loc`` component that does not look like schema text.

    ``loc`` is not purely schema-derived: a ``dict[str, T]`` field puts the
    caller's own MAPPING KEY into the path, and a mis-pasted secret used as a
    key would otherwise be echoed by every surface that prints the path. Kept
    verbatim: non-strings (list indices, integer keys), field-name-shaped
    strings, and pydantic's structural markers. Everything else -- the long
    or punctuated shape of pasted key material -- becomes
    :data:`_REDACTED_KEY`.

    Args:
        part: One ``loc`` path component.

    Returns:
        The component, or :data:`_REDACTED_KEY`.
    """
    if not isinstance(part, str):
        return part
    if _FIELD_NAME_SHAPED_KEY.fullmatch(part) or _PYDANTIC_LOC_MARKER.fullmatch(part):
        return part
    return _REDACTED_KEY


def _msg_echoes_input(error: dict[str, Any]) -> bool:
    """Return whether an entry's ``msg`` echoes the offending input value.

    pydantic embeds the offending value into the message for validator-authored
    errors -- ``value_error`` / ``assertion_error`` from a custom
    ``field_validator`` / ``model_validator`` raising ``ValueError(f"...{v}...")``
    (a cross-field model validator may echo any field's value, and its ``loc`` is
    empty so the credential-name check cannot catch it). Such a message would
    reflect a mis-placed secret back to the (unauthenticated) caller. The check detects it
    by content: if the stringified input -- or, for a model-level error, any of
    the input mapping's values -- appears in the message, the message is echoing
    it. Value-free built-in messages (``missing``, ``int_parsing``,
    ``extra_forbidden``, and so on) do not match and are preserved.

    Args:
        error: A single ``ValidationError.errors()`` entry.

    Returns:
        ``True`` if the message contains the offending input value verbatim.
    """
    msg = error.get("msg")
    if not isinstance(msg, str) or not msg:
        return False
    raw_input = error.get("input")
    if isinstance(raw_input, dict):
        # A model-level (cross-field) validator error carries the input mapping
        # (loc == ()); scan its field values so an echoed value is caught even
        # though the credential-name check cannot fire on an empty loc. (pydantic
        # gives a scalar for a field error and this dict for a model error.)
        # safe_str, not str: the input is arbitrary caller data whose __str__
        # can raise, and this check runs inside error paths that must not
        # cascade. An unprintable value cannot have been interpolated into a
        # validator's f-string message either, so skipping it loses nothing.
        candidates = [safe_str(value) for value in cast("dict[Any, Any]", raw_input).values()]
    else:
        candidates = [safe_str(raw_input)]
    return any(text and text in msg for text in candidates)


def sanitize_validation_errors(
    errors: Sequence[Any], *, loc_prefix: Sequence[object] = ()
) -> list[dict[str, Any]]:
    """Build client error details without the original input, context or help URL.

    Each entry keeps only ``type``, ``loc`` and ``msg``. A message becomes ``[redacted]`` if the
    location mentions a credential or the message repeats a nonempty input value verbatim. For a
    dictionary input, the check compares the string form of each top-level value.

    Location strings that look like field names or Pydantic markers survive. Other strings become
    ``[redacted-key]``. Non-string components, including array indices, pass through. A short
    unknown key can still look like a field name.

    Args:
        errors: Entries from a Pydantic or FastAPI validation error's ``errors()`` method.
        loc_prefix: Trusted components to put before each location, such as ``("options",)``. The
            prefix participates in credential detection and is copied verbatim.

    Returns:
        A new list of dictionaries in the original order, with a list for each location.
    """
    prefix = list(loc_prefix)
    sanitized: list[dict[str, Any]] = []
    for raw in errors:
        error: dict[str, Any] = dict(raw)
        loc = prefix + loc_to_list(error.get("loc", ()))
        # Redact the message when (a) the field is credential-named, or (b) the
        # message echoes the offending input value. pydantic embeds the value in
        # the message for validator-authored errors (value_error / assertion_error,
        # including cross-field model_validators whose loc is empty), which would
        # otherwise leak a mis-placed secret into the unauthenticated error
        # surface; value-free built-in messages (missing, int_parsing,
        # extra_forbidden, and so on) are kept for usefulness.
        redact_msg = loc_is_credential(loc) or _msg_echoes_input(error)
        masked_loc = loc[: len(prefix)] + [
            _sanitize_loc_component(part) for part in loc[len(prefix) :]
        ]
        entry: dict[str, Any] = {
            "type": error.get("type"),
            "loc": masked_loc,
            "msg": _REDACTED if redact_msg else error.get("msg"),
        }
        sanitized.append(entry)
    return sanitized


def sanitized_validation_message(exc: ValidationError, *, prefix: str = "Invalid options") -> str:
    """Format field locations and messages without Pydantic's raw input display.

    Args:
        exc: Pydantic validation error.
        prefix: Trusted description of the operation that failed.

    Returns:
        The prefix and the results of :func:`sanitize_validation_errors` in a single string.
        Locations use dots between components and ``(root)`` for the whole model. The message can
        still contain line breaks from a validator.
    """
    parts: list[str] = []
    for entry in sanitize_validation_errors(exc.errors()):
        loc = ".".join(str(p) for p in entry["loc"]) or "(root)"
        # An entry can legitimately carry no message (defensive shapes); the
        # literal string "None" would read as message CONTENT.
        msg = entry["msg"] if entry["msg"] is not None else "(no message)"
        parts.append(f"{loc}: {msg}")
    joined = "; ".join(parts) or "invalid value"
    return f"{prefix}: {joined}"


def config_error_from_validation(
    exc: ValidationError, *, prefix: str = "Invalid configuration"
) -> ConfigError:
    """Build a configuration error with details suitable for field-level feedback.

    Args:
        exc: Error raised while validating an engine configuration.
        prefix: Trusted description of the failed operation.

    Returns:
        A :class:`~standard_asr.contract.exceptions.ConfigError` with a formatted message and
        sanitized entries in ``details``. If you raise it from the original exception, a normal
        traceback can still print the raw input.
    """
    return ConfigError(
        sanitized_validation_message(exc, prefix=prefix),
        details=sanitize_validation_errors(exc.errors()),
    )


def safe_str(value: object) -> str | None:
    """Try to convert a value to text while reporting another error.

    Args:
        value: Object to format.

    Returns:
        The result of ``str(value)``, or ``None`` if it raises an ``Exception``. The text receives
        no redaction.
    """
    try:
        return str(value)
    except Exception:
        return None


def _one_line(text: str) -> str:
    """Collapse a text to one bounded line.

    ``str.split()`` with no argument splits on every Unicode whitespace run --
    newlines, NEL, U+2028/U+2029 included -- so a multi-line exception message
    cannot forge additional records in a line-oriented log.

    Args:
        text: The raw text.

    Returns:
        A single-line, length-bounded string.
    """
    collapsed = " ".join(text.split())
    if len(collapsed) > _MAX_SUMMARY_CHARS:
        return collapsed[:_MAX_SUMMARY_CHARS] + "...[truncated]"
    return collapsed


def _chain_links(exc: BaseException) -> list[BaseException]:
    """Return the exception's ``cause``/``context`` chain, outermost first.

    Follows ``__cause__`` when set, else ``__context__`` -- so
    ``raise ... from None`` still exposes the suppressed context (suppression
    is a display choice; a wrapper that copied a ``ValidationError``'s text
    into its own message still has that error in ``__context__``). Bounded
    and cycle-safe.

    Args:
        exc: The outermost exception.

    Returns:
        Up to :data:`_MAX_CHAIN_LINKS` chain links, outermost first.
    """
    links: list[BaseException] = []
    seen: set[int] = set()
    node: BaseException | None = exc
    while node is not None and id(node) not in seen and len(links) < _MAX_CHAIN_LINKS:
        seen.add(id(node))
        links.append(node)
        node = node.__cause__ if node.__cause__ is not None else node.__context__
    return links


def chain_has_validation_error(exc: BaseException) -> bool:
    """Check the cause or context chain for a Pydantic validation error.

    Follow the explicit cause where present. Otherwise follow the context, even if ``raise ...
    from None`` suppressed its display. Stop at a repeated exception or after eight exceptions,
    including the one supplied.

    Args:
        exc: Exception at the start of the search.

    Returns:
        Whether a visited exception is a Pydantic ``ValidationError``. A separate context hidden
        by an explicit cause is outside the search.
    """
    return any(isinstance(link, ValidationError) for link in _chain_links(exc))


def safe_exception_summary(exc: BaseException) -> str:
    """Summarize an exception and its causes for an operator.

    The chain follows the rules in :func:`chain_has_validation_error`. For ordinary messages, the
    function collapses whitespace, marks truncation after 400 characters and withholds
    messages that copy a whole line from a validation error in the chain if the line has at least
    16 characters after trimming.

    A validation error uses :func:`sanitized_validation_message` instead. Its message can still
    contain short rejected keys, exceed the ordinary limit or span lines. Keep original inputs out
    of custom messages.

    Args:
        exc: Exception to describe, such as an engine failure wrapping a validation error.

    Returns:
        A string in order from the supplied exception to its causes, with type names and messages.
        A placeholder marks a failed conversion to text.
    """
    links = _chain_links(exc)
    # A wrapper may have copied a validation error verbatim. Check each original line
    # before collapsing whitespace. Reworded messages need care at the call site.
    echo_fragments = [
        line
        for link in links
        if isinstance(link, ValidationError)
        for line in str(link).splitlines()
        if len(line.strip()) >= 16
    ]
    parts: list[str] = []
    for link in links:
        name = type(link).__name__
        if isinstance(link, ValidationError):
            parts.append(sanitized_validation_message(link, prefix=name))
            continue
        rendered = safe_str(link)
        if rendered is None:
            parts.append(f"{name}: <exception str() failed>")
            continue
        if any(fragment in rendered for fragment in echo_fragments):
            parts.append(
                f"{name}: [message withheld: it interpolates the chained "
                "ValidationError, whose text echoes the offending input]"
            )
            continue
        text = _one_line(rendered)
        parts.append(f"{name}: {text}" if text else name)
    return " | caused by ".join(parts)


def log_exception_safely(log: logging.Logger, msg: str, *args: object) -> None:
    """Log the current exception at error level inside an exception handler.

    If :func:`chain_has_validation_error` finds a validation error, log
    :func:`safe_exception_summary` without a traceback. Otherwise log the full traceback. Without
    an active exception, log just the caller's message. Check that the message and its arguments
    are safe to print on every path.

    Args:
        log: Logger to write to.
        msg: Trusted message, optionally with percent-style placeholders.
        *args: Values for those placeholders. The function does not redact them.
    """
    exc = sys.exc_info()[1]
    if exc is None:
        log.error(msg, *args)
        return
    if chain_has_validation_error(exc):
        # Render the caller's message FIRST, then pass both halves as plain
        # %s arguments. Appending " | %s" to the caller's format string
        # changed its own %-contract on exactly the scrubbed path: a literal
        # % with no args started formatting (getMessage raised, the handler
        # dropped the record -- the scrubbed diagnostic lost), and a single
        # mapping argument stopped being a mapping. A malformed caller
        # format degrades to the unformatted message plus the args' repr --
        # never a lost record.
        try:
            rendered = msg % args if args else msg
        except Exception:  # noqa: BLE001 - a bad caller format must not lose the record
            rendered = f"{msg} {args!r}"
        log.error("%s | %s", rendered, safe_exception_summary(exc))
        return
    log.exception(msg, *args)


__all__ = [
    "chain_has_validation_error",
    "config_error_from_validation",
    "loc_is_credential",
    "loc_to_list",
    "log_exception_safely",
    "safe_exception_summary",
    "safe_str",
    "sanitize_validation_errors",
    "sanitized_validation_message",
]
