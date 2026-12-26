# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the value a synchronous engine method returned.

An engine can accidentally return a coroutine or the wrong kind of object. For example,
``supports()`` must return a Boolean. Treating any nonempty string as true would turn ``"no"``
into a claim of support.

Call :func:`require_sync_result` to raise an engine error or :func:`sync_result_defect` to collect
a finding for a report. Both functions take the result of a call. Neither catches exceptions the
method raised before returning.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Coroutine
from typing import Any, Literal, cast

from standard_asr.contract.exceptions import EngineContractError

__all__ = [
    "SyncDefectKind",
    "SyncResultDefect",
    "require_sync_result",
    "safe_class_name",
    "safe_type_name",
    "sync_result_defect",
]

#: Fixed placeholder for a type whose metadata name cannot be safely rendered.
#: A name that does not conform to the identifier grammar below carries no
#: diagnostic value anyway (a real type's name identifies it), so degrading to
#: this loses nothing and denies the smuggling channel entirely.
_UNNAMEABLE_TYPE = "<unnameable type>"

#: Upper bound on a rendered metadata name's length. A pathological
#: ``type("A"*100000, (), {})`` must not amplify into an unbounded error
#: message; past this the name is refused (placeholder), never truncated into
#: a still-huge fragment.
_MAX_TYPE_NAME_CHARS = 200

#: The interpreter's OWN getset descriptors for a type's metadata names.
#: Reading a name THROUGH these (``descriptor.__get__(cls)``) reads the stored
#: C-level slot directly, bypassing a metaclass ``__getattribute__`` /
#: ``property`` that would otherwise hand back attacker-chosen text (or run
#: author code) on every ``cls.__name__`` read.
_TYPE_NAME_DESCRIPTOR = type.__dict__["__name__"]
_TYPE_QUALNAME_DESCRIPTOR = type.__dict__["__qualname__"]
_TYPE_MODULE_DESCRIPTOR = type.__dict__["__module__"]


def _conforms_to_name_grammar(value: str, *, dotted: bool) -> bool:
    """Return whether a metadata name is a safe identifier / qualified name.

    A legitimate type name is a Python identifier; a ``__qualname__`` is
    dot-separated identifiers with optional ``<locals>`` segments (a class
    defined inside a function); a ``__module__`` is dot-separated identifiers.
    Requiring this grammar rejects, in one test, every smuggling vector the
    bare reads admitted: newlines and other ``str.splitlines`` boundaries
    (which forge a second log/report record), C0/C1 control characters, and
    arbitrary payload text (spaces, credential punctuation) -- none of which
    can appear in an identifier -- while accepting every genuine name verbatim.

    Args:
        value: The already-length-checked, exact-``str`` name.
        dotted: Whether ``.`` separators are allowed (``__qualname__`` /
            ``__module__``); ``False`` for a bare ``__name__``.

    Returns:
        ``True`` if every segment is an identifier (or the ``<locals>``
        marker), ``False`` otherwise.
    """
    segments = value.split(".") if dotted else [value]
    return all(segment == "<locals>" or segment.isidentifier() for segment in segments)


def _canonical_metadata_name(descriptor: Any, cls: type, *, dotted: bool) -> str | None:
    """Read one type-metadata name safely, or ``None`` if it is unrenderable.

    Reads through the interpreter's own getset ``descriptor`` (bypassing a
    metaclass dispatch), then accepts the result only when it is an EXACT
    ``str`` (a ``str`` subclass could carry a hostile ``__str__``), within
    :data:`_MAX_TYPE_NAME_CHARS`, and conforming to the identifier grammar
    (:func:`_conforms_to_name_grammar`). Any failure yields ``None`` -- the
    caller renders its own fixed placeholder -- so no engine-fabricated name
    can carry a line boundary, control character, or payload text into a
    diagnostic surface.

    Args:
        descriptor: The interpreter getset descriptor to read through.
        cls: The type whose name is read (``type(value)``, unspoofable).
        dotted: Whether the name may contain ``.`` separators.

    Returns:
        The validated name, or ``None`` when it cannot be safely rendered.
    """
    try:
        raw = descriptor.__get__(cls)
    except BaseException:  # noqa: BLE001 - the boundary must stay total  # pragma: no cover
        # Reading the interpreter's own getset slot on a real type does not
        # raise; kept as containment so the namer is total even if some
        # exotic type made even this read fail.
        return None
    if type(raw) is not str or not raw or len(raw) > _MAX_TYPE_NAME_CHARS:
        return None
    if not _conforms_to_name_grammar(raw, dotted=dotted):
        return None
    return raw


#: Appended when containing a stray coroutine ran the plugin's own cleanup
#: code and that code raised. Fixed text, never the cleanup exception's own
#: message: the primary diagnosis is what the caller must act on, and a
#: cleanup message is plugin-authored text this module does not vet.
_CLEANUP_FAILED = " (its cleanup also raised)"

#: A synchronous call returned an awaitable, returned a value of the wrong type, or could not be
#: checked safely. All three outcomes violate the contract.
SyncDefectKind = Literal["awaitable", "wrong_type", "unclassifiable"]


@dataclasses.dataclass(frozen=True)
class SyncResultDefect:
    """Describe a return value that violates the contract for a synchronous method.

    Use ``kind`` to decide how to handle the problem. For a message, combine the method name with
    ``str(defect)``. Inspecting the object again can fail for the same reason as the original
    check.

    Attributes:
        kind: ``"awaitable"``, ``"wrong_type"`` or ``"unclassifiable"``.
        clause: Text such as ``"returned str, not bool"``. The check can name types but never
            includes ``repr(value)``.
    """

    kind: SyncDefectKind
    clause: str

    def __str__(self) -> str:
        """Return the message fragment in ``clause``."""
        return self.clause


def safe_type_name(value: object) -> str:
    """Name a value's type for a diagnostic.

    Args:
        value: Object whose type you want to name. For a class, this names the metaclass. Use
            :func:`safe_class_name` to name the class itself.

    Returns:
        The short name of the type or ``"<unnameable type>"`` if the name fails the checks in
        :func:`safe_class_name`. The function never formats the value itself.
    """
    return safe_class_name(type(value))


def safe_class_name(cls: type) -> str:
    """Read the short name stored on a class without calling its metaclass's attribute lookup.

    Args:
        cls: Class to name.

    Returns:
        The name if it is a plain string of at most 200 characters and is a Python identifier or
        ``"<locals>"``. If the name is missing, unreadable or invalid, the result is
        ``"<unnameable type>"``.
    """
    return _canonical_metadata_name(_TYPE_NAME_DESCRIPTOR, cls, dotted=False) or _UNNAMEABLE_TYPE


def _qualified_type_name(value: object) -> str | None:
    """Name a value's type with its module, never raising.

    Reads BOTH the module and the qualified name through the interpreter's
    getset descriptors (past metaclass dispatch), validating each against the
    identifier grammar (:func:`_canonical_metadata_name`), so this
    disambiguation surface cannot itself become a smuggling channel -- a
    forged ``__module__`` / ``__qualname__`` carrying a line boundary or
    payload never reaches the message.

    Args:
        value: The value whose type is being named.

    Returns:
        ``module.qualname`` when both are safe names, or ``None`` when either
        is unrenderable -- the caller renders its own fallback, because
        falling back to the bare ``__name__`` HERE could re-emit the exact
        name collision the qualification exists to disambiguate ("returned
        bool, not bool").
    """
    cls = type(value)
    module = _canonical_metadata_name(_TYPE_MODULE_DESCRIPTOR, cls, dotted=True)
    qualname = _canonical_metadata_name(_TYPE_QUALNAME_DESCRIPTOR, cls, dotted=True)
    if module is None or qualname is None:
        return None
    return f"{module}.{qualname}"


def _close_coroutine(value: object) -> bool:
    """Close a stray coroutine, containing whatever its cleanup runs.

    Closing throws ``GeneratorExit`` into a SUSPENDED coroutine, which runs
    its ``finally`` blocks -- arbitrary plugin code, on this thread. That
    code can raise, and it did: an escaping cleanup error replaced the
    ``EngineContractError`` this boundary exists to produce, handing fault
    ownership back to whatever caught it next (and carrying the plugin's own
    text into surfaces the boundary deliberately keeps free of it).

    Containment, not avoidance: closing is still right (an unclosed
    coroutine surfaces as a never-awaited ``RuntimeWarning`` that pollutes
    every run under warnings-as-errors). The cleanup outcome is REPORTED
    rather than swallowed, so an engine author sees that their teardown
    failed too.

    Args:
        value: The coroutine to close.

    Returns:
        ``True`` when cleanup completed, ``False`` when it raised.
    """
    try:
        cast("Coroutine[Any, Any, Any]", value).close()
    except BaseException:  # noqa: BLE001 - a plugin's finally must not win
        return False
    return True


def _pinned_names(expected_type: type | tuple[type, ...]) -> str:
    """Render the pinned return type names for an error message.

    Args:
        expected_type: The pinned type, or a tuple of acceptable types.

    Returns:
        A ``" / "``-joined display string; ``NoneType`` renders as ``"None"``
        so a require-``None`` member (``prepare()``) reads naturally.
    """
    types = expected_type if isinstance(expected_type, tuple) else (expected_type,)
    return " / ".join("None" if t is type(None) else t.__name__ for t in types)


def sync_result_defect(
    value: object,
    *,
    expected_type: type | tuple[type, ...] | None = None,
) -> SyncResultDefect | None:
    """Report a problem with a synchronous result, if any.

    An awaitable always fails, even if it matches the expected type. The check tries to close a
    coroutine. If cleanup raises, the report still identifies the awaitable and mentions the
    cleanup failure. The check never awaits the value or cancels a future.

    Args:
        value: Return value to inspect.
        expected_type: Class or tuple of classes for an ``isinstance`` check. Use ``None`` to
            check only for an awaitable. Use ``type(None)`` to require the method to return
            ``None``.

    Returns:
        ``None`` if the check passes. Otherwise a :class:`SyncResultDefect` identifies an
        awaitable, a type mismatch or a value that raised during inspection. Two different classes
        can have the same name. In that case the report tries to include the actual class's module
        and qualified name.
    """
    try:
        awaitable = inspect.isawaitable(value)
    except BaseException:  # noqa: BLE001 - hostile metadata; the verdict must survive
        return SyncResultDefect(
            "unclassifiable",
            "returned a value that could not be safely classified for synchronicity "
            "(inspection raised)",
        )
    if awaitable:
        # The diagnosis is decided before any cleanup runs.
        clause = "returned an awaitable (async def?)"
        try:
            closable = inspect.iscoroutine(value)
        except BaseException:  # noqa: BLE001 - unclosable metadata  # pragma: no cover
            # A REAL coroutine cannot fail this check (its type exposes no
            # ``__class__`` hook), so this arm needs an object that passes
            # the awaitable probe and breaks the coroutine one in between --
            # kept as containment rather than reached in tests.
            closable = False  # pragma: no cover
        if closable and not _close_coroutine(value):
            return SyncResultDefect("awaitable", clause + _CLEANUP_FAILED)
        return SyncResultDefect("awaitable", clause)
    if expected_type is not None:
        try:
            type_matches = isinstance(value, expected_type)
        except BaseException:  # noqa: BLE001 - hostile metadata; fail closed, never raise
            return SyncResultDefect(
                "unclassifiable",
                "returned a value whose type could not be safely checked (inspection raised)",
            )
        if not type_matches:
            pinned = _pinned_names(expected_type)
            actual = safe_type_name(value)
            if actual in pinned.split(" / "):
                # A bare-name collision (for example, numpy 2.x's ``bool_`` displays
                # as "bool") would render the self-contradictory "returned
                # bool, not bool"; qualify the actual type so the clause
                # stays explicit. The qualification reads can fail too --
                # never fall back to the colliding bare name.
                actual = _qualified_type_name(value) or f"{actual} (module/qualname unreadable)"
            return SyncResultDefect("wrong_type", f"returned {actual}, not {pinned}")
    return None


def require_sync_result(
    value: object,
    member: str,
    *,
    expected_type: type | tuple[type, ...] | None = None,
) -> None:
    """Raise an engine error if a synchronous method returned an invalid result.

    Uses :func:`sync_result_defect`, including its handling of stray coroutines. Keep the original
    value if you need it after the check.

    Args:
        value: Return value to inspect.
        member: Method name to include in the error, such as ``"supports"``.
        expected_type: Class or tuple of classes to accept. Omit it to check only for an
            awaitable. Pass ``type(None)`` for a method that must return ``None``.

    Raises:
        EngineContractError: The value is awaitable, has the wrong type or could not be checked.
            Report the error to the plugin author.
    """
    defect = sync_result_defect(value, expected_type=expected_type)
    if defect is None:
        return
    expectation = f" returning {_pinned_names(expected_type)}" if expected_type is not None else ""
    raise EngineContractError(
        f"{member} {defect.clause}. The StandardASR protocol pins {member} as a "
        f"SYNCHRONOUS member{expectation} (async behavior lives in "
        "transcribe_async and inside the returned session). This is an "
        "engine/plugin bug, not a caller error -- report it to the engine's "
        "author."
    )
