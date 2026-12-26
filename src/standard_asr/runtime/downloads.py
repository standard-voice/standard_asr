# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Check permission to download model files and choose where to store them.

Engines call :func:`allow_downloads` before each network transfer. The path helpers do not grant
permission to download. Only :func:`ensure_cache_dir` creates a directory.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# The download-policy contract: the literal values that enable / disable
# downloads. Anything else (including an empty string) is an unrecognized value
# and falls back to disabled (fail-closed) with a one-line log warning.
_DOWNLOAD_ENABLE_VALUES = frozenset({"1", "true", "yes"})
_DOWNLOAD_DISABLE_VALUES = frozenset({"0", "false", "no"})


def _env_override(env_var: str) -> str:
    """Read an environment path override, treating whitespace-only as unset.

    The single reading of the "is the override set" rule shared by the
    lazy-loading consumers (:func:`resolve_cache_dir` and
    :func:`resolve_download_root`), so the two can never drift on it.

    Args:
        env_var: The environment variable name.

    Returns:
        The stripped value, or ``""`` when unset or whitespace-only.
    """
    return (os.getenv(env_var) or "").strip()


def allow_downloads(env_var: str = "STANDARD_ASR_ALLOW_DOWNLOAD") -> bool:
    """Read the current permission to download inference artifacts.

    Check again before a later transfer, including one made by an underlying library. Engines may
    impose stricter limits. This setting does not govern requests to a remote transcription
    service.

    Args:
        env_var: Variable to read. Use the default to enforce the Standard ASR policy.

    Returns:
        ``True`` when the variable is absent or contains ``1``, ``true`` or ``yes``, ignoring case
        and surrounding whitespace. ``0``, ``false`` and ``no`` return ``False``. Any other value,
        including an empty string, logs a warning with that value and returns ``False``.
    """
    value = os.getenv(env_var)
    if value is None:
        return True
    normalized = value.strip().lower()
    if normalized in _DOWNLOAD_ENABLE_VALUES:
        return True
    if normalized not in _DOWNLOAD_DISABLE_VALUES:
        logger.warning(
            "%s=%r is not a recognized value; treating downloads as disabled "
            "(use 1/true/yes to enable or 0/false/no to disable).",
            env_var,
            value,
        )
    return False


def resolve_cache_dir(
    env_var: str = "STANDARD_ASR_MODEL_DIR", *, os_name: str | None = None
) -> Path:
    """Choose the Standard ASR cache directory without creating it.

    An override takes precedence. The function strips whitespace, expands a leading tilde and
    anchors a relative override to the current working directory. Blank values count as absent.

    On Windows, the default is ``standard-asr`` under ``LOCALAPPDATA``, or under
    ``~/AppData/Local`` if that variable is absent or empty. Elsewhere, the default is
    ``standard-asr`` under an absolute ``XDG_CACHE_HOME`` or under ``~/.cache``.

    Args:
        env_var: Variable that can override the entire path, including its last component.
        os_name: Value to use instead of ``os.name`` for the default. Only ``"nt"`` selects
            Windows. Paths still use the current system's syntax.

    Returns:
        The selected path. Its existence and permissions are unchecked.

    Raises:
        RuntimeError: The required home directory cannot be determined.
        OSError: A relative override requires an unavailable working directory.
    """
    override = _env_override(env_var)
    if override:
        path = Path(override).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        return path

    name = os_name if os_name is not None else os.name

    if name == "nt":
        local_app_data = os.getenv("LOCALAPPDATA")
        # LOCALAPPDATA (non-roaming) is the correct class for large weights. Its
        # standard location is ~/AppData/Local; derive that when the variable is
        # absent rather than falling back to the roaming %APPDATA% or ~/.cache.
        root = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
        return root / "standard-asr"

    xdg_cache_home = os.getenv("XDG_CACHE_HOME")
    if xdg_cache_home:
        xdg_path = Path(xdg_cache_home)
        # XDG spec: a relative XDG_CACHE_HOME is invalid and must be ignored.
        if xdg_path.is_absolute():
            return xdg_path / "standard-asr"
    return Path.home() / ".cache" / "standard-asr"


def resolve_download_root(
    explicit: Path | None = None, *, has_library_default: bool = False
) -> Path | None:
    """Choose a directory for one engine, preserving its native cache when possible.

    Args:
        explicit: Configured directory. A leading tilde expands, but a relative path stays
            relative.
        has_library_default: Set to ``True`` if the underlying library has a cache of its own.
            Pass the resulting ``None`` through when that selects the library's default.

    Returns:
        The explicit path if supplied, then the directory in ``STANDARD_ASR_MODEL_DIR`` if
        it contains a path. Otherwise return ``None`` for a native cache or the platform
        default from :func:`resolve_cache_dir`. No directory is created.

    Raises:
        RuntimeError: A required home directory cannot be determined.
        OSError: A relative environment override requires an unavailable working directory.
    """
    if explicit is not None:
        return explicit.expanduser()
    if _env_override("STANDARD_ASR_MODEL_DIR"):
        return resolve_cache_dir()
    if has_library_default:
        return None
    return resolve_cache_dir()


def ensure_cache_dir(
    env_var: str = "STANDARD_ASR_MODEL_DIR", *, os_name: str | None = None
) -> Path:
    """Create the Standard ASR cache directory and any missing parents.

    Args:
        env_var: Variable to read for a path override, as in :func:`resolve_cache_dir`.
        os_name: Platform for choosing the default, as in :func:`resolve_cache_dir`.

    Returns:
        The selected directory, even if it already existed. This does not test write access.

    Raises:
        OSError: Resolving the path or creating the directory fails, for example because a file
            already occupies the path.
        RuntimeError: A required home directory cannot be determined.
    """
    cache_dir = resolve_cache_dir(env_var=env_var, os_name=os_name)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


__all__ = [
    "allow_downloads",
    "ensure_cache_dir",
    "resolve_cache_dir",
    "resolve_download_root",
]
