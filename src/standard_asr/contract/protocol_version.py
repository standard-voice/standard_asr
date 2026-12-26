# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the protocol version an engine declares in ``properties.protocol_version``.

Use :func:`parse_protocol_version` to read a version, :func:`require_supported_protocol` to check
compatibility and :func:`require_protocol_feature` to check a particular part of the protocol. The
package version identifies a software release and can differ from the protocol version.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, cast

from standard_asr.contract.exceptions import ProtocolCompatibilityError

CURRENT_PROTOCOL_VERSION: Final = "0.2.0"
"""Version of the protocol this core implements.

An engine declares the version it implements. Copying this value at import time would claim
support for any new rule as soon as a user upgraded the core.
"""

SUPPORTED_PROTOCOL_MAJOR: Final = 0
"""Major version the core accepts. For major zero, the minor must also match."""

PROTOCOL_FEATURE_ARTIFACT_LIFECYCLE: Final = "artifact_lifecycle"
"""Key for the protocol methods that check and acquire artifacts."""

PROTOCOL_FEATURE_MINIMUMS: Mapping[str, str] = MappingProxyType(
    {PROTOCOL_FEATURE_ARTIFACT_LIFECYCLE: "0.2.0"}
)
"""Minimum protocol version an engine needs for each feature within the supported major.

The first stable release sets the minimum to ``1.0.0`` for features it retains from major zero.
Use these values for compatibility checks. To find the first release of a feature, check the
release history.
"""

_PROTOCOL_VERSION_PATTERN = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
#: Largest permitted major, minor or patch value. The unsigned 32-bit limit keeps comparisons
#: exact across implementations.
MAX_PROTOCOL_VERSION_COMPONENT: Final = 4_294_967_295

#: Length of the largest canonical token (``4294967295.4294967295.4294967295``,
#: 32 characters): any longer value breaks the syntax or the component bound,
#: so the parser can refuse it before running the grammar or converting digits.
_MAX_PROTOCOL_VERSION_LENGTH: Final = len(".".join([str(MAX_PROTOCOL_VERSION_COMPONENT)] * 3))


def parse_protocol_version(protocol_version: str) -> tuple[int, int, int]:
    """Read a protocol version without checking whether this core supports it.

    Args:
        protocol_version: Three decimal numbers separated by periods. Use ASCII digits and omit
            leading zeros. Whitespace and release suffixes are invalid.

    Returns:
        The major, minor and patch numbers, in order.

    Raises:
        ValueError: The syntax is invalid, a number exceeds :data:`MAX_PROTOCOL_VERSION_COMPONENT`
            or the string exceeds the length of the largest valid version.
    """
    if len(protocol_version) > _MAX_PROTOCOL_VERSION_LENGTH:
        # A token this long may still match the grammar (a 33-digit major
        # does), so the reason names the bound it certainly breaks rather
        # than blaming the syntax.
        raise ValueError(
            f"protocol_version is longer than {_MAX_PROTOCOL_VERSION_LENGTH} characters, "
            "the length of the largest canonical MAJOR.MINOR.PATCH whose components "
            f"stay within {MAX_PROTOCOL_VERSION_COMPONENT}."
        )
    match = _PROTOCOL_VERSION_PATTERN.fullmatch(protocol_version)
    if match is None:
        raise ValueError("protocol_version must use canonical MAJOR.MINOR.PATCH syntax.")
    parsed = tuple(int(component) for component in match.groups())
    if any(component > MAX_PROTOCOL_VERSION_COMPONENT for component in parsed):
        raise ValueError(
            "protocol_version components must not exceed "
            f"{MAX_PROTOCOL_VERSION_COMPONENT} (the 32-bit cross-language bound)."
        )
    return cast("tuple[int, int, int]", parsed)


def _remediation(declared: tuple[int, int, int], current: tuple[int, int, int]) -> str:
    """Return the direction-aware remediation sentence for a version mismatch.

    Args:
        declared: Parsed version the engine declares.
        current: Parsed version this core implements.

    Returns:
        An actionable instruction matching the mismatch direction.
    """
    if declared[:2] > current[:2]:
        return (
            "Upgrade the core, or install a plugin release that declares "
            f"protocol {current[0]}.{current[1]}."
        )
    return "Upgrade the plugin."


def require_supported_protocol(protocol_version: str) -> None:
    """Check whether the core can use the engine's protocol version.

    The major versions must match. Within major zero the minor versions must also match because a
    new minor can change existing behavior. This check accepts any patch in the supported series.
    Use :func:`require_protocol_feature` when a feature needs a particular minimum version.

    Args:
        protocol_version: Version declared by the engine.

    Raises:
        ProtocolCompatibilityError: The version is malformed or incompatible. The exception
            carries the original declaration in ``protocol_version``.
    """
    try:
        declared = parse_protocol_version(protocol_version)
    except (TypeError, ValueError) as exc:
        # Preserve the parser's specific reason: a canonical-looking token
        # over the u32 component bound would otherwise be blamed on its
        # syntax, which is exactly what is NOT wrong with it. Parser
        # messages are this module's own fixed strings (a TypeError names
        # only the offending type), so embedding them echoes no input.
        raise ProtocolCompatibilityError(
            f"The engine declares an invalid protocol_version: {exc}",
            protocol_version=protocol_version,
        ) from exc

    current = parse_protocol_version(CURRENT_PROTOCOL_VERSION)
    if declared[0] != SUPPORTED_PROTOCOL_MAJOR:
        raise ProtocolCompatibilityError(
            f"Engine protocol {protocol_version!r} cannot be used by a core "
            f"that supports protocol major {SUPPORTED_PROTOCOL_MAJOR} (this "
            f"core implements {CURRENT_PROTOCOL_VERSION}). " + _remediation(declared, current),
            protocol_version=protocol_version,
        )
    if declared[0] == 0 and declared[:2] != current[:2]:
        raise ProtocolCompatibilityError(
            f"Engine protocol {protocol_version!r} is outside the supported "
            f"pre-stable line {current[0]}.{current[1]}. Within protocol "
            "major 0 each minor may change the contract incompatibly, so the "
            "core supports exactly one 0.MINOR line. " + _remediation(declared, current),
            protocol_version=protocol_version,
        )


def require_protocol_feature(protocol_version: str, feature: str) -> None:
    """Check whether an engine's protocol version includes a feature.

    The function looks up the feature first. It then calls :func:`require_supported_protocol` and
    compares all three version numbers against the minimum. A matching version alone cannot tell
    you whether a model supports a particular option.

    Args:
        protocol_version: Version declared by the engine.
        feature: Key in :data:`PROTOCOL_FEATURE_MINIMUMS`.

    Raises:
        ValueError: The feature is unknown to this core.
        ProtocolCompatibilityError: The version is malformed, incompatible or too old for the
            feature. In the last case the exception also names ``feature`` and
            ``required_protocol_version``.
    """
    try:
        required_version = PROTOCOL_FEATURE_MINIMUMS[feature]
    except KeyError as exc:
        raise ValueError(f"Unknown protocol feature {feature!r}.") from exc

    require_supported_protocol(protocol_version)
    declared = parse_protocol_version(protocol_version)
    required = parse_protocol_version(required_version)
    if declared < required:
        raise ProtocolCompatibilityError(
            f"Feature {feature!r} requires protocol {required_version} or later "
            f"within major {SUPPORTED_PROTOCOL_MAJOR}; the engine declares "
            f"{protocol_version}. Upgrade the plugin to a release that "
            f"implements protocol {required_version} or later.",
            protocol_version=protocol_version,
            feature=feature,
            required_protocol_version=required_version,
        )


__all__ = [
    "CURRENT_PROTOCOL_VERSION",
    "MAX_PROTOCOL_VERSION_COMPONENT",
    "PROTOCOL_FEATURE_ARTIFACT_LIFECYCLE",
    "PROTOCOL_FEATURE_MINIMUMS",
    "SUPPORTED_PROTOCOL_MAJOR",
    "parse_protocol_version",
    "require_protocol_feature",
    "require_supported_protocol",
]
