# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the spelling of an engine ID or model name.

These functions validate one part of a key at a time. Use :func:`parse_entrypoint_name` to parse a
lookup key and get its canonical engine ID.
"""

from __future__ import annotations

import logging
import re

from standard_asr.contract.exceptions import EntrypointValidationError

logger = logging.getLogger(__name__)

_ENGINE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*\Z")
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+%:-]*\Z")


def validate_engine_id(engine_id: str) -> None:
    """Check a declared engine ID before normalization.

    Args:
        engine_id: Start with a lowercase ASCII letter or digit. Subsequent characters can also
            include ``.``, ``_`` and ``-``. Both ``my_engine`` and ``my-engine`` pass. Discovery
            routes them to the same ID.

    Raises:
        EntrypointValidationError: If the ID is empty or the spelling is invalid, including
            uppercase letters.
    """
    if engine_id == "":
        raise EntrypointValidationError("engine_id must not be empty.")
    if "/" in engine_id:
        raise EntrypointValidationError(f"engine_id must not contain '/' (got {engine_id!r})")
    if not _ENGINE_ID_RE.match(engine_id):
        raise EntrypointValidationError(
            f"engine_id {engine_id!r} is invalid: it must start with a "
            "lowercase ASCII letter or digit and may continue with lowercase "
            "ASCII letters, digits, '.', '_', and '-'."
        )


def validate_model_name(model_name: str) -> None:
    """Check the case-sensitive preset name after the slash in a model key.

    Args:
        model_name: Start with an ASCII letter or digit. Subsequent characters can also include
            ``.``, ``_``, ``+``, ``%``, ``:`` and ``-``. An empty name selects the default preset
            and logs a warning.

    Raises:
        EntrypointValidationError: If a nonempty name has an invalid spelling.
    """
    if model_name == "":
        logger.warning(
            "model_name is empty for a standard_asr.models entry point. "
            "Empty names are allowed but discouraged; document the default clearly."
        )
        return
    if "/" in model_name:
        raise EntrypointValidationError(f"model_name must not contain '/' (got {model_name!r})")
    if not _MODEL_NAME_RE.match(model_name):
        raise EntrypointValidationError(
            f"model_name {model_name!r} is invalid: it must start with an "
            "ASCII letter or digit and may continue with ASCII letters, "
            "digits, '.', '_', '+', '%', ':', and '-'."
        )
