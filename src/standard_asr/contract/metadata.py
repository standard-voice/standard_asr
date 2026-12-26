# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Describe model files and other persistent resources before engine construction.

Read ``declared_metadata.artifacts`` on the engine class to learn what the preset may need. Ask a
configured engine for ``artifact_status()`` to find out whether a particular request has what it
needs now.
"""

from __future__ import annotations

from typing import Final, cast

from pydantic import BaseModel, ConfigDict, JsonValue, model_validator

from standard_asr.contract._json_extra import JsonExtraModel


class ArtifactDeclaration(BaseModel):
    """State which ways of obtaining artifacts are possible for this preset.

    Each flag covers all supported configurations and requests. An engine that needs files
    supplied by an operator can set ``applicable=True`` with both acquisition flags false. For a
    preset that never needs separate artifacts, use :data:`NO_ARTIFACT_LIFECYCLE`.

    Attributes:
        applicable: At least one supported request depends on a separate persistent resource.
        supports_explicit_acquisition: In at least one context, the engine can obtain artifacts on
            request before inference.
        may_acquire_during_inference: At least one inference path can obtain missing artifacts.
            The download policy still applies.

    Raises:
        ValidationError: A flag is missing or invalid, a field is unknown or either acquisition
            flag is true while ``applicable`` is false.
    """

    # ``revalidate_instances`` for the reason given on the artifact models
    # (``ArtifactAction``): pydantic accepts an existing instance verbatim at
    # every validation boundary, so a ``model_copy(update=...)`` declaration
    # whose fields never met a validator -- the obvious way to derive a
    # variant of a template declaration -- would cross ``model_validate`` and
    # nested construction unchallenged. Re-validating applies the model's own
    # construction semantics to the stored values wherever the declaration is
    # validated again (the runtime template does so before gating on it).
    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    applicable: bool
    supports_explicit_acquisition: bool
    may_acquire_during_inference: bool

    @model_validator(mode="after")
    def _acquisition_paths_require_applicability(self) -> ArtifactDeclaration:
        """Reject acquisition behavior without an applicable lifecycle.

        Returns:
            The validated declaration.

        Raises:
            ValueError: If either acquisition path is declared while the
                artifact lifecycle is not applicable.
        """
        if not self.applicable and (
            self.supports_explicit_acquisition or self.may_acquire_during_inference
        ):
            raise ValueError(
                "supports_explicit_acquisition and may_acquire_during_inference "
                "must be false when applicable is false."
            )
        return self


NO_ARTIFACT_LIFECYCLE: Final = ArtifactDeclaration(
    applicable=False,
    supports_explicit_acquisition=False,
    may_acquire_during_inference=False,
)
"""Authored declaration for a model with no inference-artifact lifecycle."""


class DeclaredEngineMetadata(JsonExtraModel):
    """Operational information available on the engine class.

    The model preserves additional sections so a reader can handle a newer declaration. Use
    strings for keys at every level and JSON values for the contents, including finite numbers.

    Attributes:
        artifacts: Required even for presets without model files. For those presets, check whether
            any other resources make the declaration applicable.

    Raises:
        ValidationError: The artifact declaration is missing or invalid, or an additional section
            has keys or values outside the JSON rules.
    """

    artifacts: ArtifactDeclaration

    def to_protocol_dict(self) -> dict[str, JsonValue]:
        """Validate the declaration again and produce the metadata document for clients.

        A copy made with ``model_copy(update=...)`` can contain unchecked values. Call this method
        before publishing metadata, as the reference server does for ``GET /v1/metadata/{model}``.

        Returns:
            A JSON-compatible dictionary with all sections, including unknown ones.

        Raises:
            ValidationError: The exported fields fail metadata validation.
        """
        # ``warnings=False`` on the intermediate dump only: serializing a
        # section that is not its declared type emits a pydantic serializer
        # warning, and a caller running with warnings-as-errors would get that
        # warning instead of the ValidationError this method promises. The
        # warning carries no information the re-validation below does not, and
        # suppressing it per call keeps the failure one deterministic type
        # without touching global warning state from a threaded server.
        validated = type(self).model_validate(self.model_dump(mode="python", warnings=False))
        return cast("dict[str, JsonValue]", validated.model_dump(mode="json"))


__all__ = [
    "ArtifactDeclaration",
    "DeclaredEngineMetadata",
    "NO_ARTIFACT_LIFECYCLE",
]
