# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Describe the bytes that an application feeds to a streaming session.

Each frame uses the same encoding, sample rate and channel count. A raw frame carries no header,
so the application supplies :class:`AudioFormat` once when it opens the session.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import PydanticCustomError


class AudioFormat(BaseModel):
    """Declare the format of every audio frame in one streaming session.

    A format can be valid on its own and still fail when you open a session. The engine must
    accept the sample rate and, if it lists ``wire_encodings``, the encoding. The standard
    streaming interface accepts mono frames only. Convert the audio before sending it.

    Attributes:
        encoding: Encoding name. The model strips surrounding whitespace and converts it to
            lowercase. Use ``"pcm_s16le"`` for signed 16-bit little-endian PCM.
        sample_rate: Samples per second, in Hz. Must be positive.
        channels: Number of interleaved channels. The model accepts any positive value. Supply one
            channel for streaming.

    Raises:
        ValidationError: If the encoding is blank, the rate or channel count is below one, a
            required field is missing, or a field fails validation.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    encoding: str = Field(
        ...,
        description="Wire encoding of the PCM frames (for example, 'pcm_s16le', 'mulaw').",
    )
    sample_rate: int = Field(..., gt=0, description="Sample rate in Hz.")
    channels: int = Field(default=1, gt=0, description="Number of channels.")

    @field_validator("encoding")
    @classmethod
    def _normalize_encoding(cls, value: str) -> str:
        """Use the same spelling for the request and the engine's encoding list.

        Args:
            value: Encoding name from the application.

        Returns:
            The name in lowercase without surrounding whitespace.

        Raises:
            ValueError: If the name is blank.
        """
        cleaned = value.strip().lower()
        if not cleaned:
            raise PydanticCustomError("standard_asr_encoding_blank", "encoding must not be blank.")
        return cleaned


__all__ = ["AudioFormat"]
