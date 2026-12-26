# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Write a WAV recording from floating-point samples.

Use :func:`encode_array_to_wav_bytes` for a mono file in memory. Use :func:`save_wav` to write the
original channels to disk. Both use the signed 16-bit conversion in :func:`to_int16_pcm`. Convert
``float16`` samples to ``float32`` first to avoid overflow at full scale.
"""

from __future__ import annotations

import io
import logging
import os
import wave
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from standard_asr.audio.wire import require_float_waveform, to_int16_pcm
from standard_asr.contract.exceptions import AudioProcessingError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WavEncodeResult:
    """Inspect the encoded file and any changes made to the samples.

    Args:
        data: Complete mono WAV file, including the header.
        sample_rate: Rate in Hz written to the file.
        downmixed: Whether the encoder averaged multiple channels.
        sanitized_non_finite: Number of mono samples that needed NaN or infinity replacement after
            any channel mixing. Two bad input samples in one frame can contribute just one to this
            count.
    """

    data: bytes
    sample_rate: int
    downmixed: bool
    sanitized_non_finite: int


def encode_array_to_wav_bytes(
    audio: NDArray[np.floating],
    sample_rate: int,
    *,
    max_file_size: int | None = None,
) -> WavEncodeResult:
    """Encode a waveform as a mono WAV file in memory.

    For multichannel input the encoder averages each frame's channels before quantizing. A
    one-column array counts as mono. No temporary file is created.

    Args:
        audio: Floating-point amplitudes with shape ``(frames,)`` or ``(frames, channels)``.
            Prefer ``float32`` in ``[-1, 1]``.
        sample_rate: Actual sample rate in Hz. This function does not resample.
        max_file_size: Maximum bytes in the complete file, including the header. The check runs
            after encoding. It cannot limit peak memory.

    Returns:
        A :class:`WavEncodeResult` containing the file, rate, channel conversion flag and count of
        replaced samples.

    Raises:
        AudioProcessingError: If the rate is below one, the input has a non-floating dtype, is
            empty or has the wrong number of dimensions, or the encoded file exceeds the limit.
    """
    if sample_rate <= 0:
        raise AudioProcessingError(f"sample_rate must be > 0, got {sample_rate}")
    array = require_float_waveform(audio)
    if array.size == 0:
        raise AudioProcessingError("Cannot encode empty audio array.")
    if array.ndim == 1:
        downmixed = False
        mono = array
    elif array.ndim == 2:
        downmixed = array.shape[1] > 1
        mono = array.mean(axis=1) if downmixed else array.reshape(-1)
    else:
        raise AudioProcessingError("Audio must be 1D (mono) or 2D (multi-channel).")

    pcm, sanitized_non_finite = to_int16_pcm(mono)
    # Serialize explicitly little-endian: WAV defines 16-bit PCM as LE, but
    # ``tobytes()`` uses the array's NATIVE byte order. On a big-endian host that
    # would silently emit byte-swapped samples under an LE-declaring header
    # (the canonical form is WAV/16-bit PCM LE). ``<i2`` pins the contract.
    frames = pcm.astype("<i2").tobytes()

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 2 bytes = 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(frames)
    data = buffer.getvalue()

    if max_file_size is not None and len(data) > max_file_size:
        raise AudioProcessingError(
            f"Encoded audio is {len(data)} bytes, which exceeds the engine's "
            f"max_file_size of {max_file_size} bytes. Provide a shorter clip or "
            "use an engine without this limit."
        )

    return WavEncodeResult(
        data=data,
        sample_rate=sample_rate,
        downmixed=downmixed,
        sanitized_non_finite=sanitized_non_finite,
    )


def save_wav(
    audio: NDArray[np.floating],
    path: str | os.PathLike[str],
    sample_rate: int = 16000,
) -> None:
    """Write a 16-bit PCM WAV file, replacing the file at the supplied path.

    The writer preserves the number of channels. It clips samples outside ``[-1, 1]`` and replaces
    non-finite values without returning a count. An empty one-dimensional array writes a file with
    zero frames.

    Args:
        audio: Floating-point amplitudes, preferably ``float32``. Use shape ``(frames,)`` for mono
            or ``(frames, channels)`` with at least one channel.
        path: Destination in an existing directory.
        sample_rate: Actual sample rate in Hz. This value goes into the header without resampling.

    Raises:
        AudioProcessingError: If the rate is below one, the samples have a non-floating dtype or
            the input has neither one nor two dimensions.
        ValueError: If the input has a channel dimension of length zero.
        OSError: If the file cannot be opened or written.
    """
    if sample_rate <= 0:
        raise AudioProcessingError(f"sample_rate must be > 0, got {sample_rate}")
    array = require_float_waveform(audio)
    if array.ndim not in (1, 2):
        raise AudioProcessingError("Audio must be 1D (mono) or 2D (multi-channel).")

    # Pin little-endian (``<i2``) for canonical WAV PCM regardless of host byte
    # order; ``tobytes()`` would otherwise use native order.
    pcm, _sanitized = to_int16_pcm(array)
    audio_integer = pcm.astype("<i2")

    if audio_integer.ndim == 1:
        channels = 1
        frames = audio_integer.tobytes()
    else:
        channels = int(audio_integer.shape[1])
        frames = audio_integer.reshape(-1, channels).tobytes()

    file_path = os.fspath(path)
    try:
        with wave.open(file_path, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)  # 2 bytes = 16 bits
            wf.setframerate(sample_rate)
            wf.writeframes(frames)
    except OSError as e:
        logger.error("Error writing audio to file %s: %s", file_path, e)
        raise


__all__ = [
    "WavEncodeResult",
    "encode_array_to_wav_bytes",
    "save_wav",
]
