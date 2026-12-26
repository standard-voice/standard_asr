# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert floating-point samples to and from raw ``pcm_s16le`` frames.

The codec handles signed 16-bit little-endian PCM. It adds no header and makes no changes to the
number or order of samples. Use :class:`AudioFormat` to describe the frames. An engine can list
other encodings in ``wire_encodings``, but each needs its own codec.

Use ``float32`` samples. Encoding scales by 32767 and decoding divides by 32768, so decoding a
frame does not recover the exact input amplitudes.
"""

from __future__ import annotations

import logging
from typing import Final

import numpy as np
from numpy.typing import NDArray

from standard_asr.contract.exceptions import AudioProcessingError

logger = logging.getLogger(__name__)

#: The canonical streaming wire encoding: signed 16-bit PCM, little-endian.
#: Use this instead of hardcoding the ``"pcm_s16le"`` string. It is the one
#: encoding for which the standard ships a built-in codec (:func:`pcm16_encode` /
#: :func:`pcm16_decode`); ``AudioFormat.encoding`` and ``wire_encodings`` remain
#: open strings so engines MAY declare other encodings (for example, ``"mulaw"``) that
#: carry their own transport.
CANONICAL_WIRE_ENCODING: Final = "pcm_s16le"


def require_float_waveform(audio: NDArray[np.floating]) -> NDArray[np.floating]:
    """Check that the sample array has a floating-point dtype.

    This check leaves the shape, range and finite values to the caller. An integer PCM code such
    as 1000 would clip to full volume if treated as an amplitude. For signed 16-bit codes, first
    use ``audio.astype(np.float32) / 32768.0``.

    Args:
        audio: Waveform to check.

    Returns:
        The array from ``np.asarray(audio)`` with its original floating-point dtype.

    Raises:
        AudioProcessingError: If the dtype is not floating point.
    """
    array = np.asarray(audio)
    if not np.issubdtype(array.dtype, np.floating):
        raise AudioProcessingError(
            f"Audio must be a floating-point waveform in [-1, 1], got dtype "
            f"{array.dtype}. Integer PCM is not an amplitude: convert it first, "
            "for example, samples.astype(np.float32) / 32768.0 for int16."
        )
    return array


def to_int16_pcm(audio: NDArray[np.floating]) -> tuple[NDArray[np.int16], int]:
    """Quantize a floating-point waveform and count non-finite samples.

    The conversion replaces NaN with zero and positive and negative infinity with 1 and -1. It
    clips amplitudes to ``[-1, 1]``, multiplies by 32767 and rounds to the nearest integer, with
    ties to even.

    Args:
        audio: Amplitudes, preferably ``float32``. Convert ``float16`` to ``float32`` first. At
            half precision, positive full scale can wrap to -32768. Call
            :func:`require_float_waveform` first if the dtype is unknown. This function assumes
            floating-point input.

    Returns:
        The signed 16-bit samples in native byte order, with the same shape as the input, and the
        number of non-finite samples replaced. The count excludes finite samples outside the
        amplitude range.
    """
    array = np.asarray(audio)
    sanitized_non_finite = int(np.count_nonzero(~np.isfinite(array)))
    finite = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=-1.0)
    clipped = np.clip(finite, -1.0, 1.0)
    pcm = np.rint(clipped * 32767.0).astype(np.int16)
    return pcm, sanitized_non_finite


def pcm16_encode(samples: NDArray[np.floating]) -> bytes:
    """Encode floating-point amplitudes as signed 16-bit little-endian PCM.

    This applies :func:`to_int16_pcm` and returns only the bytes. If you need to report how many
    non-finite samples the conversion replaced, call that function directly and serialize its
    array with ``pcm.astype("<i2").tobytes()``.

    Args:
        samples: Use a one-dimensional ``float32`` array for mono. Convert ``float16`` to
            ``float32`` first to avoid overflow at full scale. The codec writes samples in
            row-major order without mixing channels.

    Returns:
        Two bytes per sample, or ``b""`` for empty input.

    Raises:
        AudioProcessingError: If the dtype is not floating point.
    """
    array = require_float_waveform(samples)
    pcm, _sanitized = to_int16_pcm(array)
    # Pin little-endian (`<i2`) regardless of host byte order; `tobytes()` would
    # otherwise use native order and a big-endian host would emit byte-swapped
    # samples under a pcm_s16le label.
    return pcm.astype("<i2").tobytes()


def pcm16_decode(data: bytes) -> NDArray[np.float32]:
    """Decode signed 16-bit little-endian PCM into a flat ``float32`` array.

    Args:
        data: Raw PCM bytes without a container header. If the input has several channels, their
            samples stay interleaved.

    Returns:
        One amplitude per pair of bytes. Each integer code maps to its value divided by 32768,
        from -1 through 32767/32768. Empty input gives an empty array.

    Raises:
        AudioProcessingError: If the byte count is odd.
    """
    if len(data) % 2 != 0:
        raise AudioProcessingError(
            f"pcm_s16le frame length must be a multiple of 2 bytes (16-bit "
            f"samples), got {len(data)} bytes."
        )
    # `<i2` pins little-endian regardless of host byte order; the chained
    # `.astype(np.float32)` narrows the otherwise-unknown frombuffer dtype, and
    # `/ 32768.0` applies the spec's deliberate decode scaling.
    waveform = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    return np.asarray(waveform, dtype=np.float32)


__all__ = [
    "CANONICAL_WIRE_ENCODING",
    "pcm16_decode",
    "pcm16_encode",
    "require_float_waveform",
    "to_int16_pcm",
]
