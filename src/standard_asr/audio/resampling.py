# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Change the sample rate of a waveform along its first axis.

Use :func:`resample_with_backend` when the caller needs to know which implementation ran. Use
:func:`resample` for the built-in Fourier method. The input should contain finite floating-point
amplitudes. Neither function normalizes the volume or clips the result.

The built-in method treats the recording as periodic. A discontinuity between its endpoints can
affect samples near the edges. For a continuous stream, avoid resampling each chunk as a separate
recording.
"""

from __future__ import annotations

from math import gcd
from typing import Literal

import numpy as np
from numpy.typing import NDArray

#: Which implementation resampled the waveform. The fallback uses NumPy when SciPy is
#: unavailable.
ResampleBackend = Literal["scipy", "fallback"]


def resample_with_backend(
    audio: NDArray[np.floating], orig_sr: int, target_sample_rate: int
) -> tuple[NDArray[np.float32], ResampleBackend]:
    """Resample with SciPy when available and report the implementation used.

    The function tries to import ``scipy.signal.resample_poly``. If the import fails, it uses
    :func:`resample`. An error while running SciPy propagates to the caller.

    Args:
        audio: Nonempty waveform with shape ``(frames,)`` or ``(frames, channels)``.
        orig_sr: Original sample rate in Hz.
        target_sample_rate: Requested sample rate in Hz.

    Returns:
        A ``float32`` waveform and the backend name. SciPy rounds a fractional output length up.
        The built-in method rounds to the nearest frame. Equal rates skip resampling and
        report ``"fallback"`` even with SciPy installed.

    Raises:
        ValueError: If either rate is zero or negative or the input is empty.
    """
    if orig_sr <= 0 or target_sample_rate <= 0:
        raise ValueError("Sample rates must be positive.")
    array = np.asarray(audio, dtype=np.float64)
    if array.size == 0:
        raise ValueError("Cannot resample empty audio.")
    if orig_sr == target_sample_rate:
        return array.astype(np.float32), "fallback"

    try:
        from scipy.signal import (  # pyright: ignore[reportMissingTypeStubs]
            resample_poly as _resample_poly,  # pyright: ignore[reportUnknownVariableType]
        )
    except Exception:
        # ImportError when [audio] is absent; other import-time errors (for example, a
        # broken or partially initialized scipy build) are also non-fatal here -- a
        # crashing optional dependency MUST degrade to the built-in fallback, not
        # propagate (battery-included DX).
        return resample(array, orig_sr, target_sample_rate), "fallback"

    g = gcd(orig_sr, target_sample_rate)
    up, down = target_sample_rate // g, orig_sr // g
    out = np.asarray(
        _resample_poly(array, up=up, down=down, axis=0),  # pyright: ignore[reportUnknownArgumentType]
        dtype=np.float32,
    )
    return out, "scipy"


def resample(
    audio: NDArray[np.floating], orig_sr: int, target_sample_rate: int
) -> NDArray[np.float32]:
    """Change a waveform's sample rate with the built-in Fourier method.

    Args:
        audio: Nonempty floating-point samples, with one column per channel for multichannel
            input.
        orig_sr: Original sample rate in Hz.
        target_sample_rate: Requested sample rate in Hz.

    Returns:
        A ``float32`` waveform with the original channel count. The length is ``round(len(audio) *
        target_sample_rate / orig_sr)``, with a minimum of one frame. Equal rates only convert the
        dtype.

    Raises:
        ValueError: If either rate is zero or negative or the input is empty.
    """
    if orig_sr <= 0 or target_sample_rate <= 0:
        raise ValueError("Sample rates must be positive.")
    array = np.asarray(audio, dtype=np.float64)
    if array.size == 0:
        raise ValueError("Cannot resample empty audio.")
    if orig_sr == target_sample_rate:
        return array.astype(np.float32)

    n_in = array.shape[0]
    n_out = int(round(n_in * target_sample_rate / orig_sr))
    if n_out < 1:
        n_out = 1
    resampled = _resample_fourier(array, n_out)
    return resampled.astype(np.float32)


def _resample_fourier(x: NDArray[np.float64], num: int) -> NDArray[np.float64]:
    """Change the number of frames along axis zero by resizing the Fourier spectrum.

    This independent NumPy implementation keeps the lowest frequencies, pads the spectrum when
    increasing the rate and removes high frequencies when reducing it. It uses no code from SoX,
    ``soxr`` or ``libsamplerate``.

    For an even number of retained bins, the single Nyquist bin needs special handling. Merge the
    pair when reducing the rate and split the bin when increasing it. For an odd count the
    outermost pair already represents two distinct frequencies. Splitting it would change the
    signal's energy.

    Args:
        x: Real samples, optionally with a channel axis.
        num: Number of output frames.

    Returns:
        The real part of the inverse transform, scaled to preserve amplitude.
    """
    n_in = x.shape[0]
    spectrum = np.fft.fft(x, axis=0)

    out_shape = (num,) + x.shape[1:]
    new_spectrum = np.zeros(out_shape, dtype=complex)

    n = min(num, n_in)
    # Include DC and the positive frequencies below the Nyquist bin.
    # When n is odd, index n // 2 still belongs to the positive side.
    half = (n + 1) // 2

    # Low (positive) frequencies including DC: indices [0, half).
    new_spectrum[:half] = spectrum[:half]
    # High (negative) frequencies: the last (n - half) bins of the input wrap to
    # the last (n - half) bins of the output.
    n_neg = n - half
    if n_neg > 0:
        new_spectrum[num - n_neg :] = spectrum[n_in - n_neg :]

    # Nyquist handling applies only when N is even: the single Nyquist bin at
    # index n // 2 must carry the energy of both the positive and negative
    # Nyquist images so the output stays real and energy is preserved.
    if n % 2 == 0:
        nyq = n // 2
        if num < n_in:
            # Downsampling: fold the two input Nyquist images into one bin.
            new_spectrum[nyq] = spectrum[nyq] + spectrum[n_in - nyq]
        elif num > n_in:
            # Upsampling: the lone input Nyquist bin splits symmetrically.
            new_spectrum[nyq] = spectrum[nyq] * 0.5
            new_spectrum[num - nyq] = np.conj(spectrum[nyq]) * 0.5
        else:  # num == n_in handled by the rate-equality fast path; defensive.
            new_spectrum[nyq] = spectrum[nyq]  # pragma: no cover

    # numpy's stubs (2.5) leave ``np.fft.ifft`` partially untyped; the inverse
    # FFT of a complex spectrum is complex128, so pin that here.
    inverse: NDArray[np.complex128] = np.fft.ifft(new_spectrum, axis=0)
    result = inverse.real
    result *= float(num) / float(n_in)
    return result


__all__ = ["ResampleBackend", "resample", "resample_with_backend"]
