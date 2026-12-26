# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Tell the engine where to find a recording or supply its contents.

Use an :data:`AudioInput` object for an explicit choice. The common shortcuts in
:data:`AudioInputLike` follow :func:`coerce_audio_input`. A string always means a local path, even
if it looks like a URL, a storage URI or Base64 data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Union, cast

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from collections.abc import Sequence


class InputKind(str, Enum):
    """Identify the form in which an engine can receive a recording.

    An engine lists one or more kinds in ``properties.accepted_input``. The core can convert
    between some kinds. Base64 has no kind of its own because the core decodes it before passing
    the recording to the engine.

    Attributes:
        ARRAY: A NumPy waveform and a sample rate.
        ENCODED_BYTES: The contents of an encoded file in memory, such as WAV or MP3 bytes.
        ENCODED_FILE: A path to an encoded file on the local file system.
        FETCHABLE_URL: An HTTPS URL that the engine or its service fetches.
        STORAGE_URI: A storage URI that the engine resolves with its own credentials.
    """

    ARRAY = "array"
    ENCODED_BYTES = "encoded_bytes"
    ENCODED_FILE = "encoded_file"
    FETCHABLE_URL = "fetchable_url"
    STORAGE_URI = "storage_uri"


@dataclass(frozen=True)
class AudioPath:
    """Refer to a local audio file by name.

    Args:
        value: Path to a recording. Relative paths use the process's working directory. Wrapping
            the path does not open the file.
    """

    value: str | os.PathLike[str]


@dataclass(frozen=True)
class AudioBytes:
    """Supply an encoded recording in memory.

    Args:
        data: File contents, including any header. For raw samples, use :class:`AudioArray`.
        container: Optional format hint, such as ``"wav"`` or ``"mp3"``. A hint does not convert
            the bytes.
    """

    data: bytes
    container: str | None = None


@dataclass(frozen=True, eq=False)
class AudioArray:
    """Supply a waveform and its original sample rate.

    The wrapper keeps a reference to the array. It does not copy or normalize the samples. Two
    wrappers compare equal only if they are the same object.

    Args:
        samples: Floating-point amplitudes. Prefer mono ``float32`` in ``[-1, 1]``. For several
            channels, use shape ``(samples, channels)``. Convert signed 16-bit PCM with
            ``samples.astype(np.float32) / 32768.0``.
        sample_rate: Positive rate in Hz. With ``None``, the core rejects the input in strict
            mode. In ``best_effort`` mode it assumes 16 kHz and reports ``assumed_sample_rate``.

    Raises:
        TypeError: If the samples have a non-floating dtype.
        ValueError: If the supplied rate is zero or negative.
    """

    samples: NDArray[np.floating]
    sample_rate: int | None = None

    def __post_init__(self) -> None:
        """Check the sample dtype and rate when the wrapper is constructed.

        The check leaves the shape, amplitude range and handling of non-finite samples to the
        audio processing step.

        Raises:
            TypeError: If the samples have a non-floating dtype.
            ValueError: If the supplied rate is zero or negative.
        """
        if not np.issubdtype(self.samples.dtype, np.floating):
            raise TypeError(
                "AudioArray.samples must have a floating dtype (canonical is "
                f"float32 mono in [-1, 1]); got dtype {self.samples.dtype}. "
                "Convert integer PCM with samples.astype(np.float32) / 32768.0 "
                "(scale to [-1, 1]) before wrapping it in AudioArray."
            )
        if self.sample_rate is not None and self.sample_rate <= 0:
            raise ValueError(
                "AudioArray.sample_rate must be a positive number of Hz or None "
                f"(unknown); got {self.sample_rate}. A sample rate cannot be zero "
                "or negative -- check for a unit/shape mix-up (for example, passing a "
                "sample count or a difference instead of the rate)."
            )


@dataclass(frozen=True)
class AudioUrl:
    """Ask the engine or its service to fetch a recording over HTTPS.

    The core checks the initial URL when it prepares the request. By default it rejects hosts that
    resolve to private or other disallowed addresses. The component that fetches the recording
    must also check the actual connection and any redirects. See
    :func:`standard_asr.audio.negotiation.validate_fetchable_url`.

    Args:
        value: An HTTPS URL. Constructing the wrapper does not validate or fetch it.
    """

    value: str


@dataclass(frozen=True)
class AudioBase64:
    """Supply the Base64 text of an encoded recording.

    Args:
        value: A Base64 payload or a Base64 data URI. Use :class:`AudioBytes` if you already have
            the decoded file bytes.
    """

    value: str


#: Cloud-storage URI schemes a provider engine can resolve with its own SDK
#: credentials. Kept small and extensible-by-constant (no runtime registry):
#: AWS S3 (``s3``), Google Cloud Storage (``gs``/``gcs``), Alibaba OSS (``oss``)
#: and Azure ADLS Gen2 / Blob (``abfs``/``abfss``/``az``/``wasb``/``wasbs``).
STORAGE_URI_SCHEMES: frozenset[str] = frozenset(
    {"s3", "gs", "gcs", "oss", "abfs", "abfss", "az", "wasb", "wasbs"}
)


@dataclass(frozen=True)
class AudioStorageUri:
    """Refer to a recording in cloud storage, such as ``s3://bucket/key.wav``.

    The core forwards the URI only to engines that accept :attr:`InputKind.STORAGE_URI`. The
    engine uses its own credentials to read the object. Restrict which objects a caller can ask
    your engine to read.

    Args:
        value: A URI with a scheme in :data:`STORAGE_URI_SCHEMES`. The constructor compares the
            scheme without regard to case and keeps the original text. It does not check the
            bucket, object name, permissions or existence.

    Raises:
        ValueError: If the text lacks ``://`` or the scheme is missing or unsupported. Use
            :class:`AudioUrl` for HTTPS and :class:`AudioPath` for local files.
    """

    value: str

    def __post_init__(self) -> None:
        """Check the URI scheme when the wrapper is constructed.

        Raises:
            ValueError: If the URI lacks a supported scheme followed by ``://``.
        """
        scheme, sep, _ = self.value.partition("://")
        if not sep or not scheme:
            raise ValueError(
                f"AudioStorageUri requires a 'scheme://...' provider storage URI; "
                f"got {self.value!r}. Use one of "
                f"{sorted(STORAGE_URI_SCHEMES)} (for example, 's3://bucket/key.wav')."
            )
        normalized = scheme.lower()
        if normalized not in STORAGE_URI_SCHEMES:
            raise ValueError(
                f"Unsupported storage URI scheme {scheme!r} in {self.value!r}. "
                f"AudioStorageUri accepts only provider cloud-storage schemes "
                f"{sorted(STORAGE_URI_SCHEMES)}; pass an HTTPS URL as AudioUrl or a "
                "local file as AudioPath instead."
            )


#: The discriminated union accepted by ``transcribe`` / ``start_transcription``.
AudioInput = AudioPath | AudioBytes | AudioArray | AudioUrl | AudioBase64 | AudioStorageUri

#: Bare Python types accepted as a convenience and coerced to :data:`AudioInput`.
AudioInputLike = Union[
    AudioInput,
    str,
    "os.PathLike[str]",
    bytes,
    "NDArray[np.floating]",
    "tuple[NDArray[np.floating], int]",
]


def coerce_audio_input(value: AudioInputLike) -> AudioInput:
    """Wrap a recording according to its Python type.

    A string or path object becomes :class:`AudioPath`. Bytes become :class:`AudioBytes`. A NumPy
    array becomes :class:`AudioArray` with no sample rate. Pass ``(samples, rate)`` to include the
    rate. The rate in a pair must be a Python or NumPy integer. Exclude ``bool`` values.

    Wrap remote references and Base64 text explicitly with :class:`AudioUrl`,
    :class:`AudioStorageUri` or :class:`AudioBase64`. This function never examines string contents
    to guess their meaning.

    Args:
        value: An input wrapper or one of the shortcuts above.

    Returns:
        The original wrapper or a new one. No file or network access occurs here.

    Raises:
        TypeError: If the value has an unsupported type, a pair has the wrong length or element
            types, or the array has a non-floating dtype.
        ValueError: If a rate in a pair is zero or negative.
    """
    if isinstance(
        value, (AudioPath, AudioBytes, AudioArray, AudioUrl, AudioBase64, AudioStorageUri)
    ):
        return value
    if isinstance(value, (str, os.PathLike)):
        return AudioPath(value)
    if isinstance(value, bytes):
        return AudioBytes(value)
    if isinstance(value, np.ndarray):
        return AudioArray(value)
    # Defensive: the public type narrows to a tuple here, but coercion is a
    # boundary that must reject mistyped runtime input gracefully.
    if isinstance(value, tuple):  # pyright: ignore[reportUnnecessaryIsInstance]
        return _coerce_array_tuple(value)
    raise TypeError(
        "Unsupported audio input type: "
        f"{type(value).__name__}. Pass an AudioInput variant "
        "(AudioPath/AudioBytes/AudioArray/AudioUrl/AudioBase64/AudioStorageUri) or one of "
        "str/PathLike/bytes/ndarray/(ndarray, sample_rate)."
    )


def _coerce_array_tuple(value: Sequence[object]) -> AudioArray:
    """Require a NumPy waveform and an integer rate in that order.

    Args:
        value: The tuple supplied as audio.

    Returns:
        The array wrapper with the rate converted to a Python integer.

    Raises:
        TypeError: If the tuple has the wrong length or element types.
        ValueError: If the rate is zero or negative.
    """
    if len(value) != 2:
        raise TypeError(
            f"Audio tuple must be (ndarray, sample_rate); got a {len(value)}-element tuple."
        )
    samples, sample_rate = value
    if not isinstance(samples, np.ndarray):
        raise TypeError("First element of the audio tuple must be a NumPy ndarray.")
    # Accept both a builtin ``int`` and a NumPy integer scalar (for example, the
    # ``np.int64`` a caller gets from ``array.shape`` or ``soundfile.read``);
    # ``bool`` is an ``int`` subclass and is excluded. The rate is normalized to
    # a builtin ``int`` so downstream code never sees a NumPy scalar.
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)):
        raise TypeError("Second element of the audio tuple must be an int sample rate.")
    rate = int(cast("int | np.integer[Any]", sample_rate))
    return AudioArray(cast("NDArray[np.floating]", samples), rate)


__all__ = [
    "STORAGE_URI_SCHEMES",
    "AudioArray",
    "AudioBase64",
    "AudioBytes",
    "AudioInput",
    "AudioInputLike",
    "AudioPath",
    "AudioStorageUri",
    "AudioUrl",
    "InputKind",
    "coerce_audio_input",
]
