# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Find out whether an engine accepts a recording in its current form or after conversion.

Use :func:`can_accept` for a yes or no answer. Use :func:`negotiate` to see the proposed
conversion or a reason it cannot work. Neither function reads audio, resolves hostnames or checks
a sample rate. The core checks those details when it prepares the input.
"""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from enum import Enum
from urllib.parse import urlsplit

from standard_asr.audio.input import (
    AudioArray,
    AudioBase64,
    AudioBytes,
    AudioInput,
    AudioPath,
    AudioStorageUri,
    AudioUrl,
    InputKind,
)
from standard_asr.contract.exceptions import IncompatibleAudioInputError


class UnsafeAudioUrlError(IncompatibleAudioInputError):
    """The core refused to forward an audio URL to the engine.

    Catch this subclass of :class:`IncompatibleAudioInputError` when you need to distinguish a
    rejected URL from an unsupported input kind. The URL and error text can contain credentials or
    a signed query. Avoid logging them verbatim.

    Args:
        url: Original URL, available as ``error.url``.
        reason: Explanation of the rejection, available as ``error.reason``.
    """

    def __init__(self, url: str, reason: str) -> None:
        self.url = url
        self.reason = reason
        super().__init__(
            provided="AudioUrl",
            accepted=["fetchable_url"],
            hint=(
                f"Refusing to forward {url!r}: {reason}. URLs must be HTTPS and "
                "must not target private/loopback/link-local addresses (SSRF "
                "defense). To allow a trusted internal endpoint, set "
                "allow_private_urls=True in the engine's init config (HTTPS is "
                "still required)."
            ),
        )


def _is_disallowed_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return whether an IP is in a private/loopback/link-local/reserved range.

    Covers the SSRF target set: RFC1918, 127/8, 169.254/16, ::1,
    fc00::/7 (and their relatives, plus reserved/unspecified) -- including
    IPv4-mapped IPv6 addresses, which are unwrapped first. As a hardening layer
    beyond those mandatory ranges, any address that is not globally routable is also
    rejected (``not is_global``), which covers, for example, CGNAT 100.64.0.0/10
    (RFC 6598) and the documentation/TEST-NET ranges.

    Args:
        ip: The parsed address to classify.

    Returns:
        ``True`` if the address MUST be rejected by default.
    """
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    # ``is_global`` classification of a few exotic ranges shifted slightly across
    # Python 3.10-3.13 (for example, 192.0.0.9/32 PCP anycast became global in 3.12's
    # IANA-registry alignment); the explicit predicates above it are the stable
    # baseline, so version drift can only make the check stricter, never weaker.
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_unspecified
        or ip.is_multicast
        or not ip.is_global
    )


def validate_fetchable_url(url: str, *, allow_private_addresses: bool = False) -> None:
    """Check an HTTPS audio URL before handing it to an engine.

    The default check accepts only a host with public addresses. It checks an IP literal directly.
    For a name, it checks every address from a synchronous DNS lookup. One disallowed address
    rejects the whole URL. The check also covers IPv4 addresses mapped into IPv6.

    This function makes no HTTP request and does not pin the checked addresses. The actual fetch
    can resolve the same name differently. The engine or service that opens the connection must
    guard against DNS changes and validate every redirect.

    Args:
        url: Initial URL of the recording.
        allow_private_addresses: Set only for trusted endpoints. This skips both address
            restrictions and DNS resolution, including the check that the host resolves. The URL
            must still use HTTPS and have a host and a valid port if supplied.

    Raises:
        UnsafeAudioUrlError: If parsing fails, the scheme, host or port fails the checks, or the
            default address check finds no addresses or a disallowed address.
    """
    # urlsplit raises a bare ValueError for some malformed URLs (for example, an
    # unbalanced IPv6 bracket); re-raise as the contracted error type so the
    # validator's single-exception contract holds for every malformed input.
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise UnsafeAudioUrlError(url, f"the URL is malformed ({exc})") from exc
    if parts.scheme.lower() != "https":
        raise UnsafeAudioUrlError(url, f"scheme {parts.scheme!r} is not HTTPS")
    host = parts.hostname
    if not host:
        raise UnsafeAudioUrlError(url, "the URL has no host component")

    # Parse + validate the port BEFORE the allow_private_addresses opt-out and
    # before the IP-vs-name branch. The opt-in skips the whole ADDRESS stage --
    # the private/loopback rejection and the DNS resolution it needs -- but a
    # malformed port is a STRUCTURAL defect, not an address concern, so it MUST
    # be rejected in both modes (the opt-in exempts the address policy, not the
    # HTTPS/structure checks; the Raises contract lists malformed port
    # unconditionally). ``parts.port`` is
    # lazy in urlsplit and raises a bare ValueError for a malformed port
    # (":99999" out of range, ":notaport" non-numeric) -- catching it here keeps
    # the validator's single-exception contract (otherwise it surfaces as an
    # unexpected 500 in the server path) and keeps rejection symmetric across
    # IP-literal and name hosts and across both opt-in modes.
    try:
        port = parts.port or 443
    except ValueError as exc:
        raise UnsafeAudioUrlError(url, f"the URL has a malformed port ({exc})") from exc

    if allow_private_addresses:
        # Everything below is the address stage, and resolution exists only to
        # feed it. With the policy opted out there is nothing to decide, so the
        # lookup is skipped rather than performed and discarded: an internal
        # name that this host cannot resolve is not the validator's business,
        # and a network round trip per validation would be pure cost. The
        # contract says so explicitly -- an unresolvable host is NOT rejected
        # in this mode.
        return

    # An IP literal host is checked directly; a name is resolved and ALL
    # returned addresses must be public (defends against DNS that returns a mix).
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if _is_disallowed_ip(literal):
            raise UnsafeAudioUrlError(url, f"host {host} is a private/reserved address")
        return

    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise UnsafeAudioUrlError(url, f"host {host!r} did not resolve ({exc})") from exc
    except UnicodeError as exc:
        # getaddrinfo IDNA-encodes the host name first; an unencodable name
        # (for example, an over-long label) raises UnicodeError there, not gaierror.
        # Wrap it so the validator keeps its single-exception contract.
        raise UnsafeAudioUrlError(url, f"host {host!r} cannot be encoded ({exc})") from exc
    if not infos:
        raise UnsafeAudioUrlError(url, f"host {host!r} resolved to no addresses")
    for info in infos:
        addr = info[4][0]
        try:
            resolved = ipaddress.ip_address(addr)
        except ValueError as exc:
            # Defense in depth: never trust a malformed address string from the
            # system resolver -- reject rather than letting it through unparsed.
            raise UnsafeAudioUrlError(url, f"unparseable resolved address {addr!r}") from exc
        if _is_disallowed_ip(resolved):
            raise UnsafeAudioUrlError(
                url, f"host {host} resolves to private/reserved address {addr}"
            )


class ConversionOp(str, Enum):
    """Describe how the core can turn an input into a kind the engine accepts.

    Attributes:
        PASSTHROUGH: Keep the input kind. A waveform can still need resampling.
        READ_FILE: Read the file contents into memory.
        DECODE: Decode an encoded recording into samples.
        ENCODE_WAV: Mix down if necessary and encode the array as mono 16-bit PCM in a WAV file in
            memory.
        B64_DECODE: Decode the Base64 text to recover the file bytes.
    """

    PASSTHROUGH = "passthrough"
    READ_FILE = "read_file"
    DECODE = "decode"
    ENCODE_WAV = "encode_wav"
    B64_DECODE = "b64_decode"


@dataclass(frozen=True)
class ConversionPlan:
    """Describe the input kind the engine receives and how to produce it.

    Pass the plan returned by :func:`negotiate` to :func:`execute_plan` with the same input.
    Editing the tuple of operations cannot define a custom conversion. The implementation chooses
    the conversion from the input, target kind and operations present.

    Args:
        source_type: Name of the input wrapper, such as ``"AudioPath"``.
        target_kind: Form of the recording delivered to the engine.
        operations: Description of the conversion. It does not include sample rate changes or the
            choice of decoder.
    """

    source_type: str
    target_kind: InputKind
    operations: tuple[ConversionOp, ...]

    @property
    def is_passthrough(self) -> bool:
        """Whether the only operation is ``PASSTHROUGH``.

        The core can still check a URL, enforce a size limit or resample an array.
        """
        return self.operations == (ConversionOp.PASSTHROUGH,)


@dataclass(frozen=True)
class NoViablePath:
    """Explain why the core cannot deliver the supplied kind of input.

    Args:
        source_type: Name of the input wrapper.
        accepted: Input kinds the engine accepts.
        hint: A change the application can make, such as supplying a file path.
    """

    source_type: str
    accepted: frozenset[InputKind]
    hint: str


#: The input kinds an application can satisfy with data it holds locally.
_LOCAL_KINDS = frozenset({InputKind.ARRAY, InputKind.ENCODED_FILE, InputKind.ENCODED_BYTES})


def _remote_only_hint(accepted: frozenset[InputKind]) -> str:
    """Build a hint for audio offered to an engine that accepts no local shape.

    Recommending AudioPath here would be a dead end: an engine that accepts only
    ``fetchable_url`` and/or ``storage_uri`` (the AWS/Google storage engine
    class) rejects every local shape too. The actionable fix is on the caller's
    side -- host the media and pass the matching remote reference -- because the
    standard deliberately does not upload media on the caller's behalf.

    Args:
        accepted: Engine-accepted input kinds (no local kind present).

    Returns:
        An actionable hint naming the remote variants the engine accepts.
    """
    options: list[str] = []
    if InputKind.FETCHABLE_URL in accepted:
        options.append("AudioUrl (a public HTTPS URL the engine fetches itself)")
    if InputKind.STORAGE_URI in accepted:
        options.append("AudioStorageUri (a provider storage URI such as s3:// or gs://)")
    if not options:
        return "This engine declares no accepted input kinds it can receive this audio through."
    return (
        "This engine accepts only remote audio references, and the standard does "
        "not upload media on the caller's behalf. Upload the media yourself and "
        "pass " + " or ".join(options) + "."
    )


def negotiate(
    provided: AudioInput, accepted: set[InputKind] | frozenset[InputKind]
) -> ConversionPlan | NoViablePath:
    """Choose an input kind without opening the recording.

    A file path stays a path when possible. Otherwise the core prefers file bytes over decoding to
    samples. An array stays an array when possible and can become WAV bytes. Base64 decodes to
    file bytes before any audio decoding. No conversion creates a temporary file, uploads data or
    fetches a remote reference.

    Args:
        provided: Input wrapper. Use :func:`coerce_audio_input` for a bare Python value.
        accepted: Input kinds from the engine's ``properties.accepted_input``.

    Returns:
        A :class:`ConversionPlan` for the first usable route or a :class:`NoViablePath` with a
        hint. A route says nothing about the recording's validity or the availability of a
        decoder.

    Raises:
        TypeError: If ``provided`` is not an input wrapper.
    """
    accepted = frozenset(accepted)
    source = type(provided).__name__

    if isinstance(provided, AudioArray):
        return _negotiate_array(source, accepted)
    if isinstance(provided, AudioPath):
        return _negotiate_path(source, accepted)
    if isinstance(provided, AudioBytes):
        return _negotiate_bytes(source, accepted)
    if isinstance(provided, AudioBase64):
        return _negotiate_base64(source, accepted)
    if isinstance(provided, AudioStorageUri):
        return _negotiate_storage_uri(source, accepted)
    # Match AudioUrl explicitly rather than falling through: this is a public API
    # whose static type cannot stop a dynamic/REST caller from passing a non-
    # AudioInput object (for example, an un-coerced bare str), and a silent fallthrough
    # would mis-negotiate it as a URL. Reject loudly with the same boundary
    # discipline as coerce_audio_input, and keep the isinstance chain total so a
    # future seventh variant cannot be silently absorbed here. (pyright sees the
    # union as exhausted; the guard is for runtime, mirroring coerce_audio_input.)
    if isinstance(provided, AudioUrl):  # pyright: ignore[reportUnnecessaryIsInstance]
        return _negotiate_url(source, accepted)
    raise TypeError(
        f"negotiate() requires an AudioInput variant; got {type(provided).__name__}. "
        "Call coerce_audio_input first to wrap a bare str/bytes/ndarray."
    )


def can_accept(provided: AudioInput, accepted: set[InputKind] | frozenset[InputKind]) -> bool:
    """Return whether the engine accepts the input kind directly or after conversion.

    Args:
        provided: An explicit input wrapper, such as :class:`AudioBytes`.
        accepted: Input kinds from the engine's ``properties.accepted_input``.

    Returns:
        Whether :func:`negotiate` finds a route. A missing file or an invalid URL can still return
        ``True`` because this check only looks at kinds.

    Raises:
        TypeError: If ``provided`` is not an input wrapper.
    """
    return isinstance(negotiate(provided, accepted), ConversionPlan)


def negotiate_or_raise(
    provided: AudioInput, accepted: set[InputKind] | frozenset[InputKind]
) -> ConversionPlan:
    """Choose the same route as :func:`negotiate` and raise if none exists.

    Args:
        provided: Input wrapper for the recording.
        accepted: Input kinds the engine accepts.

    Returns:
        A plan for delivering the recording to the engine.

    Raises:
        TypeError: If ``provided`` is not an input wrapper.
        IncompatibleAudioInputError: If no route exists. The exception carries the supplied type,
            the accepted kinds and a hint.
    """
    result = negotiate(provided, accepted)
    if isinstance(result, NoViablePath):
        raise IncompatibleAudioInputError(
            provided=result.source_type,
            accepted=sorted(k.value for k in result.accepted),
            hint=result.hint,
        )
    return result


def _negotiate_array(source: str, accepted: frozenset[InputKind]) -> ConversionPlan | NoViablePath:
    """Negotiate a path for an :class:`AudioArray` source.

    Args:
        source: Source variant name.
        accepted: Engine-accepted input kinds.

    Returns:
        A plan (passthrough to array, or lossy WAV encode), or no viable path.
    """
    if InputKind.ARRAY in accepted:
        return ConversionPlan(source, InputKind.ARRAY, (ConversionOp.PASSTHROUGH,))
    # The encoder writes to an in-memory BytesIO (MUST NOT touch disk), so the
    # encoded result is ENCODED_BYTES. A file-only engine cannot receive it, so
    # this path is viable only when ENCODED_BYTES is accepted (otherwise a
    # wrong-shape silent result).
    if InputKind.ENCODED_BYTES in accepted:
        # Encode to WAV/16-bit PCM bytes (float32 -> int16 is lossy; the
        # ENCODE_WAV op emits the lossy diagnostic at execution time).
        return ConversionPlan(source, InputKind.ENCODED_BYTES, (ConversionOp.ENCODE_WAV,))
    if InputKind.ENCODED_FILE in accepted:
        return NoViablePath(
            source,
            accepted,
            "This engine accepts only files on disk (encoded_file); the standard "
            "encodes arrays to in-memory bytes and will not write a temp file. "
            "Use an engine that accepts arrays or encoded_bytes.",
        )
    # No local kind is accepted: AudioPath would be a dead end too.
    return NoViablePath(source, accepted, _remote_only_hint(accepted))


def _negotiate_path(source: str, accepted: frozenset[InputKind]) -> ConversionPlan | NoViablePath:
    """Negotiate a path for an :class:`AudioPath` source.

    Args:
        source: Source variant name.
        accepted: Engine-accepted input kinds.

    Returns:
        A plan (passthrough file, read-to-bytes, or decode), or no viable path.
    """
    if InputKind.ENCODED_FILE in accepted:
        return ConversionPlan(source, InputKind.ENCODED_FILE, (ConversionOp.PASSTHROUGH,))
    if InputKind.ENCODED_BYTES in accepted:
        return ConversionPlan(source, InputKind.ENCODED_BYTES, (ConversionOp.READ_FILE,))
    if InputKind.ARRAY in accepted:
        return ConversionPlan(source, InputKind.ARRAY, (ConversionOp.DECODE,))
    # Only remote kinds remain; the standard does not synthesize a fetchable URL
    # or upload to provider storage, so the caller must host the media.
    return NoViablePath(source, accepted, _remote_only_hint(accepted))


def _negotiate_bytes(source: str, accepted: frozenset[InputKind]) -> ConversionPlan | NoViablePath:
    """Negotiate a path for an :class:`AudioBytes` source.

    Args:
        source: Source variant name.
        accepted: Engine-accepted input kinds.

    Returns:
        A plan (passthrough bytes or decode), or no viable path.
    """
    # In-memory bytes can only be delivered as ENCODED_BYTES. A file-only engine
    # (accepts ENCODED_FILE but not ENCODED_BYTES) cannot consume bytes: the
    # standard MUST NOT write a temp file (BytesIO-only), so producing an
    # ENCODED_BYTES payload would be a silent wrong-shape result. Require
    # ENCODED_BYTES to be accepted before passing through.
    if InputKind.ENCODED_BYTES in accepted:
        return ConversionPlan(source, InputKind.ENCODED_BYTES, (ConversionOp.PASSTHROUGH,))
    if InputKind.ARRAY in accepted:
        return ConversionPlan(source, InputKind.ARRAY, (ConversionOp.DECODE,))
    return NoViablePath(source, accepted, _bytes_only_file_hint(accepted))


def _negotiate_base64(source: str, accepted: frozenset[InputKind]) -> ConversionPlan | NoViablePath:
    """Negotiate a path for an :class:`AudioBase64` source.

    Args:
        source: Source variant name.
        accepted: Engine-accepted input kinds.

    Returns:
        A plan (b64-decode to bytes, or b64-decode then decode), or no path.
    """
    # As with AudioBytes: base64 decodes to in-memory bytes, which a file-only
    # engine cannot accept without the standard writing a temp file (forbidden).
    if InputKind.ENCODED_BYTES in accepted:
        return ConversionPlan(source, InputKind.ENCODED_BYTES, (ConversionOp.B64_DECODE,))
    if InputKind.ARRAY in accepted:
        return ConversionPlan(
            source,
            InputKind.ARRAY,
            (ConversionOp.B64_DECODE, ConversionOp.DECODE),
        )
    return NoViablePath(source, accepted, _bytes_only_file_hint(accepted))


def _bytes_only_file_hint(accepted: frozenset[InputKind]) -> str:
    """Build a hint for in-memory audio that no accepted shape can receive.

    Args:
        accepted: Engine-accepted input kinds.

    Returns:
        An actionable hint string.
    """
    if InputKind.ENCODED_FILE in accepted:
        return (
            "This engine accepts only files on disk (encoded_file), not in-memory "
            "bytes; the standard will not write a temporary file (temp files "
            "risk leaks, read-only-filesystem failures, and TOCTOU races). "
            "Pass the audio as AudioPath to a real local file."
        )
    # Only remote kinds remain; AudioPath would be an equally dead end.
    return _remote_only_hint(accepted)


def _negotiate_url(source: str, accepted: frozenset[InputKind]) -> ConversionPlan | NoViablePath:
    """Negotiate a path for an :class:`AudioUrl` source.

    The standard never fetches URLs itself (SSRF risk); a URL is only viable if
    the engine fetches it server-side. Negotiation is a pure, I/O-free structural
    match; the SSRF *security* validation (HTTPS + non-private-address, which
    needs DNS resolution) runs at execution time via
    :func:`validate_fetchable_url` before the URL is forwarded.

    Args:
        source: Source variant name.
        accepted: Engine-accepted input kinds.

    Returns:
        A passthrough plan if the engine accepts URLs, otherwise no viable path.
    """
    if InputKind.FETCHABLE_URL in accepted:
        return ConversionPlan(source, InputKind.FETCHABLE_URL, (ConversionOp.PASSTHROUGH,))
    if accepted & _LOCAL_KINDS:
        return NoViablePath(
            source,
            accepted,
            "This engine does not fetch URLs; the standard does not fetch "
            "them either. Provide a local file via AudioPath.",
        )
    # A storage-only engine cannot fetch an HTTPS URL either, so suggesting
    # AudioPath would be a dead end; point at the remote shape it accepts.
    return NoViablePath(source, accepted, _remote_only_hint(accepted))


def _negotiate_storage_uri(
    source: str, accepted: frozenset[InputKind]
) -> ConversionPlan | NoViablePath:
    """Negotiate a path for an :class:`AudioStorageUri` source.

    A provider storage URI (``s3://``, ``gs://``, and so on) is resolvable only by an
    engine that authenticates it with its own cloud-SDK credentials, so it is
    viable solely as a zero-conversion passthrough to a ``storage_uri`` engine.
    The standard is not an upload-broker and cannot fetch from cloud storage
    without engine credentials, so every other accepted shape FAILs: there
    is no way to turn a credentialed storage URI into an array, encoded bytes, a
    local file, or a public fetchable URL.

    Args:
        source: Source variant name.
        accepted: Engine-accepted input kinds.

    Returns:
        A passthrough plan if the engine accepts storage URIs, otherwise no
        viable path.
    """
    if InputKind.STORAGE_URI in accepted:
        return ConversionPlan(source, InputKind.STORAGE_URI, (ConversionOp.PASSTHROUGH,))
    return NoViablePath(
        source,
        accepted,
        "This engine does not accept provider storage URIs (storage_uri); the "
        "standard cannot fetch cloud storage without the engine's credentials and "
        "is not an upload-broker. Use an engine that accepts storage_uri, or "
        "download the object yourself and pass it as AudioPath/AudioBytes.",
    )


__all__ = [
    "ConversionOp",
    "ConversionPlan",
    "NoViablePath",
    "UnsafeAudioUrlError",
    "can_accept",
    "negotiate",
    "negotiate_or_raise",
    "validate_fetchable_url",
]
