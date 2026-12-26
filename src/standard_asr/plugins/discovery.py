# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""Plugin discovery system for Standard ASR models in the current Python environment.

**Quick Start:**

    >>> from standard_asr import discover_models
    >>> registry = discover_models()
    >>> asr = registry.create("faster-whisper/large-v3")

**Key Concepts:**

- **Entry Point Group:** ``standard_asr.models``
- **Entry Point Name:** ``<engine_id>/<model_name>`` (for example, ``faster-whisper/large-v3``)
- **ModelRegistry:** Container of all discovered ASR engine factories.
- **ModelSpec:** Metadata for a single entry point.
- **ModelInfo:** The JSON-ready identity of a single entry point.

**For Plugin Authors:** See ``docs/content/engine-authors/plugin-entry-points.md``.
"""

from __future__ import annotations

import inspect
import logging
import re
import typing
from collections.abc import Iterable, Iterator, Mapping, MutableMapping
from dataclasses import dataclass
from importlib.metadata import EntryPoint, EntryPoints, entry_points
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    final,
)

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic.errors import PydanticInvalidForJsonSchema

from standard_asr.contract.exceptions import (
    EngineContractError,
    EntrypointValidationError,
    FactoryLoadError,
)
from standard_asr.contract.identifiers import validate_engine_id, validate_model_name
from standard_asr.contract.properties import BaseProperties
from standard_asr.runtime.config import BaseConfig
from standard_asr.runtime.interface import require_engine_protocol
from standard_asr.runtime.protocol_boundary import safe_class_name, safe_type_name
from standard_asr.runtime.redaction import (
    config_error_from_validation,
    safe_exception_summary,
)

if TYPE_CHECKING:  # pragma: no cover
    from standard_asr.runtime.interface import StandardASR


logger = logging.getLogger(__name__)

#: Python entry point group that :func:`discover_models` scans for installed models.
ENTRYPOINT_GROUP: str = "standard_asr.models"


class ASRFactory(Protocol):
    """Callable that creates a ``StandardASR`` instance.

    Plugin entry points must resolve to a callable matching this protocol.
    Typically a function or class constructor that accepts optional configuration.

    Example:
        >>> def create_asr(**kwargs) -> StandardASR:
        ...     return MyASREngine(**kwargs)
    """

    def __call__(self, *args: Any, **kwargs: Any) -> StandardASR:
        """Create and return a ``StandardASR`` engine instance."""
        ...


def pep503_normalize(name: str) -> str:
    """Normalize *name* according to PEP 503 rules.

    Args:
        name: Original distribution name.

    Returns:
        Normalized name in lowercase with runs of ``[-_.]`` replaced by ``-``.
    """
    return re.sub(r"[-_.]+", "-", name.lower())


def _parse_entrypoint_name(name: str, *, declaration: bool = False) -> tuple[str, str, str]:
    """Parse an entry point name into ``(declared_id, canonical_id, model_name)``.

    The *declared* engine id is the verbatim left segment; the *canonical* id is
    its PEP 503 normalization, which is the registry/routing identity so
    that ``my_engine`` and ``my-engine`` resolve to one engine.

    The ``declaration`` flag separates the two contexts this parser serves:

    - **Lookup** (``declaration=False``, the public :func:`parse_entrypoint_name`
      path used by :meth:`ModelRegistry.spec`/:meth:`~ModelRegistry.keys_by_engine`):
      a bare ``"faster-whisper"`` is a convenience alias for the engine's default
      ``"faster-whisper/"`` -- callers query the default without typing the
      trailing slash.
    - **Declaration** (``declaration=True``, the ``discover_models`` /
      compliance path that reads ``pyproject.toml`` keys): the contract requires
      the explicit ``<engine_id>/<model_name>`` form. A slash-less key is
      rejected here, because ``plugin-entry-points.md`` defines only
      ``<engine_id>/<model_name>`` and the explicit-default ``<engine_id>/``; a
      bare ``"faster-whisper"`` is an unspecified third form (most often a typo
      that dropped ``/<model_name>``). ``discover_models`` decides whether that
      rejection is fatal (strict) or a warn-and-accept default.

    Args:
        name: Entry point name (a ``pyproject.toml`` key when ``declaration`` is
            ``True``, a lookup query otherwise).
        declaration: Whether *name* is a plugin's declared key (strict form) as
            opposed to a lookup query (lenient default alias).

    Returns:
        Tuple of the declared engine id, its PEP 503 canonical form, and the
        model name (possibly empty).

    Raises:
        EntrypointValidationError: If the name does not meet formatting rules,
            or is a slash-less declaration.
    """
    if "/" not in name:
        if declaration:
            raise EntrypointValidationError(
                f"Entry point name {name!r} has no '/'. Declare it as "
                f"{name + '/'!r} for the engine's default model, or "
                f"{name + '/<model_name>'!r} for a named preset "
                "(<engine_id>/<model_name>; a slash-less name is not a valid "
                "entry point key)."
            )
        declared_id, model_name = name, ""
    else:
        parts = name.split("/")
        if len(parts) != 2:
            raise EntrypointValidationError(
                f"Invalid entry point name {name!r}. Use '<engine_id>/<model_name>'."
            )
        declared_id, model_name = parts[0], parts[1]
    validate_engine_id(declared_id)
    validate_model_name(model_name)
    return declared_id, pep503_normalize(declared_id), model_name


def parse_entrypoint_name(name: str) -> tuple[str, str]:
    """Parse a model lookup key into ``(engine_id, model_name)``.

    The returned ``engine_id`` is the **PEP 503 canonical** routing identity,
    not necessarily the verbatim declared segment: ``my_engine`` and
    ``my-engine`` both yield ``my-engine`` so they resolve to a single engine.

    This is the **lookup** parser (used by :meth:`ModelRegistry.spec` and
    :meth:`~ModelRegistry.keys_by_engine`): a slash-less ``name`` is a convenience
    alias for the engine's default model, so ``"faster-whisper"`` parses to
    ``("faster-whisper", "")`` -- the same as ``"faster-whisper/"``. The stricter
    declaration-side form (which requires the explicit slash) is enforced by
    ``discover_models`` when it reads plugin keys, not here.

    Args:
        name: Model lookup key (``<engine_id>`` or ``<engine_id>/<model_name>``).

    Returns:
        Tuple containing the canonical engine identifier and model name
        (possibly empty).

    Raises:
        EntrypointValidationError: If the name does not meet formatting rules.
    """
    _, canonical_id, model_name = _parse_entrypoint_name(name)
    return canonical_id, model_name


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Metadata for a discovered ASR model entry point.

    Attributes:
        model_id: Full routing key (``engine_id/model_name``), built from the
            **canonical** engine id.
        engine_id: PEP 503 canonical engine identifier and routing identity
            (for example, ``faster-whisper``). This is the unique engine discriminator.
        declared_engine_id: The verbatim engine id as declared in the entry
            point (for example, ``faster_whisper``, which canonicalizes to the
            ``faster-whisper`` routing ``engine_id``). Kept for diagnostics
            only; never used for routing. Equals ``engine_id`` when already
            canonical. Note an upper-case form such as ``Faster_Whisper`` can
            never appear here: the declared id is validated before normalization
            and rejects upper case outright (``plugin-entry-points.md`` naming
            table), unlike the non-canonical-but-valid ``_``/``.`` separators
            which are folded.
        model_name: Model preset name (for example, ``large-v3``), or empty for default.
        entry_point: The underlying ``importlib.metadata.EntryPoint`` object.

    Note:
        Instances are created by ``discover_models()``. Use ``load_factory()``
        to get the callable that constructs the ASR engine.
    """

    model_id: str
    engine_id: str
    model_name: str
    entry_point: EntryPoint
    declared_engine_id: str = ""

    def load_factory(self) -> ASRFactory:
        """Load the factory callable for this entry point.

        Returns:
            Callable that creates a ``StandardASR`` instance when invoked.

        Raises:
            FactoryLoadError: Entry point failed to load or is not callable.
        """
        try:
            target = self.entry_point.load()
        except Exception as exc:  # noqa: BLE001
            # load() executes arbitrary plugin module code, so exc can be
            # ANYTHING -- including a pydantic ValidationError whose repr
            # echoes the offending input. safe_exception_summary (not {exc!r})
            # keeps the interpolated text input-echo-free.
            message = (
                f"Failed to load entry point target for {self.model_id!r}: "
                f"{safe_exception_summary(exc)}"
            )
            raise FactoryLoadError(message) from exc
        if not callable(target):
            raise FactoryLoadError(
                f"Entry point target for {self.model_id!r} is not callable "
                f"(got {type(target).__name__})."
            )
        return target  # type: ignore[return-value]

    def engine_class(self) -> type[StandardASR]:
        """Resolve the engine **class** without instantiating it.

        This enables reading class-level ``ClassVar`` metadata
        (``declared_capabilities``, ``declared_metadata``, ``properties``,
        ``provider_params_type``)
        without calling the factory -- which the standard requires to be
        possible "without instantiation or authentication". Instantiating a
        cloud engine would force credential resolution and a heavy ``__init__``,
        turning an unauthenticated metadata read into a denial-of-service vector.

        The entry-point target is *loaded* (its module is imported) but never
        *called*. Resolution rules:

        - If the target is itself a class, it is returned directly.
        - If the target is a function (the common factory pattern), **only its
          return annotation** is resolved and, if it names a concrete class,
          that class is returned. The resolver deliberately does not evaluate the whole
          annotation namespace (for example, via :func:`typing.get_type_hints`): an
          unrelated parameter carrying an unresolvable forward reference must
          not turn a static metadata read into a ``FactoryLoadError``
          (metadata must stay readable without instantiation).

        Returns:
            The engine class declaring the static metadata.

        Raises:
            FactoryLoadError: The target failed to load, or the class cannot be
                determined without calling the factory (for example, a factory with no
                concrete return annotation). Callers SHOULD fall back to
                instantiation only when they explicitly accept that cost.
        """
        target = self.load_factory()
        if inspect.isclass(target):
            return self._ensure_engine_class(target)

        returned = self._resolve_return_annotation(target)
        if inspect.isclass(returned):
            return self._ensure_engine_class(returned)

        raise FactoryLoadError(
            f"Cannot resolve the engine class for {self.model_id!r} without "
            "instantiation. The entry point is a factory whose return annotation "
            f"is not a concrete class (got {returned!r}). Either expose the engine "
            "class directly as the entry point, or annotate the factory with the "
            "concrete engine return type so its static metadata is readable "
            "without calling it."
        )

    def _resolve_return_annotation(self, target: ASRFactory) -> object:
        """Resolve **only** the factory's return annotation.

        Unlike :func:`typing.get_type_hints`, this never evaluates parameter
        annotations, so an unrelated unresolvable forward reference on a
        parameter does not block reading the engine class. A string return
        annotation (for example, under ``from __future__ import annotations``) is
        resolved by a bounded attribute walk over the factory's own module
        globals -- never ``eval`` -- so only a plain name or dotted name is
        accepted and an annotation string cannot execute arbitrary code.

        Args:
            target: The loaded factory callable.

        Returns:
            The resolved return annotation object, or ``inspect.Signature.empty``
            when the factory has no return annotation.

        Raises:
            FactoryLoadError: The return annotation is a string that is not a
                plain/dotted name, or names a symbol that cannot be resolved.
        """
        try:
            annotation = inspect.signature(target).return_annotation
        except (TypeError, ValueError) as exc:
            raise FactoryLoadError(
                f"Cannot resolve the engine class for {self.model_id!r} without "
                f"instantiation: the factory has no inspectable signature ({exc!r}). "
                "Annotate the factory with a concrete engine return type."
            ) from exc

        if annotation is inspect.Signature.empty:
            # No return annotation at all. ``inspect.Signature.empty`` is itself
            # a class (``inspect._empty``), so return ``None`` to route the caller
            # to its "not a concrete class" guidance rather than mis-resolving it.
            return None
        if not isinstance(annotation, str):
            return annotation

        module = inspect.getmodule(target)
        globalns = getattr(module, "__dict__", {})
        # Resolve the (string) return annotation WITHOUT eval. A factory's return
        # type is a concrete engine class -- a plain name or a dotted name -- so a
        # bounded attribute walk over the factory module's globals covers every
        # legitimate case while refusing to execute arbitrary expressions (for example, a
        # malicious ``__import__(...)`` or ``os.system(...)`` annotation string).
        # Anything that is not a plain/dotted name is an authoring error, reported
        # the same way as a name that fails to resolve.
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", annotation):
            raise FactoryLoadError(
                f"Cannot resolve the engine class for {self.model_id!r} without "
                f"instantiation: the factory's return annotation {annotation!r} is "
                "not a plain name or dotted name. Annotate the factory with a "
                "concrete engine return type."
            )
        parts = annotation.split(".")
        try:
            resolved: object = globalns[parts[0]]
            for part in parts[1:]:
                resolved = getattr(resolved, part)
            return resolved
        except (KeyError, AttributeError) as exc:
            raise FactoryLoadError(
                f"Cannot resolve the engine class for {self.model_id!r} without "
                f"instantiation: failed to resolve the factory's return "
                f"annotation {annotation!r} ({exc!r}). Annotate the factory with "
                "a concrete engine return type."
            ) from exc

    def _ensure_engine_class(self, cls: type) -> type[StandardASR]:
        """Validate ``cls`` is recognizably an engine class, then cast.

        ``StandardASR`` is a ``runtime_checkable`` :class:`typing.Protocol` with
        non-method (``ClassVar``) members, so ``issubclass`` against it raises
        ``TypeError``; engines are also structural and need not subclass
        :class:`~standard_asr.runtime.interface.EngineBase`. The check therefore duck-types
        on the **unambiguous** engine marker: ``transcribe``, the always-present
        defining method of every engine. This converts
        a misconfigured entry point that resolves to a wholly unrelated class
        (for example, one pointed at the engine's ``Config`` object, which commonly
        exposes generic names like ``properties`` / ``supports``) into a clear
        :class:`~standard_asr.contract.exceptions.FactoryLoadError` instead of a later
        ``AttributeError``.

        The check is intentionally narrow: per-attribute completeness (a class
        that has ``transcribe`` but is missing ``declared_capabilities``,
        ``declared_metadata``, or ``properties``) is the job of the compliance
        suite, which emits precise diagnostics. Metadata readers consume those
        attributes defensively through ``getattr``, so a degenerate but
        intentional engine is still tolerated. The check rejects only classes
        that lack the defining engine method, plus the one identifiable
        always-wrong case below.

        The :class:`~standard_asr.runtime.interface.StandardASR` protocol is rejected
        explicitly. It is ``runtime_checkable`` so its ``transcribe`` is a real
        method that would pass the duck-type below, yet it carries none of the
        engine's ``ClassVar`` metadata -- annotating the factory ``-> StandardASR``
        (the most common authoring mistake, called out in
        ``plugin-entry-points.md``) would otherwise resolve here and let discovery
        silently report MISSING capabilities / a ``None`` config schema far from
        the real cause. A protocol is never a concrete engine, so this is a
        deterministic error, not a degenerate-but-intentional engine.

        Args:
            cls: The resolved candidate engine class.

        Returns:
            ``cls``, typed as a Standard ASR engine class.

        Raises:
            FactoryLoadError: If ``cls`` is a ``typing.Protocol`` (for example, the
                ``StandardASR`` protocol itself) or does not expose
                ``transcribe``.
        """
        if getattr(cls, "_is_protocol", False):
            raise FactoryLoadError(
                f"Entry point {self.model_id!r} resolves to the {cls.__name__!r} "
                "Protocol, not a concrete engine class. A protocol exposes no "
                "class-level metadata (declared_capabilities / declared_metadata / "
                "properties / config_type), so discovery cannot read it. Annotate the factory "
                "with your concrete engine class (for example, '-> FasterWhisperASR'), "
                "not the StandardASR protocol (see plugin-entry-points.md)."
            )
        if not callable(getattr(cls, "transcribe", None)):
            raise FactoryLoadError(
                f"Entry point {self.model_id!r} resolves to {cls.__name__!r}, which does not "
                "expose the defining Standard ASR engine method 'transcribe'. "
                "Check the entry-point target (a common mistake is pointing it at "
                "the engine's Config or Properties class instead of the engine)."
            )
        return typing.cast("type[StandardASR]", cls)


class ModelInfo(BaseModel):
    """The identity of one discovered model, as JSON-ready data.

    Its fields come from the entry point's name alone, so producing it
    imports no plugin. The reference server's ``GET /v1/models`` returns a
    list of these, and ``standard-asr list --json`` prints the same list.
    :class:`ModelSpec` holds the same identity plus the entry point and the
    declared engine id.

    Attributes:
        key: Model key in ``engine_id/model_name`` format.
        engine_id: Canonical engine identifier.
        model_name: Model preset name, or ``""`` for the engine's default
            preset.

    Raises:
        ValueError: If validation fails.
    """

    # `model_name` is a deliberate API field; opt out of pydantic's `model_`
    # protected namespace so it does not warn (the warning fires on older
    # pydantic, for example, the lower-bounds lane's 2.5).
    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    key: str = Field(..., description="Model key in 'engine/model' format.")
    engine_id: str = Field(..., description="Canonical engine identifier.")
    model_name: str = Field(
        ..., description="Model preset name; empty for the engine's default preset."
    )


def _missing_class_declaration_error(name: str) -> EngineContractError:
    """Build the error for an engine class without a typed ``properties`` ClassVar.

    :meth:`ModelRegistry.create` raises it from two seams: the class preflight
    (class resolvable, declaration untyped -- construction never starts) and
    the post-construction check (class unresolvable without construction, so
    the verdict lands on ``type(engine)``). One builder keeps both seams
    telling the author the same thing.

    Args:
        name: Model key named in the message.

    Returns:
        The typed contract error, ready to raise.
    """
    return EngineContractError(
        f"Engine {name!r} does not declare class-level 'properties' "
        "as a BaseProperties ClassVar readable without instantiation. "
        "Declare properties once, as a ClassVar."
    )


@final
class ModelRegistry:
    """Container for discovered ASR engine factories.

    ModelRegistry holds the results of plugin discovery and provides methods to
    list, query, and instantiate ASR engines. It does **not** perform discovery
    itself—use ``discover_models()`` to create a populated registry.

    **Typical Usage:**

        >>> from standard_asr import discover_models
        >>> registry = discover_models()
        >>>
        >>> # List all available models
        >>> registry.names()  # ['faster-whisper/large-v3', 'whisper/base', ...]
        >>>
        >>> # Create an ASR instance
        >>> asr = registry.create("faster-whisper/large-v3", device="cuda")
        >>> result = asr.transcribe(audio)

    **Key Methods:**

    - ``names()``: List all discovered model keys.
    - ``keys_by_engine(engine_id)``: List models for a specific engine.
    - ``create(name, **kwargs)``: Instantiate an ASR engine.
    - ``spec(name)``: Get metadata for a model.

    Note:
        Use ``discover_models()`` to create a ModelRegistry. Do not instantiate directly
        unless you're providing custom entry points for testing.
    """

    def __init__(
        self,
        specs: Mapping[str, ModelSpec],
        *,
        shadowed_engine_ids: set[str] | None = None,
    ) -> None:
        """Initialize with a mapping of model specs (internal use).

        Args:
            specs: Mapping of ``engine_id/model_name`` keys to specs.
            shadowed_engine_ids: Engine ids contributed by more than one
                distribution (an engine-identity collision). Routing on these is
                ambiguous; consumers may surface or reject them.
        """
        self._specs: dict[str, ModelSpec] = dict(specs)
        self._shadowed_engine_ids: set[str] = set(shadowed_engine_ids or set())

    @property
    def shadowed_engine_ids(self) -> set[str]:
        """Engine ids provided by more than one distribution.

        Returns:
            A copy of the set of ambiguous engine ids. Empty when discovery
            found no engine-identity collisions.
        """
        return set(self._shadowed_engine_ids)

    def names(self) -> list[str]:
        """List all discovered model keys, sorted alphabetically.

        Returns:
            List of model keys (for example, ``['faster-whisper/large-v3', 'whisper/base']``).
        """
        return sorted(self._specs.keys())

    def keys_by_engine(self, engine_id: str) -> list[str]:
        """List all model keys for a specific engine.

        The argument is PEP 503-normalized to the canonical routing identity
        before matching, so a non-canonical form (for example, ``my_engine``)
        resolves to the same engine as :meth:`spec` / :meth:`create` -- the
        stored ``engine_id`` is already canonical.

        Args:
            engine_id: Engine identifier (for example, ``faster-whisper``). Any PEP 503
                equivalent form (``Faster_Whisper``, ``faster.whisper``) matches.

        Returns:
            List of matching model keys, sorted alphabetically.

        Example:
            >>> registry.keys_by_engine("faster-whisper")
            ['faster-whisper/', 'faster-whisper/large-v3', 'faster-whisper/small']
        """
        canonical = pep503_normalize(engine_id)
        return sorted(key for key, spec in self._specs.items() if spec.engine_id == canonical)

    def spec(self, name: str) -> ModelSpec:
        """Get metadata for a model.

        Args:
            name: Model key in ``engine_id/model_name`` format.

        Returns:
            ``ModelSpec`` containing entry point metadata.

        Raises:
            EntrypointValidationError: Model not found or invalid name format.
        """
        engine_id, model_name = parse_entrypoint_name(name)
        key = f"{engine_id}/{model_name}"
        try:
            return self._specs[key]
        except KeyError as exc:
            available = ", ".join(self.names()) or "<none>"
            raise EntrypointValidationError(
                f"Model {key!r} not found. Available models: {available}"
            ) from exc

    def get_factory(self, name: str) -> ASRFactory:
        """Get the factory callable for a model (without instantiating).

        This is a raw accessor: the returned callable and anything it
        constructs have not passed the engine gate or ``create()``'s
        contract checks. Use :meth:`create` to construct an engine with
        those checks applied.

        Args:
            name: Model key in ``engine_id/model_name`` format.

        Returns:
            Callable that creates a ``StandardASR`` instance.

        Raises:
            EntrypointValidationError: Model not found.
            FactoryLoadError: Entry point failed to load.
        """
        return self.spec(name).load_factory()

    def engine_class(self, name: str) -> type[StandardASR]:
        """Resolve a model's engine class without instantiating it.

        Use this to read class-level metadata (``declared_capabilities``,
        ``declared_metadata``, ``properties``, ``provider_params_type``) for
        discovery, UI generation, and REST endpoints without paying the cost or
        authentication requirements of constructing the engine. See
        :meth:`ModelSpec.engine_class`. This is a raw accessor: resolution
        does not run the engine gate, so the callers that need the gate
        (:meth:`create`, the per-model server endpoints, compliance) run it
        on the result themselves.

        Args:
            name: Model key in ``engine_id/model_name`` format.

        Returns:
            The engine class.

        Raises:
            EntrypointValidationError: Model not found.
            FactoryLoadError: Entry point failed to load, or the class cannot be
                determined without calling the factory.
        """
        return self.spec(name).engine_class()

    def config_schema(self, name: str) -> dict[str, Any] | None:
        """Return the JSON Schema of a model's init config, without instantiation.

        Resolves the engine class and reads its ``config_type`` ClassVar. This
        is the discovery path for settings UIs: an application can
        render a configuration form for an engine **before** constructing it --
        construction may require the very values (credentials, default
        language) the form is meant to collect. Secret fields carry the
        ``format: password`` / ``writeOnly: true`` markers in the schema, so a
        schema-driven UI renders them safely.

        Args:
            name: Model key in ``engine_id/model_name`` format.

        Returns:
            The config JSON Schema, or ``None`` when the engine does not
            declare a class-level ``config_type``.

        Raises:
            EntrypointValidationError: Model not found.
            FactoryLoadError: Entry point failed to load, the engine class
                cannot be determined without calling the factory,
                ``config_type`` is not a ``BaseConfig`` subclass, or its JSON
                Schema cannot be generated.
            EngineContractError: The engine class does not declare typed
                ``properties`` (AR.1 fail-closed line gate).
            ProtocolCompatibilityError: The engine class declares a protocol
                line this core does not support -- its config semantics are
                not interpretable, so no schema is projected.
        """
        engine_class = self.engine_class(name)
        require_engine_protocol(engine_class)
        config_type = getattr(engine_class, "config_type", None)
        if config_type is None:
            return None
        if not (isinstance(config_type, type) and issubclass(config_type, BaseConfig)):
            raise FactoryLoadError(
                f"Engine class for {name!r} declares config_type={config_type!r}, "
                "which is not a BaseConfig subclass. Fix the engine's 'config_type' "
                "ClassVar (it must reference the engine's init-config model)."
            )
        try:
            return config_type.model_json_schema()
        except PydanticInvalidForJsonSchema as exc:
            # A legitimate BaseConfig subclass can still be un-schematizable
            # (for example, `arbitrary_types_allowed` with a client-handle field). Both
            # consumers of this schema (`standard-asr show` and the server's
            # config-schema route) must degrade loudly, not crash.
            raise FactoryLoadError(
                f"Engine class for {name!r} declares "
                f"config_type={config_type.__name__}, whose JSON Schema cannot "
                "be generated. Every config_type field must be JSON-Schema "
                "representable (the schema feeds 'standard-asr show' and "
                f"GET /v1/config-schema/...). Underlying error: {exc}"
            ) from exc

    def create(self, name: str, /, *args: Any, **kwargs: Any) -> StandardASR:
        """Create an ASR engine instance.

        This is the **primary method** for instantiating ASR engines. It loads the
        factory and invokes it with the provided arguments.

        Args:
            name: Model key (for example, ``"faster-whisper/large-v3"``).
            *args: Positional arguments passed to the factory.
            **kwargs: Keyword arguments passed to the factory (for example, ``device="cuda"``).

        Returns:
            ``StandardASR`` instance ready for transcription.

        Raises:
            EntrypointValidationError: Model not found.
            FactoryLoadError: Entry point failed to load or is not callable.
            ProtocolCompatibilityError: The engine declares a protocol line
                this core does not support (AR.1). The gate runs here -- the
                one construction path every toolchain consumer shares -- so a
                mismatched installed plugin fails loudly at creation instead
                of transcribing with possibly drifted semantics; when the
                engine class is resolvable without construction, the line is
                checked BEFORE the factory runs, so a construction-time fault
                (a missing credential, say) cannot mask the mismatch behind a
                configuration diagnosis.
            EngineContractError: The engine's ``properties`` is missing or
                not a ``BaseProperties`` instance (its protocol line cannot
                be established, which is less knowable than a wrong line,
                so creation fails closed), the class does not declare typed
                ``properties`` as a ClassVar (the class declaration is the
                authoritative copy that ``show``, compliance, and the
                per-model endpoints read without constructing the engine;
                when the class is resolvable without construction this is
                refused BEFORE the factory runs, for the same masking
                reason as the line preflight), the factory returned an
                instance of a class other than the resolved declared class
                (those class readers describe the declared class, so the
                class that runs must be exactly it), or the
                instance properties do not
                equal the class-level declaration (a divergent instance
                would let the class readers and the running engine
                disagree).
            ConfigError: The model needs configuration that was missing or
                invalid (a required credential, a bad ``default_language``, and so on).
                A construction-time pydantic ``ValidationError`` -- whether from
                the bare constructor or an engine's own validator -- is wrapped
                into ``ConfigError`` with the offending input scrubbed, so a
                caller can ``except ConfigError`` uniformly. The wrap ASSERTS
                the type's ownership contract: a factory's construction-time
                ``ValidationError`` means the supplied configuration was
                rejected (the documented bare-constructor pattern). An engine
                whose factory lets a NON-config internal ``ValidationError``
                escape construction mis-asserts that contract -- in-band the
                two are indistinguishable, so the compliance suite's zero-arg
                construction check (``engine_construction_failed``) polices
                it, not consumer-side guessing. (The reference
                server maps construction-time config faults by fault
                ownership: absent required config -> 503, anything else ->
                scrubbed 500 -- never a caller-blaming 422, since its
                construction is zero-arg; the CLI maps them to usage exit 2,
                since its invoker owns the config and the env.) Use
                :meth:`config_schema` to
                discover what configuration a model requires.

        Example:
            >>> asr = registry.create("faster-whisper/large-v3", device="cuda")
            >>> result = asr.transcribe(audio)
        """
        factory = self.get_factory(name)
        engine_id = self.spec(name).engine_id
        if engine_id in self._shadowed_engine_ids:
            # Surface the engine-identity ambiguity again at the point of use, not
            # only at discovery -- routing to a shadowed engine_id is never silent.
            logger.warning(
                "Creating model %r whose engine_id %r is provided by more than one "
                "distribution; config.engine routing is ambiguous. Install only one "
                "distribution that provides this engine_id.",
                name,
                engine_id,
            )
        # Class-level contract preflight (AR.1): when the engine class is
        # resolvable without construction, its declaration is judged BEFORE
        # the factory runs. Gating only after construction let a
        # construction-time fault -- a missing credential, say -- mask the
        # verdict: the operator was sent debugging configuration for an
        # engine this core cannot use at all. The masking argument covers
        # the whole class contract, not only the line: an untyped class
        # declaration is certain to be refused by the checks below, so
        # running the factory first could only trade that certain verdict
        # for an irrelevant construction failure. Only an unresolvable
        # class (a factory without a concrete return annotation -- itself
        # a class-metadata contract violation compliance reports) falls
        # through to the post-construction checks.
        try:
            preflight_class: type[StandardASR] | None = self.spec(name).engine_class()
        except FactoryLoadError:
            preflight_class = None
        if preflight_class is not None:
            try:
                require_engine_protocol(preflight_class)
            except EngineContractError as exc:
                raise _missing_class_declaration_error(name) from exc
        try:
            engine = factory(*args, **kwargs)
        except ValidationError as exc:
            # An engine that builds its config via the bare constructor (not
            # Config.from_env) raises a raw pydantic ValidationError; wrap it as
            # ConfigError here too so create() has the same explicit, secret-safe
            # error contract as from_env (EC-1). Engines using from_env already
            # raise ConfigError, which propagates through unwrapped.
            raise config_error_from_validation(
                exc, prefix=f"Invalid configuration for {name!r}"
            ) from exc
        if preflight_class is not None and type(engine) is not preflight_class:
            # Bind the returned instance to the class the preflight judged
            # (AR.1). Every class-read surface (show, compliance, the
            # per-model endpoints) projects the DECLARED class, so a factory
            # returning any other class -- an ordinary covariant return: a
            # subclass carrying its own declarations -- would have one class
            # certified and projected while another executes. Exact identity,
            # not isinstance: a subclass may override any class-level
            # contract surface (declared_metadata, capabilities, templates).
            raise EngineContractError(
                f"Engine {name!r} factory returned an instance of "
                f"{safe_type_name(engine)!r}, not the declared class "
                f"{safe_class_name(preflight_class)!r} its entry point "
                "resolves to. Discovery, show, compliance, and the "
                "per-model endpoints describe the declared class, but the "
                "returned class is what runs -- when the two differ, what "
                "was checked is not what runs. Annotate the factory with, "
                "and return, exactly one concrete engine class."
            )
        # AR.1 line gate at the shared construction seam (see Raises):
        # fail-closed, including a missing or untyped declaration -- an
        # engine whose protocol line cannot be established is less knowable
        # than one on a wrong line.
        properties = require_engine_protocol(engine)
        class_properties = inspect.getattr_static(type(engine), "properties", None)
        if not isinstance(class_properties, BaseProperties):
            # The CLASS declaration is the authoritative one (AR.1): show,
            # compliance, and the per-model endpoints read it without
            # instantiation, so an engine whose typed declaration exists only
            # on the instance would be creatable here yet rejected by every
            # class-read surface -- the same split fail-open would reopen.
            # Reachable only through an unresolvable class (preflight refused
            # the resolvable untyped case before construction).
            raise _missing_class_declaration_error(name)
        if class_properties != properties:
            # One authoritative declaration: discovery/show/metadata read the
            # CLASS while the runtime gates read the INSTANCE, so an instance
            # that shadows the class declaration (an honest
            # rebuild-from-config mistake) would split those surfaces.
            raise EngineContractError(
                f"Engine {name!r} instance properties do not equal its "
                "class-level declaration. Declare properties once, as a "
                "ClassVar."
            )
        return engine

    def __len__(self) -> int:  # pragma: no cover
        return len(self._specs)

    def __iter__(self) -> Iterator[str]:  # pragma: no cover
        return iter(self.names())

    def __repr__(self) -> str:  # pragma: no cover
        return f"ModelRegistry({self.names()!r})"


def _gather_entry_points(eps: Iterable[EntryPoint] | None = None) -> EntryPoints:
    """Gather entry points from the standard_asr.models group (internal)."""
    if eps is not None:
        return EntryPoints(list(eps))
    return entry_points(group=ENTRYPOINT_GROUP)


def discover_models(
    eps: Iterable[EntryPoint] | None = None,
    *,
    strict: bool = False,
    on_conflict: str = "warn_keep_first",
) -> ModelRegistry:
    """Discover all installed ASR plugins and return a registry.

    This is the **main entry point** for the plugin discovery system. It scans
    the ``standard_asr.models`` entry point group and returns a ``ModelRegistry``
    containing all discovered ASR engine factories.

    Args:
        eps: Custom entry points for testing. Leave ``None`` for normal discovery.
        strict: If ``True``, raise on invalid entry points. Default: ``False`` (warn only).
        on_conflict: How to handle duplicate model keys:

            - ``"warn_keep_first"``: Keep first, warn about duplicates (default).
            - ``"replace"``: Use latest, warn about replacement.

    Returns:
        ``ModelRegistry`` containing all discovered models.

    Raises:
        EntrypointValidationError: (strict mode) Invalid entry points detected.
        ValueError: Unknown ``on_conflict`` value.

    Example:
        >>> from standard_asr import discover_models
        >>> registry = discover_models()
        >>> print(registry.names())
        ['faster-whisper/large-v3', 'whisper/base', ...]
        >>> asr = registry.create("faster-whisper/large-v3")
    """
    if on_conflict not in {"warn_keep_first", "replace"}:
        raise ValueError("on_conflict must be 'warn_keep_first' or 'replace'.")

    found = _gather_entry_points(eps)
    logger.debug("Discovering Standard ASR models: %d entry points located.", len(found))

    specs: MutableMapping[str, ModelSpec] = {}
    errors: list[str] = []
    # Engine-identity collision: the same engine_id MUST come from a single
    # distribution. Accumulated over every legally named entry point -- *before*
    # ``on_conflict`` may drop a duplicate model key -- so that two distributions
    # providing the same model name (the more common collision) are still both
    # counted. The set semantics dedupe a single distribution's many models.
    engine_dists: dict[str, set[str]] = {}

    for ep in found:
        if ep.group != ENTRYPOINT_GROUP:
            logger.debug("Skipping entry point with unexpected group: %r", ep)
            continue
        try:
            # ``declaration=True``: a plugin key is held to the explicit
            # ``<engine_id>/<model_name>`` contract, so a slash-less key (an
            # unspecified third form, usually a dropped ``/<model_name>``) is an
            # EntrypointValidationError handled below -- strict raises, default
            # warns and skips, exactly like any other malformed key.
            # The lenient slash-less alias remains available on the lookup side
            # (``parse_entrypoint_name`` / ``spec`` / ``keys_by_engine``).
            declared_id, engine_id, model_name = _parse_entrypoint_name(ep.name, declaration=True)
            # Route on the PEP 503 canonical id. A non-canonical declared
            # id (for example, ``my_engine``) is folded to its canonical form so it
            # cannot masquerade as a distinct engine, and so it collides with
            # ``my-engine`` here exactly as it already does in env routing.
            key = f"{engine_id}/{model_name}"
            spec = ModelSpec(
                model_id=key,
                engine_id=engine_id,
                model_name=model_name,
                entry_point=ep,
                declared_engine_id=declared_id,
            )
        except EntrypointValidationError as exc:
            dist = getattr(ep, "dist", None)
            dist_label = f" (dist={dist})" if dist is not None else ""
            message = f"Invalid entry point name {ep.name!r}{dist_label}: {exc}"
            if strict:
                errors.append(message)
            else:
                logger.warning(message)
            continue

        if declared_id != engine_id:
            logger.info(
                "engine_id %r is not PEP 503 normalized; routing it as %r.",
                declared_id,
                engine_id,
            )

        # Count this provider for collision detection *before* ``on_conflict`` can
        # drop the spec: when two distributions expose the same model key, dropping
        # one survivor must not hide that two distributions claim this engine_id.
        engine_dists.setdefault(engine_id, set()).add(_dist_identity(ep))

        if key in specs and on_conflict == "warn_keep_first":
            logger.warning(
                "Duplicate model key %r detected. Keeping %r; ignoring %r.",
                key,
                specs[key].entry_point,
                ep,
            )
            continue
        if key in specs and on_conflict == "replace":
            logger.warning(
                "Duplicate model key %r detected. Replacing %r with %r.",
                key,
                specs[key].entry_point,
                ep,
            )

        specs[key] = spec

    # Engine-identity collision: the same engine_id MUST come from a single
    # distribution. Two different distributions both claiming engine_id="whisper"
    # (whether via distinct model names or the SAME model key) make
    # ``config.engine`` routing ambiguous. ``engine_dists`` is populated inside
    # the loop above so a duplicate model key resolved by ``on_conflict`` still
    # counts both providers.
    shadowed: dict[str, set[str]] = {
        engine_id: dists for engine_id, dists in engine_dists.items() if len(dists) > 1
    }
    for engine_id, dists in shadowed.items():
        message = (
            f"Engine-identity collision: engine_id {engine_id!r} is provided by "
            f"multiple distributions ({', '.join(sorted(dists))}). "
            "config.engine routing is ambiguous; install only one provider for "
            "this engine_id, or have authors choose distinct engine_ids."
        )
        if strict:
            errors.append(message)
        else:
            logger.warning(message)

    if strict and errors:
        joined = "\n".join(f"- {message}" for message in errors)
        raise EntrypointValidationError("Invalid entry points detected:\n" + joined)

    registry = ModelRegistry(specs, shadowed_engine_ids=set(shadowed))
    logger.info("Discovered %d Standard ASR model(s).", len(registry))
    return registry


def _dist_identity(ep: EntryPoint) -> str:
    """Return a provider identity for *ep* used in engine-identity collision detection.

    Normally this is the PEP 503-normalized distribution name. When the entry
    point carries no distribution metadata (for example, the ``eps=`` test-injection /
    custom-registry path), every such entry point would otherwise collapse to a
    single ``"<unknown>"`` sentinel, hiding a real collision between two
    distinct providers of the same engine id. Discovery instead falls back to the entry
    point's ``module:attr`` target so two genuinely different dist-less
    providers still register as distinct identities.

    Args:
        ep: The entry point to inspect.

    Returns:
        The normalized distribution name, or an ``ep:<module:attr>`` identity
        derived from the entry point target when no distribution is available.
    """
    dist = getattr(ep, "dist", None)
    name = getattr(dist, "name", None) if dist is not None else None
    if name:
        return pep503_normalize(name)
    return f"ep:{ep.value}"


__all__ = [
    "ASRFactory",
    "ENTRYPOINT_GROUP",
    "ModelInfo",
    "ModelRegistry",
    "ModelSpec",
    "discover_models",
    "parse_entrypoint_name",
    "pep503_normalize",
]


if __name__ == "__main__":  # pragma: no cover
    # The old print-based demo was removed (AGENTS: no print in library code);
    # exiting silently here would read as "no models discovered" to someone
    # debugging plugin visibility, so point at the real tool loudly instead.
    raise SystemExit(
        "This module has no CLI; run `standard-asr list` to inspect the "
        "discovered models (add --strict-discovery to fail on invalid entry "
        "points)."
    )
