# SPDX-FileCopyrightText: The Standard ASR Authors
# SPDX-License-Identifier: Apache-2.0

"""List installed models and load the plugin for a selected key.

:func:`discover_models` reads the ``standard_asr.models`` entry points in the current environment.
Each one names an engine and a preset, for example ``faster-whisper/tiny``. Listing the keys does
not import the plugins. Inspecting a class or creating an engine does.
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
    """Construct an engine for one registered preset.

    An entry point can refer to an engine class or a callable that returns an instance of that
    class. For a function, annotate the return value with the concrete class. A return annotation
    of ``StandardASR`` alone prevents :meth:`ModelSpec.engine_class` from reading declarations
    without construction.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> StandardASR:
        """Create an engine using the caller's settings.

        Args:
            *args: Positional arguments the plugin accepts.
            **kwargs: Settings for this engine.

        Returns:
            The configured engine. Its class must match the one reported for this preset.
        """
        ...


def pep503_normalize(name: str) -> str:
    """Return the PEP 503 spelling used to compare engine or distribution names.

    Args:
        name: Name to normalize. This function does not validate a declaration.

    Returns:
        The lowercase name with each run of hyphens, underscores and periods replaced by a single
        hyphen. For example, ``"Demo__ASR"`` becomes ``"demo-asr"``.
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
    """Parse a lookup key into the canonical engine ID and the original preset name.

    A key without a slash looks up the empty default preset. An installed entry point must include
    the slash, even when it declares that default.

    Args:
        name: A key such as ``"my_engine/Base"``, ``"my_engine/"`` or ``"my_engine"``. Both
            spellings of the default log a warning for the empty preset name.

    Returns:
        The pair ``("my-engine", "Base")`` for the first example or ``("my-engine", "")`` for
        either default spelling.

    Raises:
        EntrypointValidationError: If there is more than one slash or either part fails
            validation. The engine ID must already be lowercase.
    """
    _, canonical_id, model_name = _parse_entrypoint_name(name)
    return canonical_id, model_name


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Describe a registered model without importing the plugin.

    Use :meth:`ModelRegistry.spec` for the entry corresponding to a key. Calling
    :meth:`load_factory` or :meth:`engine_class` can then run the plugin's module code.

    Attributes:
        model_id: Full canonical key, including the slash for a default preset.
        engine_id: Normalized ID used for lookup, for example ``"faster-whisper"``.
        model_name: Case-sensitive preset name, or ``""`` for the default.
        entry_point: Python entry point with the import target and, when available, distribution
            metadata.
        declared_engine_id: Original spelling, for example ``"faster_whisper"``. Discovery
            preserves it for diagnostics. The empty default supports manual construction.
    """

    model_id: str
    engine_id: str
    model_name: str
    entry_point: EntryPoint
    declared_engine_id: str = ""

    def load_factory(self) -> ASRFactory:
        """Import and return this entry point's callable without invoking it.

        Returns:
            A class or other callable. Loading alone does not verify the protocol or the result of
            a future call.

        Raises:
            FactoryLoadError: If loading raises an exception or the target is not callable.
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
        """Find the class that declares metadata for this preset without calling the factory.

        A class entry point supplies the class directly. For a function, only the return
        annotation matters. It must identify a class with a callable ``transcribe`` method. A
        string annotation must resolve by name or dotted attribute lookup in the factory module.
        Protocol classes and expressions such as unions do not identify a single engine class.

        Returns:
            The declared class. This lookup does not check the protocol version or the rest of the
            interface.

        Raises:
            FactoryLoadError: If importing the target or resolving the class fails.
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
    """Identify one installed model in a JSON listing.

    The CLI's ``list --json`` and the server's ``GET /v1/models`` report these fields from the
    registry. They do not need to import the plugin or load the model. Constructing this object
    checks field types, but it does not look up the key.

    Attributes:
        key: Canonical model key, including the slash.
        engine_id: Normalized part before the slash.
        model_name: Preset name after the slash. The default preset has an empty name.

    Raises:
        ValidationError: If a required field is missing or invalid, or the input contains extra
            fields.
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
    """Look up models from one discovery run.

    Call :func:`discover_models` to get a registry. Repeat discovery after installing a plugin.
    Iteration yields the same sorted keys as :meth:`names` and ``len(registry)`` counts keys.
    Calling :meth:`spec` reads only metadata. Use :meth:`engine_class` or :meth:`config_schema`
    when importing the selected plugin is acceptable.
    """

    def __init__(
        self,
        specs: Mapping[str, ModelSpec],
        *,
        shadowed_engine_ids: set[str] | None = None,
    ) -> None:
        """Copy a set of model declarations, for example in a test.

        Args:
            specs: Map from canonical model keys to :class:`ModelSpec` objects.
            shadowed_engine_ids: Canonical IDs claimed by more than one distribution.
        """
        self._specs: dict[str, ModelSpec] = dict(specs)
        self._shadowed_engine_ids: set[str] = set(shadowed_engine_ids or set())

    @property
    def shadowed_engine_ids(self) -> set[str]:
        """A copy of the canonical engine IDs claimed by multiple distributions.

        Check this set even if every preset has a distinct key. Two packages can still disagree on
        what one engine ID means.
        """
        return set(self._shadowed_engine_ids)

    def names(self) -> list[str]:
        """Return all canonical model keys in sorted order.

        Returns:
            One key per registered preset. The list is empty if discovery found no valid entries.
        """
        return sorted(self._specs.keys())

    def keys_by_engine(self, engine_id: str) -> list[str]:
        """List the presets registered under an engine ID.

        Args:
            engine_id: Engine name without a preset. The filter normalizes its argument directly,
                so ``"MY_ENGINE"`` matches ``"my-engine"``. Lookup by full model key validates the
                spelling first and rejects an uppercase engine ID.

        Returns:
            Matching canonical keys in sorted order, or an empty list if there is no match.
        """
        canonical = pep503_normalize(engine_id)
        return sorted(key for key, spec in self._specs.items() if spec.engine_id == canonical)

    def spec(self, name: str) -> ModelSpec:
        """Look up an entry point without importing its module.

        Args:
            name: Model key accepted by :func:`parse_entrypoint_name`. An engine ID alone selects
                its default preset.

        Returns:
            The registered :class:`ModelSpec`.

        Raises:
            EntrypointValidationError: If the key is invalid or no such preset is registered.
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
        """Load the callable for a registered model without constructing an engine.

        Use :meth:`create` for a checked instance. Calling the returned factory yourself bypasses
        the registry's protocol, identity and configuration error checks.

        Args:
            name: Model key or engine ID for a default preset.

        Returns:
            The plugin's class or factory function.

        Raises:
            EntrypointValidationError: If the key is invalid or unknown.
            FactoryLoadError: If importing the factory fails or the target is not callable.
        """
        return self.spec(name).load_factory()

    def engine_class(self, name: str) -> type[StandardASR]:
        """Read a model's class declaration without constructing an instance.

        This imports the plugin. See :meth:`ModelSpec.engine_class` for the return annotation that
        a factory must supply. Call :func:`require_engine_protocol` before interpreting the class
        properties.

        Args:
            name: Model key or engine ID for a default preset.

        Returns:
            The class that declares properties, metadata and capabilities for the preset.

        Raises:
            EntrypointValidationError: If the key is invalid or unknown.
            FactoryLoadError: If the plugin fails to load or does not identify an engine class.
        """
        return self.spec(name).engine_class()

    def config_schema(self, name: str) -> dict[str, Any] | None:
        """Read the configuration schema without calling the factory.

        This imports the plugin, resolves the declared class and checks its protocol version. A
        settings form can use the schema before the user supplies credentials.

        Args:
            name: Model key or engine ID for a default preset.

        Returns:
            The JSON Schema for ``config_type``, or ``None`` if the class has no configuration
            model.

        Raises:
            EntrypointValidationError: If the key is invalid or unknown.
            FactoryLoadError: If the class cannot be loaded, ``config_type`` is not a
                :class:`BaseConfig` subclass or Pydantic cannot generate a JSON Schema for a
                field.
            EngineContractError: If the class lacks typed properties.
            ProtocolCompatibilityError: If the class declares an unsupported protocol version.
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
        """Construct the selected engine and check its class, properties and protocol.

        The registry loads the factory. When the class can be resolved, the registry checks the
        protocol before construction and requires the result to have exactly that class. Otherwise
        it calls the factory and checks the resulting instance. This allows some factories that
        fail :meth:`engine_class` to construct an engine. A compliant plugin must still support
        class inspection.

        The instance must have typed properties equal to its class declaration. The registry
        does not compare the declared model ID with the entry point key. Run
        :func:`~standard_asr.compliance.check_entrypoints` with construction enabled to check
        that they match.

        The factory receives your arguments unchanged. A Pydantic validation error becomes
        a :class:`ConfigError` with sanitized details. Plugin authors should keep unrelated
        validation failures out of that path. Other factory exceptions can propagate.

        Args:
            name: Model key, passed positionally. An engine ID alone selects its default preset.
            *args: Positional arguments for the factory.
            **kwargs: Initialization settings, such as a device. See :meth:`config_schema`.

        Returns:
            A configured engine. A successful return does not establish that the model files are
            ready or that inference can start.

        Raises:
            EntrypointValidationError: If the key is invalid or unknown.
            FactoryLoadError: If the entry point fails to load or is not callable.
            ProtocolCompatibilityError: If the class or instance declares an unsupported protocol
                version.
            EngineContractError: If the factory returns the wrong class, a required properties
                declaration is missing or invalid, or instance and class properties disagree.
            ConfigError: If the plugin rejects the settings or construction raises a Pydantic
                validation error.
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
    """Read the installed presets and return a registry without importing plugins.

    A duplicate key and a shared engine ID are separate problems. Two entries can have the same
    full key after normalization. The conflict policy chooses one and logs a warning, even in
    strict mode. Two distributions claiming one normalized engine ID also create a collision, even
    if their preset names differ. The registry records such IDs in
    :attr:`ModelRegistry.shadowed_engine_ids` unless strict mode rejects discovery.

    Args:
        eps: Supply entry points directly to skip the environment scan. Only the
            ``standard_asr.models`` group counts. Entries without a distribution name use their
            import target as the provider identity.
        strict: Reject invalid declarations and engine ID collisions together after the scan. By
            default, discovery logs warnings, skips invalid entries and keeps the remaining
            models.
        on_conflict: For duplicate keys, ``"warn_keep_first"`` keeps the first entry and
            ``"replace"`` keeps the last. Do not rely on package enumeration order to choose a
            provider.

    Returns:
        A :class:`ModelRegistry` for this scan. A plugin can be discoverable but fail to import or
        initialize later.

    Raises:
        ValueError: If the conflict policy is unknown.
        EntrypointValidationError: In strict mode, if any declaration is invalid or multiple
            providers claim an engine ID.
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
