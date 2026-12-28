# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Registries: config classes under a name, which a YAML config picks by ``type:``.

Each kind of component a run can swap has a registry: a base config class, and
the subclasses registered under a name. A config field marked with the
registry's ``slot`` accepts any registered class, chosen by the YAML's ``type:``.
Samudra's own classes register the same way a plugin's do::

    import samudra as sam

    @sam.register_model("unet_with_memory")
    class UNetWithMemoryConfig(sam.config.SamudraConfig):
        carry: bool = True

        def build(self, data: sam.OceanData) -> sam.Emulator: ...

.. code-block:: yaml

    model:
      type: unet_with_memory
      carry: false

The decorator gives the class its ``type`` field, so a subclass of a registered
class doesn't redeclare it. A name that's already registered raises, naming
where it came from; ``replace=True`` replaces it on purpose, a built-in too.

A registration runs when its module is imported, which happens in one of three
ways:

- a script imports the module before it builds a config;
- a config lists the module under ``plugins:``, and ``from_yaml`` and the
  ``samudra`` commands import it before validating the rest;
- an installed package names a module as an entry point in the
  ``samudra.plugins`` group, which ``from_yaml`` and the ``samudra`` commands
  load. ``import samudra`` loads none.

A run's saved config records, under ``plugin_sources``, the package and version
each plugin type came from.
"""

import contextlib
import dataclasses
import functools
import importlib
import importlib.metadata
import logging
import types
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Annotated, Any, Generic, Literal, TypeVar, Union, cast

import pydantic
from pydantic import BaseModel
from pydantic.fields import FieldInfo

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "samudra.plugins"

C = TypeVar("C", bound=BaseModel)
# A registered class keeps its own type for type checkers.
T = TypeVar("T", bound=BaseModel)


@dataclasses.dataclass(frozen=True)
class Source:
    """Where a registered class came from: its module, and the package that
    installed it, if any.
    """

    module: str
    distribution: str | None = None
    version: str | None = None

    def __str__(self) -> str:
        if self.distribution is None:
            return f"module {self.module}"
        return f"{self.distribution} {self.version} (module {self.module})"


@dataclasses.dataclass(frozen=True, eq=False)
class Slot:
    """Marks a config field that takes any class a registry holds.

    Put it in the field's annotation, around the registry's base class, for
    example ``Annotated[BaseModelConfig, MODELS.slot]``, or
    ``Annotated[ScheduleConfig, SCHEDULES.slot] | None``. Type checkers see the
    base class; validation accepts every registered class.
    """

    registry: "Registry[Any]"


class Registry(Generic[C]):
    """A category's registered config classes, by name.

    ``base`` is the category's config base class; it declares ``type: str``,
    which each registered class narrows to its own name. ``infer_type`` names
    the type of a mapping that has no ``type:``, so configs written before the
    category had a registry still load.
    """

    def __init__(
        self,
        category: str,
        base: type[C],
        *,
        infer_type: Callable[[dict[str, Any]], str] | None = None,
    ) -> None:
        if "type" not in base.model_fields:
            raise TypeError(f"{base.__name__} must declare `type: str` to register")
        self.category = category
        self.base = base
        self.slot = Slot(self)
        self._infer_type = infer_type
        self._entries: dict[str, tuple[type[C], Source]] = {}

    def register(
        self, name: str, *, replace: bool = False
    ) -> Callable[[type[T]], type[T]]:
        """A class decorator that registers the class under ``name``."""

        def decorate(cls: type[T]) -> type[T]:
            if not (isinstance(cls, type) and issubclass(cls, self.base)):
                raise TypeError(
                    f"A {self.category} must subclass {self.base.__name__}; got {cls!r}"
                )
            if name in self._entries and not replace:
                raise ValueError(
                    f"The {self.category} type {name!r} is already registered by "
                    f"{self._entries[name][1]}. Pass replace=True to replace it."
                )
            cls.model_fields["type"] = FieldInfo(
                annotation=Literal[name],  # type: ignore[arg-type]
                default=name,
                description=f"The {self.category} type.",
            )
            cls.model_rebuild(force=True)
            self._entries[name] = (cast(type[C], cls), _source_of(cls))
            _rebuild_configs()
            return cast(type[T], cls)

        return decorate

    def names(self) -> list[str]:
        return sorted(self._entries)

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def __getitem__(self, name: str) -> type[C]:
        return self._entries[name][0]

    def source(self, name: str) -> Source:
        return self._entries[name][1]

    def annotation(self) -> Any:
        """The type a slot takes: the union of the registered classes, picked
        by ``type``, with the type inferred where a config predates it.
        """
        classes = [cls for cls, _ in self._entries.values()]
        if not classes:
            raise RuntimeError(f"No {self.category} types are registered")
        check = pydantic.BeforeValidator(self._check)
        if len(classes) == 1:
            return Annotated[classes[0], check]
        return Annotated[
            Union[tuple(classes)],  # noqa: UP007 - a union built at run time
            pydantic.Field(discriminator="type"),
            check,
        ]

    def _check(self, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        if "type" not in value:
            if self._infer_type is None:
                raise ValueError(
                    f"A {self.category} needs a `type:`, one of {self.names()}"
                )
            value = {"type": self._infer_type(value), **value}
        if value["type"] not in self._entries:
            raise ValueError(
                f"Unknown {self.category} type {value['type']!r}; registered "
                f"types are {self.names()}. A {self.category} from other code "
                f"registers with @samudra.register_{self.category} when its module "
                "is imported: import it in your script, list it under `plugins:` "
                f"in the config, or install a package that names it as a "
                f"{ENTRY_POINT_GROUP!r} entry point. A saved run's config lists "
                "where its plugin types came from under `plugin_sources`."
            )
        return value


# The registries, so a late registration can rebuild every config that uses one.
_REGISTRIES: list[Registry[Any]] = []
# Configs build only once their module has defined every registry's built-ins.
_open = False
# Set while a plugin module loads, so its registrations know their package.
_loading: Source | None = None
_entry_points_loaded = False


def new_registry(
    category: str,
    base: type[C],
    *,
    infer_type: Callable[[dict[str, Any]], str] | None = None,
) -> Registry[C]:
    registry = Registry(category, base, infer_type=infer_type)
    _REGISTRIES.append(registry)
    return registry


def registries() -> list[Registry[Any]]:
    """Every category's registry."""
    return list(_REGISTRIES)


def open_registries() -> None:
    """Let registrations rebuild configs; ``samudra.config`` calls this once
    its built-in classes are registered and its configs are defined.
    """
    global _open
    _open = True
    _rebuild_configs()


def import_plugins(modules: Iterable[str]) -> None:
    """Import each module, so its registrations run (a config's ``plugins:``)."""
    for module in modules:
        with _loading_from(_module_source(module)):
            importlib.import_module(module)


def load_entry_points() -> None:
    """Import the modules installed packages name in the ``samudra.plugins``
    entry-point group, once per process.
    """
    global _entry_points_loaded
    if _entry_points_loaded:
        return
    for entry_point in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        distribution = entry_point.dist
        source = Source(
            entry_point.module,
            distribution.name if distribution is not None else None,
            distribution.version if distribution is not None else None,
        )
        logger.info("Loading Samudra plugin %s", source)
        with _loading_from(source):
            entry_point.load()
    # Only once every plugin has loaded: one that fails raises again next time.
    _entry_points_loaded = True


def plugin_modules() -> list[str]:
    """The modules that registered types other than Samudra's, which a fresh
    process imports to know the same types. A script's own types are left out:
    a process the script spawns runs it again.
    """
    return sorted(
        {
            source.module
            for registry in _REGISTRIES
            for source in (registry.source(name) for name in registry.names())
            if source.distribution != "samudra"
            and source.module not in ("__main__", "__mp_main__")
        }
    )


def plugin_sources(config: BaseModel) -> dict[str, str]:
    """Where each plugin type ``config`` uses came from, by ``category/name``.

    Samudra's own types are left out.
    """
    sources = {}
    for value in _registered_values(config):
        for registry in _REGISTRIES:
            name = getattr(value, "type", None)
            if (
                isinstance(name, str)
                and name in registry
                and registry[name] is type(value)
            ):
                source = registry.source(name)
                if source.distribution != "samudra":
                    sources[f"{registry.category}/{name}"] = str(source)
    return dict(sorted(sources.items()))


@contextlib.contextmanager
def _loading_from(source: Source) -> Iterator[None]:
    global _loading
    previous, _loading = _loading, source
    try:
        yield
    finally:
        _loading = previous


def _source_of(cls: type) -> Source:
    if _loading is not None and cls.__module__.startswith(_loading.module):
        return dataclasses.replace(_loading, module=cls.__module__)
    return _module_source(cls.__module__)


def _module_source(module: str) -> Source:
    top = module.partition(".")[0]
    if top == "samudra":
        import samudra

        return Source(module, "samudra", samudra.__version__)
    distributions = _distributions().get(top, [])
    if len(distributions) != 1:
        return Source(module)
    (distribution,) = distributions
    return Source(module, distribution, importlib.metadata.version(distribution))


@functools.cache
def _distributions() -> Mapping[str, list[str]]:
    """Installed packages by the top-level modules they provide (slow: cached)."""
    return importlib.metadata.packages_distributions()


def _registered_values(value: Any) -> Iterator[BaseModel]:
    """Every config inside ``value``, at any depth."""
    if isinstance(value, BaseModel):
        yield value
        for name in type(value).model_fields:
            yield from _registered_values(getattr(value, name))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _registered_values(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _registered_values(item)


# Rebuilding the configs that hold slots.


def _rebuild_configs() -> None:
    """Point every slot at its registry's current classes, then rebuild each
    config that holds one, innermost first, so outer configs see the change.
    """
    if not _open:
        return
    from samudra.config_base import TopLevelConfig

    roots: list[type[BaseModel]] = list(_subclasses(TopLevelConfig))
    for registry in _REGISTRIES:
        roots += [cls for cls, _ in registry._entries.values()]
    order: list[type[BaseModel]] = []
    holds: dict[type[BaseModel], bool] = {}
    for root in roots:
        _visit(root, order, holds)
    for cls in order:
        if not holds[cls]:
            continue
        for name, field in list(cls.model_fields.items()):
            if (widened := _widen_field(field)) is not None:
                cls.model_fields[name] = widened
        cls.model_rebuild(force=True)


def _subclasses(cls: type) -> Iterator[type]:
    for subclass in cls.__subclasses__():
        yield subclass
        yield from _subclasses(subclass)


def _visit(
    cls: type[BaseModel],
    order: list[type[BaseModel]],
    holds: dict[type[BaseModel], bool],
) -> bool:
    """Whether ``cls`` holds a slot, at any depth; appends it to ``order`` after
    every config it holds.
    """
    if cls in holds:
        return holds[cls]
    holds[cls] = False  # Guards against a config that holds itself.
    found = False
    for field in cls.model_fields.values():
        for annotation in [field.annotation, *field.metadata]:
            for inner in _configs_in(annotation):
                found |= _visit(inner, order, holds)
        found |= _has_slot(field)
    holds[cls] = found
    order.append(cls)
    return found


def _configs_in(annotation: Any) -> Iterator[type[BaseModel]]:
    """The configs a type annotation refers to, including every class that a
    slot inside it takes.
    """
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
        return
    if isinstance(annotation, Slot):
        for cls, _ in annotation.registry._entries.values():
            yield cls
        return
    if typing.get_origin(annotation) is Annotated:
        yield from _configs_in(annotation.__origin__)
        for item in annotation.__metadata__:
            yield from _configs_in(item)
        return
    for arg in typing.get_args(annotation):
        yield from _configs_in(arg)


def _has_slot(field: FieldInfo) -> bool:
    if any(isinstance(item, Slot) for item in field.metadata):
        return True
    return _slot_in(field.annotation) is not None


def _slot_in(annotation: Any) -> Slot | None:
    if typing.get_origin(annotation) is Annotated:
        for item in annotation.__metadata__:
            if isinstance(item, Slot):
                return item
    for arg in typing.get_args(annotation):
        if (slot := _slot_in(arg)) is not None:
            return slot
    return None


def _widen_field(field: FieldInfo) -> FieldInfo | None:
    """``field`` with each slot in it taking its registry's current classes."""
    slots = [item for item in field.metadata if isinstance(item, Slot)]
    if slots:
        (slot,) = slots
        # The slot is the field's own annotation: rebuild it from the registry,
        # keeping the field's default and description.
        widened = FieldInfo.from_annotated_attribute(
            Annotated[slot.registry.annotation(), slot],  # type: ignore[arg-type]
            field.default
            if field.default_factory is None
            else pydantic.Field(default_factory=field.default_factory),
        )
        widened.description = field.description
        widened.title = field.title
        return widened
    if _slot_in(field.annotation) is None:
        return None
    widened = FieldInfo.merge_field_infos(field)
    widened.annotation = _widen_annotation(field.annotation)
    return widened


def _widen_annotation(annotation: Any) -> Any:
    if typing.get_origin(annotation) is Annotated:
        for item in annotation.__metadata__:
            if isinstance(item, Slot):
                return Annotated[item.registry.annotation(), item]
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if not args:
        return annotation
    widened = tuple(_widen_annotation(arg) for arg in args)
    if origin in (Union, types.UnionType):
        return Union[widened]  # noqa: UP007
    return origin[widened] if len(widened) > 1 else origin[widened[0]]
