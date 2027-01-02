# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Registries: config classes under a name, which a YAML config picks by ``type:``.

Each kind of component a run can swap has a registry: a base config class, and
the subclasses registered under a name. A config field marked with the
registry's ``slot`` accepts any registered class, chosen by the YAML's ``type:``.
A bare name is short for a type with its default fields: ``loss: mse`` means
``loss: {type: mse}``. Samudra's own classes register the same way a plugin's
do::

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
where it came from, unless the new class is the same definition run again: a
class with the same ``__module__`` and ``__qualname__`` as the one registered,
as when a notebook cell runs again (notebook code, in Jupyter and Colab alike,
is module ``__main__``) or a module is reloaded. That class replaces the old
one, as running a definition again rebinds its name. So:

- two cells that define classes of the same name and register them under the
  same name are one definition run twice: the later replaces the earlier;
- a definition run again under a new name registers the new name, and the old
  name keeps the old class, as a renamed function's old name keeps the old
  function in a notebook;
- Samudra's own types are defined in its modules, which a plugin's classes
  aren't, so a plugin can't replace one by accident;
- a class defined in a function (``<locals>`` in its qualified name) is a new
  definition each call, so a function that registers one raises when it's
  called again.

``replace=True`` replaces a type defined elsewhere on purpose, a built-in too.

A plugin whose own parts vary makes a registry for them with
:func:`new_registry` (``samudra.new_registry``), from a config base class
that may be abstract, and registers classes with its ``register`` decorator.
Making a registry again from the same definition of its base class, as running
the cell that makes it again does, sets the same registry up again with no
types, so the configs that hold its slot reject every type until its types
register again.

:func:`isolated` undoes, when its block ends, every registration and registry
made inside it, and forgets the modules first imported there that registered
types, so a plugin's tests, or two versions of a plugin, don't see each
other's types.

A registration runs when its module is imported, which happens in one of three
ways:

- a script imports the module before it builds a config;
- a config lists the module, or its ``.py`` file, under ``plugins:`` (or a
  command passes ``--plugins``), and ``from_yaml`` and the ``samudra``
  commands import it before validating the rest;
- an installed package names a module as an entry point in the
  ``samudra.plugins`` group, which ``from_yaml`` and the ``samudra`` commands
  load. ``import samudra`` loads none.

A run's saved config records, under ``plugin_sources``, the package and version
each plugin type came from.
"""

import contextlib
import copy
import dataclasses
import functools
import importlib
import importlib.metadata
import logging
import sys
import types
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Generic, Literal, TypeVar, Union, cast

import pydantic
from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from samudra.config_base import (
    TopLevelConfig,
    config_classes,
    configs_in,
    configs_in_annotation,
)

__all__ = [
    "ENTRY_POINT_GROUP",
    "import_plugins",
    "isolated",
    "load_entry_points",
    "new_registry",
    "Registry",
    "Slot",
    "Source",
]

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "samudra.plugins"

C = TypeVar("C", bound=BaseModel)
# A registered class keeps its own type for type checkers.
T = TypeVar("T", bound=BaseModel)


@dataclasses.dataclass(frozen=True)
class Source:
    """Where a registered class came from: the module whose import registered
    it, and the package that installed that module, if any.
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
    which each registered class narrows to its own name. It may be abstract.
    ``infer_type`` names the type of a mapping that has no ``type:``, so
    configs written before the category had a registry still load.
    ``decorator`` names the decorator that registers a class, for error
    messages; without it they name the registry's ``register``.
    """

    def __init__(
        self,
        category: str,
        # Not ``type[C]``: mypy rejects an abstract class there (python/mypy#4717).
        base: Callable[..., C],
        *,
        infer_type: Callable[[dict[str, Any]], str] | None = None,
        decorator: str | None = None,
    ) -> None:
        self.category = category
        self.slot = Slot(self)
        # Whether Samudra made it; see new_registry.
        self._builtin = False
        self._configure(base, infer_type, decorator)

    def _configure(
        self,
        base: Callable[..., C],
        infer_type: Callable[[dict[str, Any]], str] | None,
        decorator: str | None,
    ) -> None:
        """Set the registry up from scratch, with no types registered. A
        registry made again is set up again in place, so the slots of configs
        already defined follow it.
        """
        if not (isinstance(base, type) and issubclass(base, BaseModel)):
            raise TypeError(f"A registry's base must be a config class; got {base!r}")
        if "type" not in base.model_fields:
            raise TypeError(f"{base.__name__} must declare `type: str` to register")
        self.base = cast(type[C], base)
        self._infer_type = infer_type
        self._decorator = (
            f"@{decorator}"
            if decorator is not None
            else f"the {self.category} registry's `register` decorator"
        )
        self._entries: dict[str, tuple[type[C], Source]] = {}

    def register(
        self, name: str, *, replace: bool = False
    ) -> Callable[[type[T]], type[T]]:
        """A class decorator that registers the class under ``name``."""

        def decorate(cls: type[T]) -> type[T]:
            # Where the decorator ran, which may not be where the class is
            # defined: importing it registers the class again in a new process.
            caller = sys._getframe(1)
            registered_in = caller.f_globals.get("__name__", cls.__module__)
            if not (isinstance(cls, type) and issubclass(cls, self.base)):
                raise TypeError(
                    f"A {self.category} must subclass {self.base.__name__}; got {cls!r}"
                )
            taken = [n for n, (c, _) in self._entries.items() if c is cls and n != name]
            if taken:
                # A class has one `type`: a second name would take the first's.
                raise ValueError(
                    f"{cls.__name__} is already registered as {taken[0]!r}. To "
                    f"register it as {name!r} too, register a subclass of it."
                )
            source = _source_of(registered_in)
            if name in self._entries and self._entries[name][0] is cls:
                # The same class again, from wherever: it keeps its source.
                source = self._entries[name][1]
            elif name in self._entries and not replace:
                old = self._entries[name][0]
                if not _same_definition(old, cls):
                    raise ValueError(
                        f"The {self.category} type {name!r} is already registered "
                        f"by {self._entries[name][1]}, as {_qualified(old)}. Pass "
                        "replace=True to replace it."
                    )
                logger.info(
                    "Replacing the %s type %r: %s was defined again",
                    self.category,
                    name,
                    _qualified(cls),
                )
            cls.model_fields["type"] = FieldInfo(
                annotation=Literal[name],  # type: ignore[arg-type]
                default=name,
                description=f"The {self.category} type.",
            )
            cls.model_rebuild(force=True)
            self._entries[name] = (cast(type[C], cls), source)
            # Outermost first: a module mid-import began before the modules
            # it imports, so first appearances follow the order imports began.
            for module in reversed(_importing(caller)):
                _registering.setdefault(module)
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

    def type_of(self, value: dict[str, Any]) -> str | None:
        """The type a mapping names, or the one the registry infers for it;
        ``None`` if it names none and the registry infers none.
        """
        if "type" in value:
            return value["type"]
        return self._infer_type(value) if self._infer_type is not None else None

    def annotation(self, *, optional: bool = False, extra: tuple[Any, ...] = ()) -> Any:
        """The type a slot takes: the union of the registered classes, picked
        by ``type``, with the type inferred where a config predates it, and
        ``None`` too if ``optional``.

        The union is flat, with ``None`` among the classes, because the
        command line decodes a JSON value only for a union of configs it sees.
        """
        classes: list[Any] = [
            Annotated[cls, *extra] if extra else cls
            for cls, _ in self._entries.values()
        ]
        check = pydantic.BeforeValidator(self._check)
        if not classes:
            # Nothing validates until a type registers: _check rejects a type,
            # and _reject anything else.
            return Annotated[Any, pydantic.BeforeValidator(self._reject), check]
        choices: Any = Union[tuple(classes + [type(None)] * optional)]  # noqa: UP007
        if len(classes) == 1:
            return Annotated[choices, check]
        return Annotated[choices, _DISCRIMINATOR, check]

    def _reject(self, value: Any) -> Any:
        if value is None:
            return value
        raise ValueError(
            f"No {self.category} types are registered; register one with "
            f"{self._decorator}"
        )

    def _check(self, value: Any) -> Any:
        if isinstance(value, str):
            value = {"type": value}  # A type with its default fields.
        if not isinstance(value, dict):
            return value
        if "type" not in value:
            if self._infer_type is None:
                raise ValueError(
                    f"A {self.category} needs a `type:`, one of {self.names()}"
                )
            value = {"type": self._infer_type(value), **value}
        if value["type"] not in self._entries:
            raise ValueError(self._unknown(value["type"]))
        return value

    def _unknown(self, name: str) -> str:
        """What to say when no type is registered as ``name``."""
        return (
            f"Unknown {self.category} type {name!r}; registered "
            f"types are {self.names()}. A {self.category} from other code "
            f"registers with {self._decorator} when its module "
            "is imported: import it in your script, list it under `plugins:` "
            f"in the config, or install a package that names it as a "
            f"{ENTRY_POINT_GROUP!r} entry point. A saved run's config lists "
            "where its plugin types came from under `plugin_sources`."
        )


# Every slot's union picks its class by ``type``. One object for all registries,
# so a rebuild recognizes it in a field as the registry's, even in a field whose
# registry has since been made again or taken back.
_DISCRIMINATOR = pydantic.Field(discriminator="type")
# The registries, so a late registration can rebuild every config that uses one.
_REGISTRIES: list[Registry[Any]] = []
# Configs build only once their module has defined every registry's built-ins.
_open = False
# Set while a plugin module loads, so its registrations know their package.
_loading: Source | None = None
_entry_points_loaded = False
# Each module that has registered a type, or whose import led to one, in the
# order their imports began, kept after another module replaces its types: a
# fresh process must import them all, in this order, or importing one again
# collides with the replacement.
_registering: dict[str, None] = {}
# Each module that made a registry, or whose import led to one, so an
# isolated block can forget those it imported.
_making: dict[str, None] = {}


def _importing(caller: types.FrameType) -> list[str]:
    """The module that registered from ``caller``, and the modules whose
    imports led to it: each module mid-import on the stack below Samudra's
    own code (``import_plugins``, say, or Samudra registering its types).
    """
    modules = []
    frame: types.FrameType | None = caller
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        if module.partition(".")[0] == "samudra":
            break
        if frame is caller or frame.f_code.co_name == "<module>":
            modules.append(module)
        frame = frame.f_back
    return modules


def new_registry(
    category: str,
    base: Callable[..., C],
    *,
    infer_type: Callable[[dict[str, Any]], str] | None = None,
    decorator: str | None = None,
) -> Registry[C]:
    """A registry for a new category of config, chosen by ``type:``.

    ``base`` is the category's config base class, which declares ``type: str``
    and may be abstract (see :class:`Registry`). A field annotated
    ``Annotated[Base, REGISTRY.slot]`` then takes any class registered with
    ``@REGISTRY.register(name)``. A plugin makes a registry for parts of its
    own that vary, as Samudra does for models and losses.

    A category that's taken raises, unless its base class is the same
    definition as ``base`` (the same ``__module__`` and ``__qualname__``), as
    when a notebook runs the cell that makes it again. Then the registry is
    set up again from ``base``, with no types: it's the same object, so the
    configs that hold its slot validate against the types registered from
    then on, and reject every type until one is. Samudra's own registries are
    never made again.
    """
    frame = sys._getframe(1)
    for module in reversed(_importing(frame)):
        _making.setdefault(module)
    for existing in _REGISTRIES:
        if existing.category != category:
            continue
        if existing._builtin or not _same_definition(existing.base, base):
            raise ValueError(
                f"A registry for {category!r} already exists, with base "
                f"{_qualified(existing.base)}; pick another category name."
            )
        existing._configure(base, infer_type, decorator)
        _rebuild_configs()
        return existing
    registry = Registry(category, base, infer_type=infer_type, decorator=decorator)
    # Made by Samudra's own modules, as its built-in registries are.
    registry._builtin = (
        frame.f_globals.get("__name__", "").partition(".")[0] == "samudra"
    )
    _REGISTRIES.append(registry)
    return registry


def _same_definition(a: Any, b: Any) -> bool:
    """Whether two classes are one definition, run twice or the same: a
    notebook cell run again, or a module reloaded. A class defined in a
    function (``<locals>`` in its qualified name) is one definition per call,
    so two calls make two.
    """
    if a is b:
        return True
    where = (getattr(a, "__module__", None), getattr(a, "__qualname__", ""))
    if "<locals>" in where[1]:
        return False
    return where == (getattr(b, "__module__", None), getattr(b, "__qualname__", ""))


def _qualified(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def registries() -> list[Registry[Any]]:
    """Every category's registry."""
    return list(_REGISTRIES)


@contextlib.contextmanager
def isolated() -> Iterator[None]:
    """Undo, when the block ends, what happened to the registries inside it,
    even if it raises: registrations and replacements are taken back, and
    registries made inside it are gone. A module first imported inside the
    block that registered types is forgotten too, so importing it again
    registers them again.

    For a plugin's tests, say::

        import samudra as sam

        def test_my_loss_loads():
            with sam.registry.isolated():
                sam.register_loss("mine")(MyLossConfig)
                ...

    Loads Samudra's own types first, so they're never inside the block.

    The registries belong to the process, so a block isn't thread-safe: a
    registration another thread makes during it is undone too. Under
    pytest-xdist each worker is a process of its own, so blocks in different
    workers don't meet.
    """
    import samudra.config  # noqa: F401  (registers the built-ins)

    restore = _snapshot()
    try:
        yield
    finally:
        restore()


def _snapshot() -> Callable[[], None]:
    """A function that puts the registries back as they are now."""
    registries = list(_REGISTRIES)
    # What _configure sets, which making a registry again changes.
    states = [
        (r.base, r._infer_type, r._decorator, dict(r._entries)) for r in registries
    ]
    # Registering sets each class's ``type`` field to its name.
    type_fields = {
        cls: cls.model_fields["type"]
        for r in registries
        for cls, _ in r._entries.values()
    }
    registering = dict(_registering)
    making = dict(_making)
    modules = set(sys.modules)
    entry_points_loaded = _entry_points_loaded

    def restore() -> None:
        global _entry_points_loaded
        # Python keeps a module that imported, though what it registered or
        # made is now taken back: forget those that registered types or made a
        # registry, or imported one that did, so importing them again does it
        # again.
        imported = (set(_registering) - set(registering)) | (set(_making) - set(making))
        for module in imported - modules:
            if module.partition(".")[0] != "samudra":
                _forget(module)
        _REGISTRIES[:] = registries
        for registry, state in zip(registries, states, strict=True):
            (registry.base, registry._infer_type, registry._decorator, entries) = state
            registry._entries = dict(entries)
        for cls, field in type_fields.items():
            if cls.model_fields["type"] is not field:
                cls.model_fields["type"] = field
                cls.model_rebuild(force=True)
        _registering.clear()
        _registering.update(registering)
        _making.clear()
        _making.update(making)
        # Entry points loaded inside the block registered types that are now
        # taken back: the next load loads them again.
        _entry_points_loaded = entry_points_loaded
        _rebuild_configs()

    return restore


def _forget(module: str) -> None:
    """Take ``module`` out of ``sys.modules``, and off its package, which
    ``from package import module`` reads before ``sys.modules``.
    """
    forgotten = sys.modules.pop(module, None)
    parent, _, name = module.rpartition(".")
    package = sys.modules.get(parent)
    if forgotten is not None and getattr(package, name, None) is forgotten:
        delattr(package, name)


def open_registries() -> None:
    """Let registrations rebuild configs; ``samudra.config`` calls this once
    its built-in classes are registered and its configs are defined.
    """
    global _open
    _open = True
    _rebuild_configs()


def import_plugins(plugins: Iterable[str]) -> None:
    """Import each plugin, so its registrations run (a config's ``plugins:``).

    A plugin is a module name or the path of a ``.py`` file, relative to the
    working directory. A file imports as the module its name gives, with its
    directory put first on ``sys.path``, as Python does for a script, so it can
    import the modules beside it and processes spawned later find it.
    """
    for plugin in plugins:
        module = _plugin_module(plugin)
        with _loading_from(_module_source(module)):
            imported = importlib.import_module(module)
            # Inside the block, so what another module of that name
            # registered is taken back.
            if (
                plugin.endswith(".py")
                and Path(str(imported.__file__)).resolve() != Path(plugin).resolve()
            ):
                raise ImportError(
                    f"Plugin {plugin} would import as module `{module}`, but "
                    f"that name is {imported.__file__}. Rename the file."
                )


def _plugin_module(plugin: str) -> str:
    """The module a plugin imports as: itself, or a ``.py`` file's name."""
    if not plugin.endswith(".py"):
        return plugin
    path = Path(plugin).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Plugin file {plugin} (full path: {path}) not found")
    if not path.stem.isidentifier():
        raise ValueError(
            f"Plugin file {plugin} can't import as a module: rename it to a "
            "Python identifier and .py"
        )
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    return path.stem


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


def infer_from_fields(
    value: dict[str, Any], builtins: dict[str, type[BaseModel]], field: str
) -> str:
    """The type of a config written before its kind had ``type:``: the first
    of ``builtins``, in the order validation once tried them, with a field for
    each of the config's keys that names a built-in's field. Keys that name
    none, such as retired settings, are left to validation.
    """
    known = set().union(*(cls.model_fields for cls in builtins.values()))
    keys = value.keys() & known
    for name, cls in builtins.items():
        if keys <= cls.model_fields.keys():
            return name
    raise ValueError(
        f"Set {field}.type: no built-in type has all of the fields {sorted(keys)}"
    )


def plugin_modules() -> list[str]:
    """The modules that registered types other than Samudra's, or whose
    imports led to one, which a fresh process imports to know the same types.
    They come in the order their imports began, so replaying them repeats this
    process's imports. A script's own types are left out: a process the script
    spawns runs it again.
    """
    return [
        module
        for module in _registering
        if module.partition(".")[0] != "samudra"
        and module not in ("__main__", "__mp_main__")
    ]


def plugin_sources(config: BaseModel) -> dict[str, str]:
    """Where each plugin type ``config`` uses came from, by ``category/name``.

    Samudra's own types are left out.
    """
    sources = {}
    for value in configs_in(config):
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
    """Attribute registrations to ``source`` while a plugin loads. If it fails
    to load, take back what it registered, so a fixed copy can load in the same
    process (a notebook, say) without colliding with its own names.
    """
    global _loading
    previous, _loading = _loading, source
    restore = _snapshot()
    try:
        yield
    except BaseException:
        # Python forgets the module that raised; the snapshot forgets the
        # modules it imported that registered types.
        restore()
        raise
    finally:
        _loading = previous


def _source_of(module: str) -> Source:
    if _loading is not None and module.startswith(_loading.module):
        return dataclasses.replace(_loading, module=module)
    return _module_source(module)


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


# Rebuilding the configs that hold slots.


def _rebuild_configs() -> None:
    """Point every slot at its registry's current classes, then rebuild each
    config that holds one at any depth, innermost first, so outer configs see
    the change.
    """
    if not _open:
        return
    roots = [cls for r in _REGISTRIES for cls, _ in r._entries.values()]
    roots += _subclasses(TopLevelConfig)
    holds: dict[type[BaseModel], bool] = {}
    for cls in config_classes(*roots):
        fields = cls.model_fields.values()
        holds[cls] = any(_has_slot(field) for field in fields) or any(
            holds.get(inner, False)  # Absent: a config that holds itself.
            for field in fields
            for inner in configs_in_annotation(field.annotation)
        )
        if not holds[cls]:
            continue
        for name, field in list(cls.model_fields.items()):
            if (widened := _widen_field(field)) is not None:
                cls.model_fields[name] = widened
        cls.model_rebuild(force=True)


def _subclasses(cls: type) -> list[type]:
    return [s for sub in cls.__subclasses__() for s in [sub, *_subclasses(sub)]]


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
    optional = type(None) in typing.get_args(field.annotation)
    kept = [item for item in field.metadata if isinstance(item, _SlotMetadata)]
    extra = kept[0].items if kept else ()
    if not slots and optional:
        # ``Annotated[Base, slot, ...] | None``: the slot, or None. What else
        # the author put beside the slot applies to each type, not to None.
        for arg in typing.get_args(field.annotation):
            if typing.get_origin(arg) is Annotated and any(
                isinstance(item, Slot) for item in arg.__metadata__
            ):
                slots = [item for item in arg.__metadata__ if isinstance(item, Slot)]
                extra = tuple(i for i in arg.__metadata__ if not _from_registry(i))
    if slots:
        (slot,) = slots
        # The slot is the field's own annotation: take the registry's current
        # union, and keep the rest of the field (alias, description, other
        # metadata) as it was declared.
        union = FieldInfo.from_annotated_attribute(
            slot.registry.annotation(optional=optional, extra=extra),  # type: ignore[arg-type]
            PydanticUndefined,
        )
        widened = copy.copy(field)
        widened.annotation = union.annotation
        widened.discriminator = union.discriminator
        default = field.default
        if not isinstance(default, BaseModel):
            default = _default_of(field)
        merge = []
        if isinstance(default, BaseModel):
            # A config default becomes a factory, for two reasons. A top-level
            # config merges a default config's fields into the config it's
            # given, so another type would get the default's fields. And a
            # plugin may replace the default's type, whose class then differs.
            # A config of the default's type still updates the default.
            widened.default = PydanticUndefined
            widened.default_factory = partial(_current_default, slot.registry, default)
            merge = [
                pydantic.BeforeValidator(partial(_onto_default, slot.registry, default))
            ]
        # Pydantic runs before-validators last-declared first: the registry's
        # go first in the list, so the field's own validators see the input
        # before the registry checks its type.
        widened.metadata = [
            *union.metadata,
            *merge,
            *(item for item in field.metadata if not _from_registry(item)),
            *([_SlotMetadata(extra)] if extra else []),
            slot,
        ]
        return widened
    if _slot_in(field.annotation) is None:
        return None
    widened = FieldInfo.merge_field_infos(field)
    widened.annotation = _widen_annotation(field.annotation)
    return widened


def _current_default(registry: Registry[Any], default: BaseModel) -> BaseModel:
    """A fresh copy of a slot's default config, as the class now registered
    under its type, with the fields the default set.
    """
    name = default.type  # type: ignore[attr-defined]
    if name not in registry._entries:
        # The registry was made again without it, say.
        raise ValueError(registry._unknown(name))
    cls = registry[name]
    if cls is type(default):
        return default.model_copy(deep=True)
    return cls(**default.model_dump(exclude_unset=True, exclude={"type"}))


@dataclasses.dataclass(frozen=True)
class _SlotMetadata:
    """What an author put beside an optional slot, kept so every rebuild
    applies it to each type again.
    """

    items: tuple[Any, ...]


def _default_of(field: FieldInfo) -> Any:
    """A widened field's original default config, which its factory holds."""
    factory = field.default_factory
    if isinstance(factory, partial) and factory.func is _current_default:
        return factory.args[1]
    return None


def _onto_default(registry: Registry[Any], default: BaseModel, value: Any) -> Any:
    """A mapping that picks the default's type, explicitly or as the registry
    infers it, laid over the default; any other value as it is.
    """
    if not isinstance(value, dict):
        return value
    picked = value.get("type")
    if picked is None and registry._infer_type is not None:
        picked = registry._infer_type(value)
    if picked != default.type or picked not in registry._entries:  # type: ignore[attr-defined]
        # The registry's own check reports a type it doesn't hold.
        return value
    return {**_current_default(registry, default).model_dump(), **value}


def _from_registry(item: Any) -> bool:
    """Whether a field's metadata item is one a registry put there."""
    if isinstance(item, (Slot, _SlotMetadata)):
        return True
    if item is _DISCRIMINATOR:
        return True
    func = getattr(item, "func", None)
    if isinstance(func, partial) and func.func is _onto_default:
        return True
    owner = getattr(func, "__self__", None)
    return isinstance(item, pydantic.BeforeValidator) and isinstance(owner, Registry)


def _widen_annotation(annotation: Any) -> Any:
    if typing.get_origin(annotation) is Annotated:
        for item in annotation.__metadata__:
            if isinstance(item, Slot):
                extra = [i for i in annotation.__metadata__ if not _from_registry(i)]
                return Annotated[item.registry.annotation(), *extra, item]
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if not args:
        return annotation
    widened = tuple(_widen_annotation(arg) for arg in args)
    if origin in (Union, types.UnionType):
        return Union[widened]  # noqa: UP007
    return origin[widened] if len(widened) > 1 else origin[widened[0]]


def without_retyped(
    config: type[BaseModel], values: dict[str, Any], override: dict[str, Any]
) -> dict[str, Any]:
    """``values`` with each registered object to which ``override`` gives
    another type cut down to the fields that type declares, at any depth.

    Overrides merge into ``values`` field by field. For an object of another
    type, the old type's own fields would fail the new type's validation, so
    they're dropped (and logged); fields both types declare (an optimizer's
    ``weight_decay``, a subclass's inherited U-Net settings) are kept. A type
    is compared as written, or as the registry infers it for a mapping
    without ``type:``.
    """
    out = dict(values)
    for key, new in override.items():
        old = values.get(key)
        field = config.model_fields.get(key)
        if field is None or not isinstance(old, dict):
            continue
        if isinstance(new, str):
            new = {"type": new}  # A type's shorthand, as a slot accepts it.
        if not isinstance(new, dict):
            continue
        slot = next((m for m in field.metadata if isinstance(m, Slot)), None)
        if slot is None:
            inner = [
                c
                for c in (field.annotation, *typing.get_args(field.annotation))
                if isinstance(c, type) and issubclass(c, BaseModel)
            ]
            if inner:
                out[key] = without_retyped(inner[0], old, new)
            continue
        registry = slot.registry
        new_type = new.get("type")
        old_type = _type_or_none(registry, old)
        if new_type is not None and new_type != old_type:
            if new_type not in registry:
                continue  # Validation names the registered types.
            declared = registry[new_type].model_fields
            kept = {k: v for k, v in old.items() if k in declared and k != "type"}
            if dropped := sorted(set(old) - set(kept) - {"type"}):
                logger.warning(
                    f"{key}: type {new_type!r} from the command line replaces "
                    f"{old_type!r}, and doesn't take its fields {dropped}"
                )
            out[key] = without_retyped(registry[new_type], kept, new)
        elif old_type is not None and old_type in registry:
            out[key] = without_retyped(registry[old_type], old, new)
    return out


def _type_or_none(registry: Registry[Any], value: dict[str, Any]) -> str | None:
    """The type ``value`` names or implies, or ``None`` if it can't be told,
    as when its fields fit no type or several.
    """
    try:
        return registry.type_of(value)
    except ValueError:
        return None
