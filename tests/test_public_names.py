# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The public API: what ``samudra`` promises, and that it promises it consistently.

A name is public if ``samudra`` exports it, or if it is in the ``__all__`` of a
submodule ``samudra`` exports (AGENTS.md, "What is public"). These tests keep
that set coherent: every public module says what it exports, and no public
signature makes a user reach for an internal name.
"""

import dataclasses
import functools
import importlib
import inspect
import pkgutil
import types
import typing
from collections.abc import Iterator

import pytest

import samudra as sam


def public_modules() -> list[types.ModuleType]:
    return [
        getattr(sam, name)
        for name in sam.__all__
        if isinstance(getattr(sam, name), types.ModuleType)
    ]


def public_objects() -> dict[int, tuple[str, object]]:
    """Every public object, by ``id``, with the public path that names it.
    Getting each one also checks that every name in an ``__all__`` exists."""
    objects = {id(getattr(sam, n)): (f"sam.{n}", getattr(sam, n)) for n in sam.__all__}
    for module in public_modules():
        short = module.__name__.removeprefix("samudra.")
        for name in getattr(module, "__all__", ()):
            obj = getattr(module, name)
            objects.setdefault(id(obj), (f"sam.{short}.{name}", obj))
    return objects


def test_every_public_module_says_what_it_exports():
    # Without __all__, every name the module imports looks public.
    missing = [m.__name__ for m in public_modules() if not hasattr(m, "__all__")]
    assert not missing, f"public modules without __all__: {missing}"


@functools.cache
def _samudra_names() -> dict[str, object]:
    """Every name ``samudra``'s modules hold, by name: annotations name some
    types only under ``TYPE_CHECKING``, so resolving those needs them all."""
    names: dict[str, object] = {}
    for info in pkgutil.walk_packages(sam.__path__, "samudra."):
        if info.name.endswith("__main__"):
            continue  # entry points parse the command line when imported
        try:
            module = importlib.import_module(info.name)
        except ImportError:  # an optional dependency
            continue
        for name, value in vars(module).items():
            if not name.startswith("_") and not isinstance(value, types.ModuleType):
                names.setdefault(name, value)  # classes and type aliases
    return names


def _hints(obj: object) -> dict[str, object]:
    try:
        return typing.get_type_hints(obj, localns=_samudra_names())
    except Exception as error:  # an annotation that can't be resolved at runtime
        pytest.fail(f"can't resolve the annotations of {obj!r}: {error}")


def _surface(obj: object) -> Iterator[tuple[str, object]]:
    """What a user passes to, receives from, or implements on ``obj``: each
    annotation of its signature, and for a class, of its constructor, fields,
    public methods and properties."""
    if inspect.isclass(obj):
        if (
            dataclasses.is_dataclass(obj)
            or getattr(obj, "_is_protocol", False)
            or hasattr(obj, "model_fields")  # a config
        ):
            yield from _hints(obj).items()
        for name, member in vars(obj).items():
            if name.startswith("_") and name not in ("__init__", "__call__"):
                continue
            if isinstance(member, property):
                for accessor in (member.fget, member.fset):
                    if accessor is not None:
                        yield from ((name, t) for t in _hints(accessor).values())
            elif isinstance(member, (classmethod, staticmethod)):
                yield from (
                    (f"{name}.{k}", t) for k, t in _hints(member.__func__).items()
                )
            elif inspect.isfunction(member):
                yield from ((f"{name}.{k}", t) for k, t in _hints(member).items())
    elif inspect.isfunction(obj):
        yield from _hints(obj).items()


def _samudra_types(annotation: object) -> Iterator[type]:
    """The classes defined in ``samudra`` that ``annotation`` mentions."""
    while isinstance(annotation, typing.TypeAliasType):  # type X = ...
        annotation = annotation.__value__
    # A callable's parameters are a list inside its args.
    args = annotation if isinstance(annotation, list) else typing.get_args(annotation)
    for arg in args:
        yield from _samudra_types(arg)
    origin = typing.get_origin(annotation)
    if origin is not None:
        yield from _samudra_types(origin)
    if inspect.isclass(annotation) and annotation.__module__.split(".")[0] == "samudra":
        yield annotation


_LOADER_PLUMBING = (
    "the loaders data configs build; the library wires them, and these "
    "methods should become private rather than their types public"
)

# Internal types that public signatures still mention, and why each isn't
# simply exported: AGENTS.md's "narrow the API before exporting a type".
# Fix one by narrowing the signature, then delete its entry here: the test
# fails while an entry no longer leaks, so this list only shrinks (#1173).
KNOWN_LEAKS = {
    "samudra.constants.DataLayout": "to be replaced by channel names or sam.Variables",
    "samudra.utils.train.CheckpointPaths": "Checkpoint should take a directory",
    "samudra.utils.wandb.WandBLogger": "WandBLogging should take a wandb run",
    "samudra.utils.data.CanonicalSource": "OceanData exposes its internals",
    "samudra.utils.data.DataBundle": "OceanData exposes its internals",
    "samudra.utils.data.SourceSplits": _LOADER_PLUMBING,
    "samudra.utils.data.SourceTree": _LOADER_PLUMBING,
    "samudra.data_backend.TrainingSourceBackend": _LOADER_PLUMBING,
    "samudra.datasets.BatchReadPlan": _LOADER_PLUMBING,
    "samudra.datasets.TrainBatchLoader": _LOADER_PLUMBING,
    "samudra.utils.samplers.BatchSchedule": _LOADER_PLUMBING,
    "samudra.utils.samplers.EquivalenceGroupBatchSampler": _LOADER_PLUMBING,
    "samudra.utils.samplers.DistributedEquivalenceGroupBatchSampler": _LOADER_PLUMBING,
    "samudra.post_train_eval.CheckpointSweep": "what an eval config's build runs",
    "samudra.utils.profiler.Profiler": "what a profiler config's build makes",
}


def test_public_signatures_mention_only_public_types():
    public = public_objects()
    leaks: dict[str, set[str]] = {}
    for path, obj in sorted(public.values(), key=lambda item: item[0]):
        for where, annotation in _surface(obj):
            for cls in _samudra_types(annotation):
                if id(cls) not in public:
                    name = f"{cls.__module__}.{cls.__qualname__}"
                    leaks.setdefault(name, set()).add(f"{path}: {where}")
    new = {name: uses for name, uses in leaks.items() if name not in KNOWN_LEAKS}
    assert not new, (
        "public signatures mention internal types; export each type, or "
        "narrow the signature so it needn't:\n"
        + "\n".join(
            f"  {name}, in {sorted(uses)}" for name, uses in sorted(new.items())
        )
    )
    fixed = sorted(set(KNOWN_LEAKS) - set(leaks))
    assert not fixed, f"no longer leaked; delete from KNOWN_LEAKS: {fixed}"
