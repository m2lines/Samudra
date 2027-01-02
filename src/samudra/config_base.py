# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import importlib.resources
import logging
import os
import sys
import textwrap
import typing
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    CliSettingsSource,
    CliSuppress,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

logger = logging.getLogger(__name__)


def register_include_constructor():
    """Set up yaml.safe_load to include other yaml files via !include."""

    def include_constructor(loader: yaml.Loader, node: yaml.Node) -> Any:
        if hasattr(loader.stream, "name"):
            name = loader.stream.name  # type: ignore
        else:
            raise ValueError(
                "To support includes, you must load a file object, not a string"
            )
        filename = os.path.normpath(os.path.join(os.path.dirname(name), node.value))
        if not os.path.exists(filename):
            # Like the config argument: a bundled preset by name, so a config
            # outside the package can include one (`!include data/om4.yaml`).
            bundled = importlib.resources.files("samudra") / "configs" / node.value
            if not bundled.is_file():
                raise FileNotFoundError(
                    f"{name} includes {node.value}, which is neither at "
                    f"{filename} nor a bundled preset"
                )
            filename = str(bundled)
            logger.info(f"{name} includes the bundled preset {filename}")
        with open(filename) as f:
            return yaml.safe_load(f)

    # This is arguably unsafe, but we don't parse untrusted YAML
    yaml.loader.SafeLoader.add_constructor("!include", include_constructor)


register_include_constructor()


def resolve_config_path(config: str) -> Path:
    """Resolve a config argument to a file on disk.

    A real filesystem path wins, so a checkout behaves exactly as before. If it
    doesn't exist, fall back to a preset bundled in the installed package (e.g.
    ``samudra_om4/train.yaml``), so ``samudra train samudra_om4/train.yaml``
    works with no checkout. The bundled configs install as real co-located
    files, so their relative ``!include``s resolve unchanged.
    """
    path = Path(config).expanduser()
    if not path.exists():
        bundled = importlib.resources.files("samudra") / "configs" / config
        if bundled.is_file():
            path = Path(str(bundled))
    return path.resolve()


class BaseConfig(BaseModel):
    """
    Base class for all configs.
    """

    model_config = ConfigDict(extra="forbid")


class TopLevelConfig(BaseSettings):
    """
    Base class for top-level configs (ie tasks like train or eval).
    """

    model_config = SettingsConfigDict(nested_model_default_partial_update=True)

    # Plugins load before the command line is parsed, so from_yaml_and_cli
    # reads --plugins itself; CliSuppress keeps them out of the parser.
    plugins: CliSuppress[list[str]] = Field(
        default=[],
        description=(
            "Modules to import before the rest of the config is validated, so the "
            "types they register (``samudra.register_model`` and the like) can be "
            "used. An entry ending in ``.py`` is a file, relative to the config "
            "that lists it. Installed packages can provide types through the "
            "``samudra.plugins`` entry-point group instead."
        ),
    )
    plugin_sources: CliSuppress[dict[str, str]] = Field(
        default={},
        description=(
            "Written when a run saves its config: the package and version each "
            "plugin type it uses came from, by ``category/type``. Not read."
        ),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # We don't need env/dotenv/secrets, yaml & CLI are injected in from_yaml_and_cli
        return (init_settings,)

    @classmethod
    def from_yaml(cls, config_path: Path | str) -> Self:
        """Load and validate a YAML config without CLI overrides.

        It first loads the plugins installed packages provide and those the
        config lists under ``plugins:``, so their types validate.
        """
        values = cls._load_yaml(config_path)
        cls._load_plugins(values)
        return cls(**values)

    @classmethod
    def _load_plugins(cls, values: dict[str, Any]) -> None:
        from samudra.registry import import_plugins, load_entry_points

        load_entry_points()
        import_plugins(values.get("plugins", []))

    @classmethod
    def _load_yaml(cls, config_path: Path | str) -> dict[str, Any]:
        resolved_path = resolve_config_path(str(config_path))
        if not resolved_path.exists():
            raise FileNotFoundError(
                f"Config file `{config_path}` (full path: {resolved_path}) not found"
            )
        values = YamlConfigSettingsSource(cls, yaml_file=resolved_path)()
        if isinstance(values.get("plugins"), list):
            # Saved with the run, so a file plugin needs a path that works
            # from anywhere.
            values["plugins"] = _plugin_paths(values["plugins"], resolved_path.parent)
        return values

    @classmethod
    def from_yaml_and_cli(
        cls,
        args_to_parse: list[str] | None = None,
    ) -> Self:
        """Load config from YAML & CLI with validation."""
        parser = argparse.ArgumentParser(
            description=cls.__doc__,
            epilog=textwrap.dedent(
                """
                CONFIG may be a path to a YAML file or, when samudra is installed,
                the name of a bundled preset such as `samudra_om4/train.yaml`.
                YAML files can include other YAML files using the !include tag,
                as in `data: !include ../data/om4.yaml` (resolved relative to the
                including file). You can also replace any JSON argument listed above
                with a YAML file by specifying it with an @ symbol,
                eg `--some_param=@../data/om4.yaml`. An object given on the
                command line merges into the config's; if it names another
                `type`, as `--model=@arm.yaml` might, the config's fields that
                type doesn't declare are dropped first. `--plugins` adds plugins
                to the config's: module names or `.py` files, repeated or
                comma-separated, as in `--plugins=lstm.py`.
                """
            ),
        )
        parser.add_argument(
            "config",
            type=str,
            help="Path to a config YAML file, or a bundled preset name",
        )

        # Plugins register types, and the parser offers each type's fields as
        # options, so plugins load before the parser is built.
        argv = sys.argv[1:] if args_to_parse is None else args_to_parse
        if any(arg.partition("=")[0] == "--plugin_sources" for arg in argv):
            raise ValueError(
                "--plugin_sources can't be set on the command line: a run writes it."
            )
        cli_plugins, argv = _plugins_argument(argv)
        config_path = _config_argument(argv)

        def with_cli_plugins(values: dict[str, Any]) -> dict[str, Any]:
            plugins = list(values.get("plugins", []))
            plugins += [p for p in cli_plugins if p not in plugins]
            return values | {"plugins": plugins} if plugins else values

        # Installed plugins load even without a config, so --help lists their
        # fields; a config's own plugins load with it.
        cls._load_plugins(
            with_cli_plugins(
                cls._load_yaml(config_path) if config_path is not None else {}
            )
        )

        cli_source = IncludeYamlCliSettingsSource(
            cls, root_parser=parser, cli_parse_args=argv
        )

        # We do this after creating CliSettingsSource (which populates the parser)
        # so the help is complete on error.
        args = parser.parse_args(argv)

        from samudra.registry import without_retyped

        # An object the command line gives another type keeps only the YAML's
        # fields that type declares (`--model=@arm.yaml` of another type).
        values = with_cli_plugins(cls._load_yaml(args.config))
        return cls(
            _cli_settings_source=cli_source,
            **without_retyped(cls, values, cli_source()),
        )

    def save_yaml(self, save_path: Path) -> None:
        """Save config to YAML file."""
        from samudra.registry import plugin_sources

        values = self.model_dump(mode="json")
        values["plugin_sources"] = plugin_sources(self)
        with open(save_path, "w") as f:
            yaml.safe_dump(values, f)


def config_classes(*roots: type[BaseModel]) -> list[type[BaseModel]]:
    """Every config class reachable from ``roots`` through field types, each
    after the configs its fields hold, so a rebuild in this order sees its
    inner configs rebuilt first.
    """
    order: list[type[BaseModel]] = []
    seen: set[type[BaseModel]] = set()

    def visit(cls: type[BaseModel]) -> None:
        if cls in seen:
            return
        seen.add(cls)
        for field in cls.model_fields.values():
            for inner in configs_in_annotation(field.annotation):
                visit(inner)
        order.append(cls)

    for root in roots:
        visit(root)
    return order


def configs_in_annotation(annotation: Any) -> Iterator[type[BaseModel]]:
    """The config classes a type annotation names, through unions, Annotated,
    and containers such as ``list[...]``, but not inside their fields.
    """
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
        return
    for arg in typing.get_args(annotation):
        yield from configs_in_annotation(arg)


def configs_in(value: Any) -> Iterator[BaseModel]:
    """Every config inside a config instance, itself included, at any depth."""
    if isinstance(value, BaseModel):
        yield value
        for name in type(value).model_fields:
            yield from configs_in(getattr(value, name))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from configs_in(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from configs_in(item)


def _plugin_paths(plugins: list[Any], directory: Path) -> list[Any]:
    """``plugins`` with each ``.py`` file made absolute from ``directory``."""
    return [
        str((directory / p).resolve())
        if isinstance(p, str) and p.endswith(".py")
        else p
        for p in plugins
    ]


def _plugins_argument(args: list[str]) -> tuple[list[str], list[str]]:
    """The plugins ``--plugins`` names among command-line arguments, files
    made absolute from the working directory, and the other arguments.
    """
    plugins: list[str] = []
    rest: list[str] = []
    tokens = iter(args)
    for token in tokens:
        if token == "--":
            rest += [token, *tokens]
            break
        name, equals, value = token.partition("=")
        if name != "--plugins":
            rest.append(token)
            continue
        if not equals:
            value = next(tokens, "")
        if not value:
            raise ValueError("--plugins needs a module name or a .py file")
        plugins += [p for p in value.split(",") if p]
    return _plugin_paths(plugins, Path.cwd()), rest


def _config_argument(args: list[str]) -> str | None:
    """The config path among command-line arguments: the first that is
    neither an option nor an option's value. Every option but help takes a
    value, as ``--key value`` or ``--key=value``; after ``--``, every
    argument is positional.
    """
    tokens = iter(args)
    for token in tokens:
        if token == "--":
            return next(tokens, None)
        if token in ("-h", "--help"):
            continue
        if token.startswith("-"):
            if "=" not in token:
                next(tokens, None)
            continue
        return token
    return None


class IncludeYamlCliSettingsSource(CliSettingsSource):
    """CliSettingsSource which permits @filename.yaml for JSON arguments."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def decode_complex_value(
        self, field_name: str, field: FieldInfo, value: Any
    ) -> Any:
        if isinstance(value, str) and value.startswith("@"):
            # Resolve like the positional config: a real path wins, otherwise
            # fall back to a bundled preset (so `--data @data/om4_demo.yaml`
            # works without a checkout).
            with open(resolve_config_path(value[1:])) as f:
                return yaml.safe_load(f)
        try:
            return super().decode_complex_value(field_name, field, value)
        except ValueError:
            if isinstance(value, str) and value.isidentifier():
                # A name alone, as a registered type's shorthand (``--objective
                # rollout``): validation accepts it or says what it expected.
                # pydantic-settings allows this for a field with several types,
                # but not for one with a single registered type.
                return value
            raise
