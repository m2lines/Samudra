# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Console-script entry point: ``samudra COMMAND CONFIG [OVERRIDES...]``.

Installed as the ``samudra`` command (see ``[project.scripts]`` in
pyproject.toml), so a user who ``pip install samudra`` can run
``samudra train path/to/config.yaml`` without cloning the repo. Each
subcommand forwards to the same ``main`` the module entry points use
(``python -m samudra.train`` etc.), so behaviour is identical.
"""

import argparse
import sys

_COMMANDS = ("train", "train-obs", "eval", "metrics", "viz", "plugins")

_HELP = """\
samudra — train and evaluate emulators of ocean physics

Samudra is a PyTorch package for models that auto-regressively predict future
ocean states — temperature, salinity, horizontal currents, sea-surface height,
and surface heat flux — learned from the OM4 ocean model at 1°, 1/2°, and 1/4°
resolution. See https://arxiv.org/abs/2412.03795 for the method.

Usage:
  samudra <command> CONFIG [--KEY VALUE ...]

Commands:
  train   Train a model from a config (checkpointing, W&B logging, multi-GPU).
  train-obs Train an observation/model-data recipe in one process.
  eval    Roll a trained model out autoregressively and collect metrics.
  metrics Score saved predictions against observations without a GPU.
  viz     Render maps, time series, and PDFs from evaluation outputs.
  plugins List the registered types: Samudra's and installed packages'.

CONFIG is a path to a YAML file or the name of a bundled preset such as
`samudra_om4/train.yaml`. Any config key can be overridden inline (e.g.
`--epochs 100`); run `samudra <command> --help` for a command's full options.

Examples:
  samudra train samudra_om4/train.yaml --experiment.data_root ./data
  samudra eval  samudra_om4/eval.yaml  --ckpt_path ./checkpoint.pt

Docs: https://m2lines.github.io/Samudra/docs/
"""


def main() -> None:
    """Dispatch ``samudra <command> ...`` to the matching task entry point."""
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        sys.stdout.write(_HELP)
        raise SystemExit(0)
    if argv[0] not in _COMMANDS:
        sys.stderr.write(f"samudra: unknown command {argv[0]!r}\n\n{_HELP}")
        raise SystemExit(2)

    command, rest = argv[0], argv[1:]
    if command == "plugins":
        parser = argparse.ArgumentParser(
            prog="samudra plugins",
            description=(
                "List the registered types and where each came from, after "
                "loading installed packages' plugins and the modules named."
            ),
        )
        parser.add_argument(
            "modules", nargs="*", help="Plugin modules, or .py files, to load too"
        )
        sys.stdout.write(_plugins(parser.parse_args(rest).modules))
        return
    # The config loaders parse sys.argv directly, so strip the subcommand token
    # and leave them an argv of `CONFIG [OVERRIDES...]`.
    sys.argv = [f"samudra {command}", *rest]

    if command == "train":
        from samudra.train import main as train_main

        train_main()
    elif command == "train-obs":
        from samudra.observations.train import main as observation_train_main

        observation_train_main()
    elif command == "eval":
        from samudra.eval import main as eval_main

        eval_main()
    elif command == "metrics":
        from samudra.metrics.__main__ import main as metrics_main

        metrics_main()
    else:  # viz
        from samudra.viz.config import VizConfig
        from samudra.viz.config import main as viz_main

        viz_main(VizConfig.from_yaml_and_cli())


def _plugins(modules: list[str]) -> str:
    """The registered types and where each came from, after loading installed
    packages' plugins and the modules named on the command line.
    """
    import samudra.config  # noqa: F401 - registers the built-in types
    from samudra.registry import import_plugins, load_entry_points, registries

    load_entry_points()
    import_plugins(modules)
    lines = []
    for registry in registries():
        lines.append(f"{registry.category}:")
        for name in registry.names():
            lines.append(f"  {name:<20} {registry.source(name)}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
