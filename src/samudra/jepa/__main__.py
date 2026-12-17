# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""``python -m samudra.jepa <prepare|train|evaluate> CONFIG [--KEY VALUE ...]``.

* prepare  CONFIG = a train config; builds ``data.cache_dir`` from ``data.data_location``.
* train    CONFIG = a train config (e.g. ``pure_jepa_om4/pj8l.yaml``); torchrun for multi-GPU.
* evaluate CONFIG = an eval config (e.g. ``pure_jepa_om4/scorecard.yaml``).
"""

import sys

from samudra.utils.logging import handle_logging

_COMMANDS = ("prepare", "train", "evaluate")
_USAGE = "usage: samudra jepa <prepare|train|evaluate> CONFIG [--KEY VALUE ...]\n"


def main() -> None:
    """Dispatch ``samudra jepa <command> CONFIG ...`` to the matching task."""
    argv = sys.argv[1:]
    if argv and argv[0] in ("-h", "--help"):
        sys.stdout.write(_USAGE)
        raise SystemExit(0)
    if not argv or argv[0] not in _COMMANDS:
        sys.stderr.write(_USAGE)
        raise SystemExit(2)
    command, rest = argv[0], argv[1:]
    # The config loaders parse sys.argv directly, so strip the subcommand token.
    sys.argv = [f"samudra jepa {command}", *rest]
    if command == "evaluate":
        from samudra.jepa.config import PureJEPAEvalConfig
        from samudra.jepa.evaluate import evaluate

        eval_cfg = PureJEPAEvalConfig.from_yaml_and_cli()
        eval_cfg.output.parent.mkdir(parents=True, exist_ok=True)
        handle_logging(False, eval_cfg.output.parent)
        evaluate(eval_cfg)
        return

    from samudra.jepa.config import PureJEPATrainConfig

    cfg = PureJEPATrainConfig.from_yaml_and_cli()
    if command == "prepare":
        from samudra.jepa.data import prepare_cache

        cfg.data.cache_dir.mkdir(parents=True, exist_ok=True)
        handle_logging(False, cfg.data.cache_dir)
        prepare_cache(cfg.data)
    else:
        from samudra.jepa.train import train

        cfg.run_dir.mkdir(parents=True, exist_ok=True)
        handle_logging(False, cfg.run_dir)
        train(cfg)


if __name__ == "__main__":
    main()
