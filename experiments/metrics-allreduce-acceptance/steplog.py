# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""A callback that writes every training batch's logs to a JSON-lines file.

Registered as ``accept_step_log``. It uses only the callback API that both the
merge-base of #1151 and #1151 itself have, so every arm of the acceptance test,
baseline included, logs the same way and pays the same cost. Rank 0 writes
``<output_dir>/steplog.jsonl``: one ``{"kind": "batch", ...}`` line per batch,
with the batch's scalar logs (``train/batch/<name>``) and the wall-clock time
since the previous batch ended, and one ``{"kind": "epoch", ...}`` line per
epoch, with the epoch's scalar logs and the seconds from its last batch to the
end of the epoch (validation, mostly).
"""

import json
import math
import time
from pathlib import Path
from typing import IO, Any

import torch

import samudra as sam
from samudra.callbacks import BatchEnd, Callback, EpochEnd
from samudra.utils.distributed import is_main_process


def _scalar(value: Any) -> float | None:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _scalars(logs: dict[str, Any], max_depth: int) -> dict[str, float | str]:
    """The logs' numeric values, keeping keys with at most ``max_depth`` slashes
    (which drops the per-channel, per-depth and per-variable breakdowns).
    """
    out: dict[str, float | str] = {}
    for key, value in logs.items():
        if key.count("/") > max_depth:
            continue
        if (number := _scalar(value)) is not None:
            out[key] = number if math.isfinite(number) else repr(number)
    return out


class StepLog(Callback):
    def __init__(self, path: Path) -> None:
        self.path = path
        self._file: IO[str] | None = None
        self._last: float | None = None
        self._batches = 0

    def _write(self, record: dict[str, Any]) -> None:
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("a")
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()

    def on_epoch_start(self, trainer: Any, epoch: int) -> None:
        self._last = None

    def on_batch_end(self, trainer: Any, end: BatchEnd) -> None:
        if not is_main_process():
            return
        now = time.perf_counter()
        record: dict[str, Any] = {
            "kind": "batch",
            "index": self._batches,
            "wall": time.time(),
            "since_last": None if self._last is None else now - self._last,
            **_scalars(end.logs, max_depth=2),
        }
        self._last = now
        self._batches += 1
        self._write(record)

    def on_epoch_end(self, trainer: Any, end: EpochEnd) -> None:
        if not is_main_process():
            return
        tail = None if self._last is None else time.perf_counter() - self._last
        self._write(
            {
                "kind": "epoch",
                "epoch": end.epoch,
                "wall": time.time(),
                "after_last_batch": tail,
                **_scalars(end.logs, max_depth=2),
            }
        )

    def on_fit_end(self, trainer: Any) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


@sam.register_callback("accept_step_log")
class StepLogConfig(sam.config.CallbackConfig):
    """Write each batch's and epoch's scalar logs to ``steplog.jsonl``."""

    def build(self, data: Any, output_dir: Path) -> Callback:
        return StepLog(Path(output_dir) / "steplog.jsonl")
