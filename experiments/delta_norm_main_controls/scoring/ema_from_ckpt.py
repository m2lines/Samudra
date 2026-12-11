# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Write an inference checkpoint whose `model` weights are the EMA weights of a training checkpoint.

Training checkpoints (ckpt_N.pt) hold raw weights in `model` and the EMA copy in
`ema.ema_params`, keyed by the parameter name with dots removed. ema_ckpt.pt, which
eval normally reads, holds the EMA weights in `model`. This makes ckpt_N.pt match it.
Buffers (BatchNorm running stats) are not tracked by EMA and are kept as saved.

    python ema_from_ckpt.py SRC.pt DST.pt [--check REF_EMA.pt]
"""

import argparse
import os

import torch

p = argparse.ArgumentParser()
p.add_argument("src")
p.add_argument("dst")
p.add_argument("--check", help="ema_ckpt.pt that the converted file must equal exactly")
a = p.parse_args()
assert not os.path.exists(a.dst), f"refusing to overwrite {a.dst}"

ck = torch.load(a.src, map_location="cpu", weights_only=False)
ema = ck["ema"]["ema_params"]
model = ck["model"]
used = set()
for k in model:
    name = k.removeprefix("module.").replace(".", "")
    if name in ema:
        model[k] = ema[name].to(model[k].dtype)
        used.add(name)
assert used == set(ema), f"unmatched EMA params: {sorted(set(ema) - used)[:5]}"
ck["ema"] = {k: v for k, v in ck["ema"].items() if k != "ema_params"}
ck.pop("optimizer", None)
print(
    f"{a.src}: epoch {ck['epoch']}, replaced {len(used)} of {len(model)} tensors with EMA"
)

if a.check:
    ref = torch.load(a.check, map_location="cpu", weights_only=False)
    assert ref["epoch"] == ck["epoch"], (ref["epoch"], ck["epoch"])
    assert ref["model"].keys() == model.keys()
    bad = [k for k in model if not torch.equal(model[k], ref["model"][k])]
    assert not bad, f"{len(bad)} tensors differ from {a.check}, e.g. {bad[:3]}"
    print(f"matches {a.check} exactly")

tmp = a.dst + ".tmp"
torch.save(ck, tmp)
os.replace(tmp, a.dst)
