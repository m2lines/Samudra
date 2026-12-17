#!/bin/bash
set -euo pipefail
SCR=/ddn/scratch/nyu/amerose; S=$SCR/data/v2026-09/om4_onedeg/OM4.zarr; V=$SCR/analysis/vol_onedeg.npz
export STEPS=12
/workspace/.venv/bin/python $SCR/analysis/conservation_step0.py budget $S $V /tmp/t_budget.json
/workspace/.venv/bin/python $SCR/analysis/conservation_step0.py maxprin $S $V /tmp/t_mp.json /tmp/t_flags.npz 3
/workspace/.venv/bin/python -c "import json; d=json.load(open('/tmp/t_budget.json')); print({w: d['heat'][w]['r[mid]']['c_per_year'] for w in d['heat']}, d['volume_m3'])"
