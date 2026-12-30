#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Run a sequence of training runs on one Empire AI Beta node, in the
# project's container through pyxis, then summarize them. Copied from
# experiments/metrics-allreduce-acceptance/beta.sbatch; launch.sh submits it.
#
#   EXP_DIR=... EXP_COMMIT=... BASE_DIR=... BASE_COMMIT=... TAG=... \
#   PLAN="name:code:config:expect[:override...] ..." \
#   sbatch --account=... --gres=gpu:4 ... --export=ALL beta.sbatch
#
# EXP_DIR is a clean clone of this branch, which carries #1157's code; BASE_DIR
# a clean clone of #1157's merge-base. Each PLAN entry runs one training job on
# every GPU: `code` is `base` (`samudra.train` from BASE_DIR's src), `pr`
# (`samudra.train` from EXP_DIR's src), or `tagged` or `badval`
# (tagged_train.py, from EXP_DIR's src, with that ACCEPT_RUNNER),
# `config` a file in configs/, `expect` `ok` (must exit 0) or `fail` (must exit
# non-zero without hitting its timeout), and each further `:`-separated field
# a command-line override. Runs go one after another on the same node, so
# their timings compare without node-to-node variation. The job exits 0 only if
# every run met its expectation.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
set -euo pipefail
: "${EXP_DIR:?}" "${EXP_COMMIT:?}" "${BASE_DIR:?}" "${BASE_COMMIT:?}" "${TAG:?}" "${PLAN:?}"

test "$(git -C "$EXP_DIR" rev-parse HEAD)" = "$EXP_COMMIT"
test -z "$(git -C "$EXP_DIR" status --porcelain)"
test "$(git -C "$BASE_DIR" rev-parse HEAD)" = "$BASE_COMMIT"
test -z "$(git -C "$BASE_DIR" status --porcelain)"

IMAGE=${IMAGE:-ghcr.io/m2lines/ocean-emulator-physicsnemo:26.05-arm64-24092e36cd995d7323a0df9076276a8b3daabcfa}
SCR=/ddn/scratch/nyu/$USER
DATA_ROOT=$SCR/data/v2026-09/om4_onedeg_rust
RUNS=$SCR/runs
OUT=$SCR/agent-logs/accept-batch-$TAG-$SLURM_JOB_ID
mkdir -p "$OUT"

echo "Job $SLURM_JOB_ID on $(hostname), $(date -Is)"
echo "Image: $IMAGE"
echo "PR:    $EXP_DIR @ $EXP_COMMIT"
echo "Base:  $BASE_DIR @ $BASE_COMMIT"
echo "Plan:  $PLAN"
echo "Logs:  $OUT"
unset SLURM_TRES_PER_TASK
export NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 OMP_NUM_THREADS=8

srun --container-image="$IMAGE" \
  --container-mounts="$EXP_DIR:/opt/samudra-code:ro,$BASE_DIR:/opt/samudra-base:ro,$SCR:$SCR" \
  --container-workdir=/opt/samudra-code \
  env PLAN="$PLAN" OUT="$OUT" RUNS="$RUNS" DATA_ROOT="$DATA_ROOT" SCR="$SCR" \
  EXP_COMMIT="$EXP_COMMIT" BASE_COMMIT="$BASE_COMMIT" \
  bash -c '
    set -uo pipefail
    export PYTHONNOUSERSITE=1 HOME=$SCR WANDB_DIR=$SCR/wandb
    PY=/workspace/.venv/bin/python
    EXP=/opt/samudra-code/experiments/train-batch-protocol-acceptance
    GPUS=$(nvidia-smi -L | wc -l)
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sort | uniq -c
    manifest=$OUT/manifest.tsv
    printf "name\tcode\tconfig\texpect\trc\tstart\tend\n" > "$manifest"
    status=0
    for entry in $PLAN; do
      IFS=: read -r -a f <<< "$entry"
      name=${f[0]} code=${f[1]} config=${f[2]} expect=${f[3]}
      overrides=("${f[@]:4}")
      entry_point=(-m samudra.train)
      case $code in
        pr) src=/opt/samudra-code/src commit=$EXP_COMMIT ;;
        base) src=/opt/samudra-base/src commit=$BASE_COMMIT ;;
        tagged|badval) src=/opt/samudra-code/src commit=$EXP_COMMIT
          entry_point=($EXP/tagged_train.py) ;;
        *) echo "unknown code $code" >&2; exit 2 ;;
      esac
      export ACCEPT_RUNNER=$code
      limit=1200
      [[ $expect == fail ]] && limit=600
      export PYTHONPATH=$src:$EXP CODE_COMMIT=$commit
      $PY -c "import pathlib, samudra; p = pathlib.Path(samudra.__file__); assert p.is_relative_to(\"$src\"), p" || exit 2
      echo "START $name ($code, $config, expect $expect) $(date -Is)"
      start=$(date +%s.%N)
      timeout --kill-after=60 $limit $PY -m torch.distributed.run --standalone \
        --nproc_per_node=$GPUS "${entry_point[@]}" $EXP/configs/$config \
        --experiment.name=$name --experiment.data_root=$DATA_ROOT \
        --experiment.base_output_dir=$RUNS --backend=nccl "${overrides[@]}" \
        > "$OUT/$name.log" 2>&1
      rc=$?
      end=$(date +%s.%N)
      printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$name" "$code" "$config" "$expect" \
        "$rc" "$start" "$end" >> "$manifest"
      echo "END   $name rc=$rc after $(awk "BEGIN { print $end - $start }") s"
      if [[ $expect == ok && $rc -ne 0 ]] || [[ $expect == fail && ( $rc -eq 0 || $rc -ge 124 ) ]]; then
        echo "UNEXPECTED: $name rc=$rc, expected $expect; tail of its log:"
        tail -n 40 "$OUT/$name.log"
        status=1
      fi
    done
    PYTHONPATH=/opt/samudra-code/src $PY $EXP/summarize.py --manifest "$manifest" \
      --runs "$RUNS" --json "$OUT/summary.json" || status=1
    exit $status
  '
