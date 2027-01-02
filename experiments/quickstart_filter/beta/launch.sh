#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# On Beta, from a clean clone at the commit to run:
#   bash experiments/quickstart_filter/beta/launch.sh preflight
#   bash experiments/quickstart_filter/beta/launch.sh train EPOCHS
set -euo pipefail
CODE_DIR=$(git rev-parse --show-toplevel)
CODE_COMMIT=$(git -C "$CODE_DIR" rev-parse HEAD)
SHORT=${CODE_COMMIT:0:9}
SCR=/ddn/scratch/nyu/$USER
OUT=$SCR/runs/quickstart-filter
EXP=/opt/samudra-code/experiments/quickstart_filter
TRAIN="-m samudra.train $EXP/train.yaml --experiment.base_output_dir=$OUT"
TINY="--plugins=$EXP/tiny_conv.py --model.type=tiny_conv"
ACCOUNT=(--parsable --account=ny_lz1955_multiscale --partition=beta)
export CODE_DIR CODE_COMMIT
case ${1:?preflight or train} in
  preflight)
    # Both models for 4 batches on one GPU each, then score each on 2 validation starts.
    export LOGDIR=$OUT/logs/preflight-$SHORT
    sbatch "${ACCOUNT[@]}" --partition=beta_test --qos=test --gres=gpu:2 --time=01:00:00 \
      --job-name=qsf-preflight --output="$OUT/logs/%x-%j.out" "$CODE_DIR/experiments/quickstart_filter/beta/job.sbatch" \
      "pf-s2|$TRAIN --debug=true --epochs=1 --experiment.name=pf-s2-$SHORT" \
      "pf-tiny|$TRAIN $TINY --debug=true --epochs=1 --experiment.name=pf-tiny-$SHORT"
    ;;
  train)
    epochs=${2:?epochs}
    export LOGDIR=$OUT/logs/train-$SHORT
    sbatch "${ACCOUNT[@]}" --qos=standard --gres=gpu:4 --time=48:00:00 \
      --job-name=qsf-train --output="$OUT/logs/%x-%j.out" "$CODE_DIR/experiments/quickstart_filter/beta/job.sbatch" \
      "s2-seed1|$TRAIN --epochs=$epochs --experiment.rand_seed=1 --experiment.name=s2-seed1-$SHORT" \
      "s2-seed2|$TRAIN --epochs=$epochs --experiment.rand_seed=2 --experiment.name=s2-seed2-$SHORT" \
      "tiny-seed1|$TRAIN $TINY --epochs=$epochs --experiment.rand_seed=1 --experiment.name=tiny-seed1-$SHORT" \
      "tiny-seed2|$TRAIN $TINY --epochs=$epochs --experiment.rand_seed=2 --experiment.name=tiny-seed2-$SHORT"
    ;;
  *) echo "unknown: $1" >&2; exit 2 ;;
esac
