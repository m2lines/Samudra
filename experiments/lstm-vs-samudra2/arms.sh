# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Sourced by the launchers: an arm's command-line arguments to `samudra train`,
# relative to the repository root (the job's working directory). An arm is its
# model file, configs/models/ARM.yaml, plus the objective that arms whose
# latent carries across the rollout train with.

EXP=experiments/lstm-vs-samudra2

arm_args() {  # arm_args ARM
  local arm=$1
  test -e "$CODE_DIR/$EXP/configs/models/$arm.yaml" || { echo "unknown arm $arm" >&2; return 2; }
  local args="--model=@$EXP/configs/models/$arm.yaml"
  case $arm in
    latent | markov | rolled) args="$args --objective=@$EXP/configs/objectives/checkpointed.yaml" ;;
    anchored) args="$args --objective=@$EXP/configs/objectives/anchored.yaml" ;;
  esac
  echo "$args"
}

warm_start_args() {  # warm_start_args ARM CHECKPOINT
  # The control fine-tunes the stock way, which loads the checkpoint strictly
  # and isn't supported with preemptible. Every other arm's model takes the
  # weights itself (model.init_from), so a memory arm can start from the
  # control's, and the run stays preemptible.
  if [[ $1 == control ]]; then
    echo "--finetune=true --resume_ckpt_path=$2 --preemptible=false"
  else
    echo "--model.init_from=$2"
  fi
}
