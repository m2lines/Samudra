# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Sourced by the launchers (launch.sh, launch_scratch.sh, launch_q2.sh,
# smoke.sh): an arm's command-line arguments to `samudra train`, relative to the
# repository root (the job's working directory), and the job submission they
# share. An arm is its model file, configs/models/ARM.yaml, plus the objective
# that arms whose latent carries across the rollout train with. Needs CODE_DIR,
# and CODE_COMMIT and LOGS to submit.

EXP=experiments/lstm-vs-samudra2

model_file() {  # model_file ARM [SCRIPT]: Q2 and Q2b both name an arm markov
  if [[ $1 == markov && ${2:-} == samudra_latent.py ]]; then echo rolled_markov; else echo "$1"; fi
}

arm_args() {  # arm_args ARM [SCRIPT]
  local arm
  arm=$(model_file "$1" "${2:-}")
  test -e "$CODE_DIR/$EXP/configs/models/$arm.yaml" || { echo "unknown arm $arm" >&2; return 2; }
  local args="--model=@$EXP/configs/models/$arm.yaml"
  case $arm in
    latent | markov | rolled | rolled_markov) args="$args --objective=@$EXP/configs/objectives/checkpointed.yaml" ;;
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

submit_train() {  # submit_train NAME ARGS [SBATCH_OPTIONS...]: a training job, on a whole node
  local name=$1 args=$2
  shift 2
  CODE_DIR="$CODE_DIR" CODE_COMMIT="$CODE_COMMIT" SCRIPT=train ARGS="$args" \
    sbatch --parsable --account=ny_lz1955_multiscale --partition=beta --qos=standard \
    --gres=gpu:4 --time=1-00:00:00 --job-name="$name" --output="$LOGS/%x-%j.out" \
    --export=ALL \
    "$@" "$CODE_DIR/$EXP/beta.sbatch"
}
