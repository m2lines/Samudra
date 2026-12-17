#!/bin/bash
# Step 0 of the heat-conservation direction (analysis/conservation_step0.py): a 12-step test of both checks,
# then the full budget decomposition (0a) and the averaging-rule check (0b), each after the test passes.
set -euo pipefail
export PATH=/cm/local/apps/slurm/current/bin:$PATH
SCR=/ddn/scratch/nyu/amerose
S=$SCR/data/v2026-09/om4_onedeg/OM4.zarr; V=$SCR/analysis/vol_onedeg.npz; O=$SCR/compression_baselines
COMMON="--account=ny_lz1955_multiscale --partition=beta_test --qos=test --time=01:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=200G --output=$SCR/agent-logs/%x-%j.out"
cd $SCR/agent-logs
T=$(sbatch --parsable $COMMON --job-name=cons0-test --export=ALL,MODE=bash,CODE_DIR=$SCR/code/samudra-9ae2a193e,SCRIPT=$SCR/analysis/cons0_test.sh beta_job.sbatch)
A=$(sbatch --parsable $COMMON --dependency=afterok:$T --job-name=cons0-budget --export=ALL,MODE=script,CODE_DIR=$SCR/code/samudra-9ae2a193e,SCRIPT=$SCR/analysis/conservation_step0.py,ARGS="budget $S $V $O/cons0_budget.json" beta_job.sbatch)
B=$(sbatch --parsable $COMMON --dependency=afterok:$T --job-name=cons0-maxprin --export=ALL,MODE=script,CODE_DIR=$SCR/code/samudra-9ae2a193e,SCRIPT=$SCR/analysis/conservation_step0.py,ARGS="maxprin $S $V $O/cons0_maxprin.json $O/cons0_flags.npz 13" beta_job.sbatch)
echo "test $T budget $A maxprin $B"
