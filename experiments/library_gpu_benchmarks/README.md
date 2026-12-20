# Library GPU benchmarks

This directory holds training throughput measurements, taken on one Empire AI Beta node
(4 × NVIDIA GB200), for the library refactor stack (#1094–#1106) and for `main`. It is
an experiment record and is not meant to be merged.

- `bench.py` times training through the trainer each codebase builds from a config. It
  runs 10 warm-up optimizer steps in an epoch of their own, then times 40 steps.
- `run_suite.sh` is the run matrix. `launch_beta.sh` submits a one-GPU preflight, then
  the suite.
- `train.yaml` and `train_rust.yaml` use Samudra 2 at 1° with `samudra_om4_v2`'s model,
  batch size 4 per GPU, 4 rollout steps and 2-in/2-out. Beta's copy of v2026-09 has no
  `hfds_anomalies`, so the forcing is `tau_hfds`. The model config keeps activation
  checkpointing on, as the preset does.
- `demos.py` holds the recurrent demos from `tests/test_extending_demos.py`. The
  conservative column runs at 1-in/1-out.
- `results/` holds one JSON line per run.

The runs used Slurm jobs 254309 (preflight), 254310 (suite) and 254313 (the column
rerun). They used the image `ghcr.io/m2lines/ocean-emulator-physicsnemo:26.05-arm64-24092e36`,
with the code checkout mounted over it.

| Commit | Code |
| --- | --- |
| `f8000e5de` | `main` |
| `08c336d31` | library stack + benchmark |
| `f7e3ef77e` | column rerun, same library code |
