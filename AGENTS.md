<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Samudra

Samudra is an ocean physics emulator: it uses neural networks to emulate physical ocean simulations, primarily the OM4
ocean simulation (soon LLC4320, and eventually both simulations and Earth observations of the ocean). The emulator
predicts future ocean states autoregressively, one 5-day step at a time. Samudra is intended to compose well with
other Earth system emulators, like Ai2's ACE atmospheric emulator. That coupled system is SamudrACE. One ambition of
the project is to produce a full climate emulation system by coupling multiple emulators.

The project is also a framework layer for developing ocean physics emulators across a variety of tasks and
approaches. Unfamiliar terms are defined in the [glossary](#glossary).

The repository holds four projects with **separate environments**:

| Path | What | Environment |
| --- | --- | --- |
| `/` (`src/samudra`) | The emulator: models, training, evaluation, metrics | `uv` (root `pyproject.toml`) |
| `data/` | `ocean_preprocessing`, which builds training datasets and observation products. Read `data/AGENTS.md` before working there. | mamba (`data/mamba_env.yaml`) |
| `rust/loader/` | Rust data loader extension | `uv sync --project rust/loader` plus the Rust toolchain; see `docs/rust-data-loader.md` |
| `verification/` | `samudra_verification`: property campaigns, mutation analysis, and triage, shared by `samudra` and `data/` | A uv workspace member, installed by root `uv sync --dev`; `data/` installs it with `pip install -e ./verification` |

Root `pytest`, mypy, and `uv sync` do not cover `data/` or `rust/loader/`. Root `pytest` doesn't collect `verification/tests` either; the property step in CI runs them.

## Rules

**Ask first**

* Before training or evaluating a model, or implementing a significant feature, please provide a sketch of what you plan to do. Ask before launching SkyPilot or Slurm jobs, or changing significant parts of the codebase.
* Never delete or overwrite existing data in the public OSN bucket without asking. Writing new objects is fine when the
  developer asks for it.
* Reuse only an existing, human-authenticated SSH connection to a configured host. For example, run
  `ssh -o ControlMaster=no -o ProxyCommand=false beta` to use `beta`'s configured `ControlPath`. The failing proxy
  prevents a new connection if the control socket is missing or stale, including if it disappears after a socket check.
  If reuse fails, ask the user to restore the connection. Only humans may authenticate to remote servers.

**Repository hygiene**

* Don't commit large files (data, checkpoints, rendered figures) to git. They bloat every clone forever. Put heavy
  artifacts on OSN or a bucket. Log only lightweight figures to Weights & Biases, which charges for storage.
* Use `experiment/<name>` branches for experiment and results PRs (see [Experiments](#experimental-work-and-results-prs)).

**Code design**

* Prefer correctness over politeness.
  * Fail loudly. Don't swallow errors or add silent fallbacks. Fail fast instead of accommodating invalid or ambiguous input states.
  * Avoid hacks. Don't accommodate a bad design by adding cruft; refactor first in a separate change, then make the nice
  change.
* Prefer functional composition over global state. We are moving toward components that are built and wired together
  explicitly from config, and away from global objects with long lifetimes. Concretely:
  * Don't add new multitons. Pass state (e.g. normalization statistics) explicitly. The one remaining multiton,
    `WandBLogger`, is legacy.
  * Don't add new aggregators. Whole-rollout metrics belong in `samudra.metrics`.
* Keep the core train and eval loops performant. Profile (memray, py-spy, scalene) before and after changes there.
* Import from `samudra`, never from the legacy `ocean_emulators` package (context: we renamed this project).
* Don't assume a rectilinear grid. OM4's native grid is tripolar and LLC4320's is lat-lon-cap, so 2-D `lat`/`lon` must
  be carried with the data, not rebuilt by broadcasting 1-D axes. Branch on `is_rectilinear(grid_type)`
  (`src/samudra/constants.py`), not on the grid's name.
* Write Zarr **v2**. Every project pins `zarr<3` (zarr-python 3 reads ~1.4x slower in the loader benchmarks), except
  `data/ocean_preprocessing/virtualize_om4.py`, which has its own environment for VirtualiZarr.

**Writing** (docs, docstrings, PRs, reports)

* Introduce anything before you refer to it. Readers are users or future maintainers, and either may be new to the
  project.
* PR descriptions: a few-sentence summary, then the bulk inside `<details>` with a `<summary>`. Say in the summary
  which agent or model you are.

## Extending Samudra

`samudra` is a library that other projects build on (an LLC4320 emulator, observation training, experiments).
Change it the way a user would extend it: through its *extension points*, the parts it already has for each kind of
change. This is the open–closed principle: Samudra is open for extension and closed for modification. The design
behind its extension points, and why each is shaped as it is, is in `docs/design/extending-samudra.md`.

### What is public, and how stable it is

* **Public:** the names `import samudra as sam` exports (`sam.__all__`: `sam.Emulator`, `sam.Trainer`,
  `sam.ModelBatch`, `sam.TrainBatchOutput`, the `sam.register_*` decorators, …), and the names in the `__all__` of
  each submodule it exports (`sam.callbacks`, `sam.objective`, `sam.losses`, `sam.models`, `sam.targets`, `sam.data`,
  `sam.config`, `sam.registry`). A module's `__all__` is its contract: a name it merely imports isn't public. Each
  public name's docstring states its contract.

Every public name has one of three promises:

| Tier | Which names | Promise |
| --- | --- | --- |
| Stable | the network signature; `Emulator.start`, `predict`, `step` and `forecast`; `RolloutState` and `RolloutStep`; `StepContext`; the objective protocol and `Rollout`; `Curriculum`; `Trainer.fit` with its callbacks | From the 0.6 release on, changes only compatibly: new optional arguments and fields, never removed, renamed or reordered ones. |
| Provisional | every other public name, until a release declares it stable | May change, but never silently (see below). |
| Experimental | a public name whose docstring says so, such as `ctx.grid` | May change in any release; still announced. |

* **Internal:** everything else, notably `samudra.utils.*`, `samudra.models.modules.*` and `samudra.aggregator.*`.
  Code outside `src/samudra` (tests excepted) imports only public names. When it needs an internal one, that is a
  request to make it public: open an issue saying what for, rather than importing it.

Three rules keep the tiers honest:

* **A public signature mentions only public types.** If a public function takes, returns or requires a type (an
  argument, a base class a `register_*` decorator asks for, a field a protocol reads), that type is public too.
  Otherwise users can't call, implement or annotate the public API without an internal import. A test checks this.
* **Narrow the API before exporting a type.** When a public signature would leak an internal type, first ask whether
  it could take something smaller and already public (a directory instead of a paths object, channel names or
  `sam.Variables` instead of a layout, a plain `wandb` run instead of a logger singleton). Use PyTorch's own API
  where it does the job (`torch.autocast`, `torch.distributed`) rather than publishing wrappers around it.
* **Never change a public name silently.** A PR that changes a public name in any tier, or makes a name public, says
  so in its summary, in a line that begins `Public API:` with what changed and how to migrate. Release notes collect
  those lines, so a project that pins a version or a nightly knows what to check when it upgrades.

#### Changing a stable contract

A stable contract changes only when no extension point can serve a need, and a new extension point can't either.
Stability is what lets other projects build on Samudra, so the bar is high, but it is not a wall:

1. Show the need in an issue: the feature, the extension points you tried, and why each fails.
2. Propose the smallest change that serves the whole category of need, compatible if it can be (a new optional
   argument, a new extension point), with how users migrate if it can't.
3. Ask a reviewer with fresh context to argue for an alternative that leaves the contract alone.
4. Get the human's approval before implementing it.
5. Record the change and its reason in `docs/design/extending-samudra.md`. A breaking change waits for the next
   minor release, and its PR's `Public API:` line says what breaks and how to migrate.

### Where a change goes

| To change | Extend | Start from |
| --- | --- | --- |
| The network | a `torch.nn.Module` with the network signature, registered with `sam.register_model` | `docs/models/emulator.md` |
| What one model call computes: noise, a sampling loop, recurrent memory | the network, or an `Emulator` subclass that overrides `predict` or `start` | `docs/models/emulator.md` |
| What the network's output means, and what the loss compares (states or increments) | a target (`sam.register_target`) | `samudra.targets` |
| How a prediction is scored | a loss, `(prediction, label, ctx) -> per-channel losses` (`sam.register_loss`) | `samudra.losses` |
| The training loop: multi-step losses, scheduled sampling, ensembles, write-back to a replay | an objective (`sam.register_objective`), copied from the recipe | `docs/concepts/rollout-recipe.md` |
| Work around training: validation, checkpoints, logging, EMA snapshots | a callback (`sam.register_callback`) | `samudra.callbacks` |
| Where batches come from, and what they hold | a data source (`sam.register_data_source`), with its own batch type if a `ModelBatch` can't hold it | `docs/config.md` |
| How parameters update | an optimizer or schedule (`sam.register_optimizer`, `sam.register_schedule`) | `docs/config.md` |
| A grid's topology at the network's edges | a `Padding` (`sam.register_padding`) | `docs/models/modules.md` |
| What every step of a batch shares: the grid, masks, variables | the step context | `samudra.utils.ctx` |
| Choosing any of these from YAML | its registry; a plugin registers its own | `docs/config.md` |

### Find the extension point before changing a contract

A feature that changes a public contract to serve one experiment is usually in the wrong place. Before adding a
parameter or a field to one:

* Ask which *category* of change the feature belongs to, not which experiment wants it, and extend the part the table
  above gives for that category.
* Reuse the conventions PyTorch already has. A stochastic network draws from torch's random state, as dropout does,
  and the library seeds its own rollouts (`seeded_rng`).
* Watch for the signs of a feature in the wrong place: an optional parameter threaded through several layers; a field
  on a shared type that only one model reads; library code that branches on the kind of model; a component reshaping
  or repeating tensors whose batch it doesn't own.
* If no extension point fits, say so, and follow the steps under "Changing a stable contract" above.

A worked example: ensembles (#1169). The first version added a member count and a random generator to
`Emulator.start`, and member bookkeeping to the rollout state, `step` and `loss_coordinates`. The version that merged
changes no `Emulator` signature. The objective repeats the batch (`batch.repeat_interleave(M)`) and folds the members
for its loss, the network draws noise from torch's random state, and validation and `samudra eval` seed that state.
The first version answered one experiment; the second used extension points that already existed.

## Definition of done

In this research codebase, there are two kinds of work here, and "done" means different things for each.

**Infrastructure** (library code, data pipelines, loaders: anything others build on). A change is done when:

1. The implementing agent believes the feature is complete, as the human described it.
2. One or more adversarial reviewers (another agent or an automated code reviewer) have assessed it for correctness
   and quality. All major feedback is addressed. Whether minor feedback blocks a merge is up to the human.
3. CI passes, and the data loader shows no automated performance regressions.

Tests come in two kinds. *Checks* are ordinary unit tests ("hand tests"). The implementer writes them to mirror CI and
to guard against regressions during refactors. Humans won't review them closely. *Searches* are property-based or
fuzz tests (we use Hypothesis), written by an adversary rather than by the implementer, to hunt for bugs the
implementer didn't think of. Criticism from an adversary is a gift. Not all implementations will undergo adversarial
fuzz testing, but will at least have to pass human and agentic code review.

Searches follow these conventions. `docs/contributing.md` covers writing, running, and reading them, and
`verification/README.md` explains the tooling:

* Keep them flat: `tests/test_*_properties.py` for `samudra` and `data/tests/test_*_properties.py` for
  `ocean_preprocessing`. PR CI runs them with 40 examples each: the root CPU workflow in a separate step, and the
  data workflow alongside the rest of the data suite. The nightly `Property soak` workflow runs 1,000.
* Prefer small independent oracles, metamorphic transformations, and explicit state models. The sampler simulation in
  `tests/test_sampler_properties.py` is a CPU-only example that needs no training, process group, or GPU.
* When a property guards against a bug we've had before, add that bug as a *fault*: a named source substitution in
  the tested subsystem's `*_faults.py` catalog, listing the properties that should detect it. The `Property mutation
  gate` workflow plants each fault in a *mutant* and checks that a detector fails. It covers only `data/` catalogs so
  far. A new property doesn't need a fault.
* Mark a property whose invariant isn't agreed yet with `@pytest.mark.invariant(status="proposed")`, so triage keeps
  its failures out of bug reports.
* The runners, profiles, and reporting live in the `verification/` project (`samudra_verification`).

While iterating, run only the tests that cover the code you changed, and let CI run the full suite.
`uvx pre-commit run` checks staged files only.

**Experiments** (training runs, ablations, results reports): see
[Experimental work and results PRs](#experimental-work-and-results-prs).

## Experimental work and results PRs

For experiments, exploratory work, and result reports that are not intended to merge:

* Use an `experiment/<descriptive-name>` branch, especially when committing results, figures, or run artifacts.
* Open a draft PR and apply the `experiment` label. State in the PR description that it is an experiment/results record
  and is not intended to merge.
* For an existing results PR on another branch, apply the `experiment` label; there is no need to rename its branch.

Either the `experiment/` head-branch prefix or the `experiment` PR label skips automatic PR CI jobs, including
pre-commit, CPU/GPU tests, data tests, container builds, and release smoke builds. Workflow entries may still appear
with skipped jobs, but they do not allocate runners. Adding the label does not cancel jobs already running; cancel
those separately when needed. Normal main-branch, merge-queue, scheduled, release, and manual workflows still run.
GPU tests and container builds never run on pull requests, labeled or not: they run in the merge queue, on `main`, or
when dispatched by hand (see `.github/CI-README.md`).

If experimental work becomes a merge candidate, create a normal development branch and PR with the intended changes
and no `experiment` label, then require the usual CI checks.
Continue running relevant local checks for experimental code and preserve run/data provenance in result reports.

## Development commands

```bash
uv sync --dev && source .venv/bin/activate          # set up the root environment

uv run pytest tests/test_stepper.py                 # tests for what you changed
uv run pytest -m "not manual and not cuda" -n auto  # the CPU suite CI runs
uv run pytest -m cuda                               # needs a GPU
uv run pytest -m manual -k test_whatever            # manual tests, run one at a time
uv run pytest --benchmark-only --benchmark-autosave # benchmarks

uvx pre-commit run              # lint/format/type-check staged files
uvx pre-commit run --all-files  # everything; also regenerates config JSON schemas
```

### Long-running commands and agent logs

Write logs from long-running commands (visualization, profiling, large test runs) to `agent-logs/` at the repository
root. It is gitignored, and it keeps a record a human can read later. Name each file
`<YYYYmmdd-HHMMSS>-<short-task>.log` so parallel agents don't overwrite each other:

```bash
mkdir -p agent-logs
LOG=agent-logs/$(date +%Y%m%d-%H%M%S)-viz.log
PYTHONUNBUFFERED=1 uv run python -m samudra.viz ... > "$LOG" 2>&1 &
tail -f "$LOG"   # or check back periodically
```

These logs are only for processes you run locally. Remote jobs keep their own logs: SkyPilot on the cluster
(`sky logs <cluster>`), and Slurm wherever the `sbatch` script's `--output` points. Record the cluster name or job ID
in your local log or PR so the human can find them.

## Where to look

Read the relevant doc before changing a subsystem. Use `ls` and search for the current file layout. This file
deliberately doesn't mirror it.

| Topic | Doc |
| --- | --- |
| Using Samudra as a library, in Python | `docs/getting-started/python-quickstart.md` |
| Extending Samudra: its extension points and why each is shaped as it is | `docs/design/extending-samudra.md`, `docs/design/library-rfc.md` |
| Architecture overview, components | `docs/concepts/architecture.md` |
| Emulators: `start`, `step`, `predict`, noise and ensembles | `docs/models/emulator.md` |
| Training loops: objectives and the rollout recipe | `docs/concepts/rollout-recipe.md` |
| Models (Samudra, samudra-multi, SamudraMini) and their blocks | `docs/models/` |
| Configuration (YAML, `!include`, overrides, schemas) | `docs/config.md` |
| Stepper (single step vs. autoregressive rollout) | `docs/stepper.md` |
| Training, evaluation, visualization | `docs/train.md`, `docs/eval.md`, `docs/viz.md` |
| Datasets: what's published and where | `docs/data.md`, `docs/datasets.md` |
| LLC4320 data | `docs/llc.md` |
| Ocean physics, and the invariants data and models must satisfy | `docs/concepts/ocean-physics.md`, `docs/invariants.md` |
| Losses, schedules, EMA, samplers, distributed helpers | `docs/utils/` |
| Rust data loader | `docs/rust-data-loader.md` |
| Architecture search | `docs/search.md` |
| Running on SkyPilot / NYU Torch HPC | `docs/run.md`, `docs/torch.md` |
| Contributing, releasing | `docs/contributing.md`, `docs/releasing.md` |

Config presets ship inside the package (`src/samudra/configs/`), so an installed user can run
`samudra train samudra_om4/train.yaml` by preset name. Presets are resolved in `config_base.py`, and a filesystem path
takes precedence over a preset with the same name. Test-only fixture configs live under `tests/configs/` and are not
shipped.

## Known gotchas

These are the ones we know about. The project changes quickly, so assume there are others you haven't hit yet, and
add them here when you find them. Data-specific gotchas (mislabeled `areacello` units, calendars, means vs.
snapshots) are in `data/AGENTS.md`.

* **Python versions differ by project.** The root package supports 3.12 and 3.13 (`>=3.12,<3.14`; CI tests both, and 3.13 is Colab's default runtime). `data/` is pinned to 3.12.
* **Shape annotations are not runtime-checked in `samudra`.** The pytest jaxtyping hook in `pyproject.toml`
  (`--jaxtyping-packages=data,datasets,...`) names top-level packages `data` and `datasets`, and neither exists on the
  test path. Treat annotations like `Float[Tensor, "batch lat lon"]` as documentation. Tests won't catch a wrong one.
* **Two heat capacities.** `samudra.constants.CP_SW` is 3992 J kg⁻¹ K⁻¹, while `samudra.metrics.kernels.CP` is
  3850. OHC from the two code paths differs by 3.7%, so don't compare them directly (#975).
* **`WandBLogger` is global state.** Constructing a `Trainer` or `Eval` initializes it, so tests that do need a
  `MultitonScope` to stay isolated.
* **Channels are flattened by depth.** Prognostic variables appear as `thetao_0` … `thetao_18`; level 0 is the
  surface. Variable sets are chosen by key (e.g. `prognostic_vars_key: thermo_dynamic_all`) in
  `src/samudra/constants.py`.
* **Benchmarks run only on pushes to `main`**, not on PRs. A performance regression shows up as an alert after merge.
  If you touch the data loader or core loops, run the benchmarks locally and compare
  (`uv run pytest-benchmark compare`).
* **Config JSON schemas are generated, not committed.** `src/samudra/configs/schemas/` appears after
  `uvx pre-commit run --all-files`.

## Glossary

A quick reference for agents. `docs/concepts/ocean-physics.md` is the fuller explainer, with sources.

### Projects and simulations

* **OM4**: GFDL's global ocean–sea-ice model (built on the MOM6 ocean code), the ocean component of CM4. We emulate
  the OM4p25 configuration: nominal 1/4° resolution on a tripolar grid, forced by JRA55-do atmospheric reanalysis
  under the OMIP-2 protocol, 1958–2022. Its output is regridded to 1°, 1/2°, and 1/4° Gaussian grids and remapped to
  19 depth levels.
* **CM4**: GFDL's coupled climate model (atmosphere, ocean, land, sea ice). SamudrACE emulates CM4 pre-industrial
  control runs. Uses a no-leap calendar.
* **LLC4320**: an MITgcm global ocean simulation at 1/48° (~2 km) on a lat-lon-cap grid, with hourly output covering
  about 14 months (Sept 2011 – Nov 2012). It resolves submesoscale motion that OM4 does not.
* **ACE / ACE2**: Ai2 Climate Emulator, an ML atmosphere (and land) emulator with a 6-hour step.
* **SamudrACE**: Samudra coupled to ACE2. The atmosphere passes 5-day-mean surface fluxes and wind stress to the
  ocean; the ocean returns sea-surface temperature and sea-ice fraction.
* **Samudra / Samudra 2**: the original 1° ConvNeXt U-Net emulator (Dheeshjith et al., GRL 2025), and its successor,
  which scales to 1/2° and 1/4° with a dynamic variance-weighted loss.
* **samudra-multi, SamudraMini**: an encoder–processor–decoder model that trains on several resolutions at once, and a
  single PerceiverIO model for lightweight experiments.

### Grids and data

* **Tripolar grid**: OM4's native curvilinear grid. It moves the North Pole singularity onto two poles over land, so
  the Arctic isn't a hole.
* **Lat-lon-cap (LLC)**: MITgcm's grid of 13 faces. Regular within each face, not across faces.
* **Gaussian grid**: our training grid. Regular in longitude, Gaussian-quadrature latitudes (very close to uniform).
  Rectilinear, so 2-D lat/lon are an outer product of 1-D axes. `grid_type: gaussian` in metadata.
* **Prognostic variables**: the ocean state the model predicts and feeds back into itself (`thetao`, `so`, `uo`, `vo`,
  `zos`).
* **Boundary (forcing) variables**: inputs supplied from outside at every step and never predicted (`tauuo`, `tauvo`,
  `hfds`, `hfds_anomalies`, optionally `wfo`).
* **Rollout**: an autoregressive run where each prediction becomes the next input. Training rolls out a few steps;
  evaluation rolls out years (~580 five-day steps for 2014–2022).
* **Time step**: nominally 5 days. Each calendar year holds 73 steps, re-anchored to January 3, so the step across
  a leap-year boundary is 6 days (16 such steps in 1958–2022). The stored record has 4745 steps.
* **ARCO**: analysis-ready, cloud-optimized. Data that is preprocessed and chunked for direct cloud reads.
* **OSN**: Open Storage Network, an S3-compatible object store. Our public bucket is
  `https://nyu1.osn.mghpcc.org/m2lines-pubs/`.
* **Torch**: NYU's HPC cluster (Slurm), not PyTorch. See `docs/torch.md`.

### Variables and units

Typical ranges are order-of-magnitude sanity checks for 5-day means, not hard bounds. A value far outside them usually
means a unit, sign, mask, or normalization bug.

| Name | Meaning | Units | Typical range |
| --- | --- | --- | --- |
| `thetao` | Potential temperature: what a parcel's temperature would be if brought adiabatically to the surface | °C | −2 (seawater freezes ≈ −1.9 °C) to ~32 at the surface; 0–4 in the deep ocean |
| `so` | Practical salinity (PSS-78; dimensionless, written "psu") | psu | 33–37 in the open ocean; up to ~40 in marginal seas; lower near ice melt and river mouths |
| `uo`, `vo` | Eastward, northward velocity (rotated from the native grid's x/y) | m s⁻¹ | mostly < 0.5; ~1–2 in the strongest jets (Gulf Stream, Kuroshio, ACC); < 0.1 at depth |
| `zos` | Sea surface height above the geoid | m | about ±2 globally; lowest around Antarctica |
| `tauuo`, `tauvo` | Eastward, northward wind stress on the ocean surface | N m⁻² | ~0.1 typical; ~0.3–0.5 under strong westerlies |
| `hfds` | Net surface heat flux, **positive into the ocean** | W m⁻² | hundreds in either direction; largest losses over western boundary currents in winter. Global mean ≈ 0–1 |
| `hfds_anomalies` | `hfds` minus its day-of-year climatology | W m⁻² | tens |
| `wfo` | Net water flux into the ocean (precipitation − evaporation + runoff + ice melt), positive into the ocean | kg m⁻² s⁻¹ | ~10⁻⁵–10⁻⁴; 10⁻⁴ kg m⁻² s⁻¹ ≈ 8.6 mm/day |
| `lev` | Depth of each layer's center (19 levels, 2.5–6000 m) | m | |
| `dz` | Layer thickness (5 m at the surface to 1000 m at depth) | m | sums to 6500 |
| `areacello` | Grid cell area | m² (despite the `km2` attribute; see `data/AGENTS.md`) | |
| `ocean_fraction`, `mask_k` | Fraction of a cell that is ocean at each level; boolean wet mask at level `k` | — | 0–1 |
| OHC | Ocean heat content, ρ₀ c_p Σ θ dz with ρ₀ = 1035 kg m⁻³ and c_p = 3992 J kg⁻¹ K⁻¹ (MOM6's value; `samudra.metrics` uses 3850, see gotchas) | J m⁻² per column; J globally (1 ZJ = 10²¹ J) | |

### Physics for sanity checks

* **Heat budget.** The ocean exchanges heat only through its surface. So the change in global OHC over a step should
  approximately equal area-integrated `hfds` × Δt. For scale: 100 W m⁻² for 5 days (4.3 × 10⁷ J m⁻²) warms a 50 m
  mixed layer by about 0.2 °C (ρ₀ c_p ≈ 4.1 × 10⁶ J m⁻³ K⁻¹).
* **Salt conservation.** Total salt is conserved. Mean salinity is total salt divided by volume, so freshwater input
  changes it by dilution only when it changes the ocean's volume. Our levels have fixed volume, and in v2026-09 total
  salt (Σ S × volume) drifts by only ~3 × 10⁻⁸ per year. Global-mean salinity should not drift during a rollout.
* **Geostrophy.** Away from the equator, surface currents balance SSH gradients: u ≈ (g/f) k × ∇η, with
  f = 2Ω sin(lat) ≈ 10⁻⁴ s⁻¹ at mid-latitudes. A 1 m SSH change over 100 km implies ~1 m s⁻¹ flow. Use this to
  check `zos` against `uo`/`vo`. It breaks down near the equator, where f → 0.
* **Ekman transport.** Wind stress drives a depth-integrated volume transport of τ/(ρ₀ f) (m² s⁻¹) in the surface
  layer, at right angles to the wind (to the right in the Northern Hemisphere). The surface current itself turns
  less, about 45° in the classical theory.
* **Stable stratification.** Density generally increases with depth. Where temperature increases with depth,
  salinity must compensate. Widespread inversions mean something is wrong.

## Ocean state invariants

Properties a correct dataset, pipeline, or model must satisfy. Use them as metamorphic tests and as smoke checks on
any new dataset, pipeline stage, or rollout. `docs/concepts/ocean-physics.md` explains why each holds, gives
reference values measured on the v2026-09 stores, and cites sources. Read it before changing the data pipeline or
metrics.

* **Across resolutions, linear integrals are conserved.** Area, ocean area, volume, heat, salt, area-mean `zos`, and
  volume-mean temperature and salinity agree across 1°, 1/2°, and 1/4° (to six significant figures in v2026-09). A
  mismatch beyond ~0.1% is a data-engineering bug.
* **Across resolutions, quadratic quantities only decrease.** Variance, KE, EKE, and gradient magnitudes must not grow
  as data is coarsened. Coarsening never creates new extremes. Spectra agree at scales much larger than the coarse grid spacing and any
  filter scale.
* **Within a dataset:** masks nest with depth, `ocean_fraction` lies in [0, 1] and doesn't increase with depth, NaNs
  match the masks, temperature ≥ freezing, salinity ≥ 0, area-mean `zos` ≈ 0, the global heat budget closes, total
  salt doesn't drift, and steps are 5 days apart except a 6-day step across each leap-year boundary.
* **Model and loader:** longitude-roll equivariance (for rolls that are multiples of the downsampling factor, with
  learned positional channels off), insensitivity to land values, batch independence, restart invariance, Rust/Python
  loader equivalence, normalization round trips, and forcing that measurably matters.
* **Judging skill:** for short-term forecasts, beat persistence and climatology. Raw RMSE in the deep ocean looks
  excellent even for a model that has learned nothing.

Known deviations in v2026-09 are tracked in #972 (`areacello` radius and label), #973 (volume ~10% high from
full-thickness bottom cells), and #974 (near-fresh estuary cells, likely physical). Reference statistics will be
published with releases (#976). Automated invariant tests are tracked in #977.
