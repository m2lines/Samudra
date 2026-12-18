# How well can conserving redistribution reproduce OM4's steps? (Gate 3)

An experiment record, not intended to merge. It tests `samudra.redistribution` (feature PR #1087) with no network
at all.

## The operator

The operator updates temperature by moving water between neighbouring cells. Each cell sends parts of its volume to
its 26 neighbours or keeps it. Balancing iterations (Sinkhorn) make every cell send out exactly its volume, so heat
is conserved exactly. When they also make every cell receive its volume, each new temperature is an average of its
neighbours' old ones, and no new extremes can form. `surface_input` adds each column's surface heat flux to its top
50 m.

## The fit

For five OM4 5-day steps (four seasons of 2010, plus mid-1990), the 26 neighbour proposals of every cell and the
surface gate are fitted directly. Adam runs 300 iterations to minimise the volume-weighted squared error against
OM4's next temperature. This gives the best one-step temperature any network head could produce with this stencil,
4 substeps per step, and a given number of iterations. It is an upper bound on what the operator can express, not
a forecast skill.

Scores are set against persistence: the previous temperature plus the step's surface heat, spread evenly down each
column's top 50 m. Persistence's RMSE is 0.053–0.061 °C over the whole ocean, and 0.13–0.14 °C over 0–700 m.

## Results

| Pass | Composition | Setting | Persistence MSE removed | Cells with a new extreme | Largest overshoot |
| --- | --- | --- | --- | --- | --- |
| 1 (`fit_redistribution.py`) | R(θ), then surface | 8 iterations, 1–4 substeps | 75–96% | not measured | not measured |
| 2 (`_v2`) | R(θ), then surface | 8 iterations | 88–95% | 0.25–0.30% | 8–22 °C |
| 2 | | same proposals, rescored at 128 iterations | 36–43% | 0.05% | 0.2–0.4 °C |
| 3 (`_v3`) | **surface, then R** | 8 iterations | 94–95% | 0.21–0.25% | 1.6–4.2 °C |
| 3 | | same proposals, rescored at 128 iterations | 43–50% | 0.05–0.06% | 0.1–0.3 °C |
| 3 | | 8 iterations + imbalance penalty 1e3, rescored at 128 | 72–76% | 0.02–0.03% | 0.1–0.3 °C |
| 3 | | 8 iterations + imbalance penalty 1e5 | 69–75% | ~0 | 0.1–0.4 °C |
| 3 | | **128 iterations throughout** | **88–91%** | 0.09–0.10% | 0.2–0.6 °C |
| OM4 itself | | its own step, against θ + surface heat | — | 0.02–0.09% | 0.5–1.2 °C |

A new extreme is a cell whose temperature leaves the range of the starting state's wet cells within 4 cells and 4
levels (the reach of 4 substeps).

## Findings

- **Surface heat must enter before redistribution.** OM4's `hfds` reaches 4,000–21,000 W/m² in river-mouth cells,
  such as the Amazon at 0.5°S, 310.5°E. That river heat leaves the cell sideways within the same step. Passes 1 and 2
  added surface heat after redistribution, and only down its own column. The fit then used unbalanced plans to
  cancel the excess, which overshot by up to 22 °C.
- **With balanced plans the operator reproduces 88–91% of OM4's change beyond persistence.** New extremes then form
  at about OM4's own rate and size. Below 2,000 m the fit also beats persistence: RMSE 0.0047 against about
  0.007 °C.
- **Iterations are the cost.** At 1° on one B200, 300 fitting iterations take about 9 minutes at 128 balancing
  iterations, against about 1.5 minutes at 8 with the penalty. Training with 8 iterations plus the penalty and
  running inference at 128 keeps 72–76%.
- **Pass 1 had a bug:** `surface_input` shared a column's heat by level count, so thin partial cells overheated.
  Fixed in #1087 (d0ab0a223). Passes 2 and 3 ran on the fixed code.

## Provenance

| Pass | Beta job | Code |
| --- | --- | --- |
| 1 | 252693 | f826e6f0d |
| 2 | 253273 | d0ab0a223 |
| 3 | 253304 | d0ab0a223 |

Each job used one 4-GPU node and fitted the five step pairs in parallel (`fit_node_v3.sh`). Data: OM4 v2026-09 at
1°. Geometry: `om4_onedeg_closure_geometry.npz`, built by `python -m samudra.conservation geometry` (see #1084).
