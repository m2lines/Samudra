-- SPDX-FileCopyrightText: 2026 Samudra Authors
-- SPDX-License-Identifier: Apache-2.0
--
-- Reproduce the numbers in "LLC + observation experiments: status report" from the
-- public OSN copy of the run metrics. Run with the DuckDB CLI:  duckdb < reproduce_report.sql
-- Scores are normalized RMSE (lower is better). Per-channel validation is logged as
-- mean squared error, so RMSE = sqrt(mse_normalized).

INSTALL httpfs;
LOAD httpfs;
CREATE TABLE m AS SELECT * FROM read_parquet('__BASE__/metrics.parquet');
CREATE TABLE b AS SELECT * FROM read_parquet('__BASE__/fair_baselines.parquet');

-- 1. Observation validation score: final, before post-training, and at 6,000 updates.
SELECT run, updates, round(value, 4) AS obs_score
FROM m
WHERE metric = 'snapshot_val/obs/normalized_rmse/channel_mean'
  AND updates IN (6000, 10000, 11000)
ORDER BY updates, run;

-- 2. Where the gap is: 24 h observation error by field at update 10,000.
SELECT run,
       regexp_extract(metric, '^snapshot_val/obs/model/24h/([a-z0-9_]+)/', 1) AS field,
       round(sqrt(value), 4) AS rmse_24h
FROM m
WHERE updates = 10000
  AND metric IN ('snapshot_val/obs/model/24h/thetao_0/mse_normalized',
                 'snapshot_val/obs/model/24h/zos/mse_normalized')
ORDER BY field, run;

-- 3. Stability: forecast-loss violations (an OBS update whose loss exceeds 10x the
--    median of the previous 50 OBS updates) and the worst validation after update 1,000.
WITH f AS (
  SELECT run, value,
         row_number() OVER w AS i,
         median(value) OVER (w ROWS BETWEEN 50 PRECEDING AND 1 PRECEDING) AS trailing_median
  FROM m
  WHERE metric = 'train/obs/forecast'
  WINDOW w AS (PARTITION BY run ORDER BY updates)
), v AS (
  SELECT run, max(value) AS worst
  FROM m
  WHERE metric = 'snapshot_val/obs/normalized_rmse/channel_mean' AND updates >= 1000
  GROUP BY run
)
SELECT run, count(*) FILTER (WHERE i > 50 AND value > 10 * trailing_median) AS violations,
       round(any_value(worst), 4) AS worst_validation
FROM f JOIN v USING (run)
GROUP BY run
ORDER BY run;

-- 4. LLC below the surface (levels 1-50), mixed runs: channel-mean RMSE over the
--    24, 48 and 72 h leads, by variable and overall.
WITH c AS (
  SELECT run, updates,
         regexp_extract(metric, '^snapshot_val/llc/model/\d+h/([a-z]+)_\d+/mse_normalized$', 1) AS variable,
         sqrt(value) AS rmse
  FROM m
  WHERE metric SIMILAR TO 'snapshot_val/llc/model/(24|48|72)h/[a-z]+_([1-9]|[1-4][0-9]|50)/mse_normalized'
    AND updates IN (10000, 11000)
    AND run LIKE 'mixed-%'  -- Observation-only runs log LLC validation but never train on it.
)
SELECT run, updates,
       round(avg(rmse) FILTER (WHERE variable = 'thetao'), 3) AS temperature,
       round(avg(rmse) FILTER (WHERE variable = 'so'), 3) AS salinity,
       round(avg(rmse) FILTER (WHERE variable = 'uo'), 3) AS u,
       round(avg(rmse) FILTER (WHERE variable = 'vo'), 3) AS v,
       round(avg(rmse), 3) AS all_subsurface
FROM c
GROUP BY run, updates
ORDER BY updates, run;

-- 5. The baselines in the same table (fair_llc_baselines.py, same 8 LLC forecasts).
SELECT method,
       round(any_value(value) FILTER (WHERE channel_group = 'subsurface/thetao'), 3) AS temperature,
       round(any_value(value) FILTER (WHERE channel_group = 'subsurface/so'), 3) AS salinity,
       round(any_value(value) FILTER (WHERE channel_group = 'subsurface/uo'), 3) AS u,
       round(any_value(value) FILTER (WHERE channel_group = 'subsurface/vo'), 3) AS v,
       round(any_value(value) FILTER (WHERE channel_group = 'subsurface'), 3) AS all_subsurface
FROM b
WHERE lead = 'all'
GROUP BY method
ORDER BY all_subsurface;

-- 6. LLC surface fields the model sees, against persistence (beta 0.95 mixed run,
--    update 10,000), by lead; the report quotes the mean over the three leads.
SELECT regexp_extract(metric, '^snapshot_val/llc/([a-z]+)/', 1) AS method,
       regexp_extract(metric, '/(\d+h)/', 1) AS lead,
       regexp_extract(metric, '/\d+h/([a-z0-9_]+)/', 1) AS field,
       round(sqrt(value), 3) AS rmse
FROM m
WHERE run = 'mixed-beta0.95' AND updates = 10000
  AND metric SIMILAR TO 'snapshot_val/llc/(model|persistence)/(24|48|72)h/(thetao_0|zos)/mse_normalized'
ORDER BY field, method, lead;

-- 7. Velocity overfitting (beta 0.95 mixed run): u at level 10, 24 h lead, on
--    validation, against the median LLC training forecast loss in 500-update windows.
SELECT updates, round(sqrt(value), 3) AS u10_rmse_24h
FROM m
WHERE run = 'mixed-beta0.95' AND metric = 'snapshot_val/llc/model/24h/uo_10/mse_normalized'
  AND updates IN (2000, 10000);
SELECT (updates // 500) * 500 AS window_start, round(median(value), 4) AS llc_train_forecast
FROM m
WHERE run = 'mixed-beta0.95' AND metric = 'train/llc/forecast'
  AND (updates // 500) * 500 IN (1000, 9000)
GROUP BY window_start
ORDER BY window_start;
