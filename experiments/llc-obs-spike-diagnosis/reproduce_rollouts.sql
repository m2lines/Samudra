-- SPDX-FileCopyrightText: 2026 Samudra Authors
-- SPDX-License-Identifier: Apache-2.0
--
-- Reproduce the 30-day rollout numbers in "LLC + observation experiments: status report"
-- from the public OSN copy. Run with the DuckDB CLI:  duckdb < reproduce_rollouts.sql
-- rollout_eval.py wrote per-origin, per-channel MSE every day of a 30-day rollout; an
-- RMSE is the square root of the mean MSE over origins (rollout_scores.parquet).

INSTALL httpfs;
LOAD httpfs;
CREATE TABLE s AS SELECT * FROM read_parquet('__BASE__/rollout_scores.parquet');
CREATE TABLE d AS SELECT * FROM read_parquet('__BASE__/rollout_diagnostics.parquet');

-- 1. Observed SST (degC) and SSH (cm) RMSE by lead day, 60 origins (2013-11 to 2014-07).
CREATE TABLE o AS
SELECT estimate, channel, lead_hours // 24 AS lead_day, sqrt(avg(mse_physical)) AS rmse
FROM s WHERE source = 'obs' GROUP BY ALL;
PIVOT (SELECT estimate, lead_day, round(rmse, 2) AS sst_degC FROM o
       WHERE channel = 'thetao_0' AND lead_day IN (1, 3, 7, 14, 21, 30))
ON lead_day IN (1, 3, 7, 14, 21, 30) USING any_value(sst_degC) ORDER BY "7";
PIVOT (SELECT estimate, lead_day, round(100 * rmse, 1) AS ssh_cm FROM o
       WHERE channel = 'zos' AND lead_day IN (1, 3, 7, 14, 21, 30))
ON lead_day IN (1, 3, 7, 14, 21, 30) USING any_value(ssh_cm) ORDER BY "7";

-- 2. Does LLC help? Each origin's observation score (mean over SST and SSH of normalized
--    RMSE), LLC + observations minus observations only, same beta2 and update.
--    Positive gain means the LLC-trained run is better.
WITH p AS (
  SELECT estimate, origin, lead_hours // 24 AS lead_day, avg(sqrt(mse_normalized)) AS score
  FROM s WHERE source = 'obs' GROUP BY ALL
)
SELECT replace(m.estimate, 'mixed-', '') AS setting, m.lead_day, count(*) AS origins,
       round(avg(o.score - m.score), 4) AS mean_gain,
       round(stddev(o.score - m.score) / sqrt(count(*)), 4) AS standard_error,
       round(avg((m.score < o.score)::INT), 2) AS share_of_origins_llc_better
FROM p m JOIN p o
  ON o.origin = m.origin AND o.lead_day = m.lead_day
 AND o.estimate = replace(m.estimate, 'mixed', 'obsonly')
WHERE m.estimate LIKE 'mixed-%' AND m.lead_day IN (1, 7, 14, 30)
GROUP BY ALL ORDER BY setting, m.lead_day;

-- 3. LLC (24 origins, 2012-09-21 to 2012-10-16): channel-mean normalized RMSE of the
--    surface fields the model sees (SST, SSH) and of the 200 subsurface channels, for
--    the runs that train on LLC and the baselines.
WITH l AS (
  SELECT estimate, lead_hours // 24 AS lead_day, channel, sqrt(avg(mse_normalized)) AS r
  FROM s WHERE source = 'llc' AND estimate NOT LIKE 'obsonly-%' GROUP BY ALL
)
SELECT estimate, lead_day,
       round(avg(r) FILTER (WHERE channel IN ('thetao_0', 'zos')), 3) AS surface,
       round(avg(r) FILTER (WHERE NOT regexp_matches(channel, '_0$') AND channel != 'zos'), 3) AS subsurface,
       round(avg(r) FILTER (WHERE regexp_matches(channel, '^thetao_([1-9]|[1-4][0-9]|50)$')), 3) AS temperature,
       round(avg(r) FILTER (WHERE regexp_matches(channel, '^so_([1-9]|[1-4][0-9]|50)$')), 3) AS salinity,
       round(avg(r) FILTER (WHERE regexp_matches(channel, '^(uo|vo)_([1-9]|[1-4][0-9]|50)$')), 3) AS velocity
FROM l WHERE lead_day IN (1, 7, 14, 30)
GROUP BY ALL ORDER BY lead_day, subsurface;

-- 4. Drift and stability on observation origins: change of the area-mean predicted SST
--    and SSH between day 1 and day 30, largest normalized prediction, and the first
--    nonfinite step (none).
SELECT estimate,
       round(avg(mean_sst_degC) FILTER (WHERE lead_hours = 720)
             - avg(mean_sst_degC) FILTER (WHERE lead_hours = 24), 2) AS sst_change_degC,
       round(100 * (avg(mean_ssh_m) FILTER (WHERE lead_hours = 720)
                    - avg(mean_ssh_m) FILTER (WHERE lead_hours = 24)), 1) AS ssh_change_cm,
       round(max(max_abs_normalized) FILTER (WHERE lead_hours = 720), 1) AS largest_day30,
       max(first_nonfinite_step) AS first_nonfinite_step
FROM d WHERE source = 'obs' GROUP BY estimate ORDER BY estimate;

-- 5. The check that came first: 72 h rollouts from the eight logged validation origins
--    (check_scores.parquet) against the validation logged during training (run-metrics).
--    Persistence matches exactly; the model differs by bf16 rounding, most (up to 1.7%
--    of MSE) on 24 h observed SSH, whose error is the smallest.
CREATE TABLE logged AS SELECT * FROM read_parquet('__METRICS__/metrics.parquet')
WHERE metric LIKE 'snapshot_val/%/mse_normalized' AND updates IN (10000, 11000);
WITH ours AS (
  SELECT source, estimate, lead_hours, channel, avg(mse_normalized) AS mse
  FROM read_parquet('__BASE__/check_scores.parquet') GROUP BY ALL
), runs AS (SELECT DISTINCT estimate FROM ours WHERE estimate LIKE '%@%')
SELECT r.estimate,
       round(max(abs(o.mse - l.value) / l.value) FILTER (WHERE o.estimate = r.estimate), 4) AS model_worst,
       round(median(abs(o.mse - l.value) / l.value) FILTER (WHERE o.estimate = r.estimate), 6) AS model_median,
       max(abs(o.mse - l.value) / l.value) FILTER (WHERE o.estimate = 'persistence') AS persistence_worst
FROM runs r
JOIN ours o ON o.estimate IN (r.estimate, 'persistence')
JOIN logged l
  ON l.run = split_part(r.estimate, '@', 1)
 AND l.updates = split_part(r.estimate, '@', 2)::INT
 AND l.metric = format('snapshot_val/{}/{}/{}h/{}/mse_normalized', o.source,
                       CASE WHEN o.estimate = 'persistence' THEN 'persistence' ELSE 'model' END,
                       o.lead_hours, o.channel)
GROUP BY r.estimate ORDER BY r.estimate;
