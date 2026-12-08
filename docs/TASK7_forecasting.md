# Task 7: Demand Forecasting

**Project:** Competitor Demand Prediction Using Job Postings (CadetX)
**Author:** Abdul-Haque Mohammed (individual track)
**Date:** 23 November 2026, figures refreshed 8 December 2026: figures are to 8 Dec (NVIDIA to 16 Nov). Rerun `python src/forecast.py` after new snapshots; see sections 7 and 8

## 1. Summary

`src/forecast.py` forecasts weekly new roles for OpenAI, Anthropic, Databricks and NVIDIA over a **shared 8-week horizon**, with the same seven candidate models and the same rolling-origin backtest for every company. The target is the survivorship-adjusted weekly series from Task 5 (`new_roles_adjusted`). The model is chosen by the one-standard-error rule and the intervals are empirical, from backtest errors. Walkthrough with charts: `notebooks/07_forecasting.ipynb`.

| Company | Chosen model | Relative MAE (vs naive) | Beats naive? | Forecast, new roles per week (step 1 to 8) |
|---|---|---|---|---|
| OpenAI | **4-week moving average** | 0.923 | yes | 94.0 (flat) |
| Anthropic | **4-week moving average** | 0.931 | yes, for the first time | 44.4 (flat) |
| Databricks | Naive (last value) | 1.000 | **no: other models score lower, but none clearly enough** | 33.3 (flat) |
| NVIDIA | Damped Holt | 0.840 | yes (9 origins) | 182.1 to 215.3 |

**Two model picks changed with the 8 Dec data: OpenAI (back from naive to the 4-week moving average) and Anthropic (from naive to the 4-week moving average).** Databricks stays naive and NVIDIA damped Holt. The rule is unchanged (section 3).

**The week of 23 Nov is confirmed low.** With its data now complete it is still low at all three companies (OpenAI 49 unique roles, Anthropic 10, Databricks 21), and the week of 30 Nov rebounds (81, 69 and 32; Task 5, section 9). Anthropic's 30 Nov snapshot turned out to be live, not stale. So the drop is real and limited to one week, which coincides with US Thanksgiving. It no longer sets any forecast on its own: it is one of the four weeks in the OpenAI and Anthropic moving averages, which pulls those forecasts down, and Databricks' naive forecast now repeats the week of 30 Nov. **Read the OpenAI and Anthropic forecasts as slightly low, and Databricks' as resting on a single week** (33.3, against 45.7 roles a week opened in the snapshots). NVIDIA, with no new data, is the only rising forecast and is still the least reliable (section 5).

**Update, 23 November 2026 (review fixes).** The first version chose models with a margin rule (relative MAE below 0.95 to beat naive) that I set after seeing the first results. It is replaced by the standard one-standard-error rule. Two picks changed: Databricks from damped Holt to the 4-week moving average, and NVIDIA from Prophet to damped Holt. OpenAI (moving average) and Anthropic (naive) are unchanged. The model-based intervals are replaced by empirical ones, because the model-based intervals for NVIDIA covered only 38% at the 80% level and 52% at the 95% level (40% and 63% for the Prophet pick it replaced).

## 2. Method

| Decision | Choice | Why |
|---|---|---|
| Target | `new_roles_adjusted` (weekly, unique roles, survivorship-corrected) | The raw series ramps up by survivorship alone, so forecasting it would extrapolate the bias (section 3) |
| Horizon | 8 weeks for all four, counted from each company's last complete week | 26 weekly points cannot support the brief's 3 to 12 months: a 12-month horizon is twice the whole history, and only 4 to 5 backtest origins have a full 8-week outcome. Eight weeks is the longest horizon I can test at all |
| Models | Naive, 4-week moving average, simple exponential smoothing, drift, damped Holt, ARIMA (p, q up to 2, d up to 1, lowest AIC), Prophet (default settings, seasonality off), in this fixed order of simplicity | Small, standard, and identical for every company. Prophet installed cleanly, so it is included |
| Excluded | Seasonal models, deep learning | Under a year of data gives no seasonality; deep learning would overfit 26 points |
| Backtest | Rolling origin, expanding window, first origin after 14 weeks, up to 8 weeks ahead from each origin | Mimics real use; one rule for every company |
| Metrics | MAE pooled over origins and steps. `rel_mae` = model backtest MAE / naive backtest MAE on the same origins and steps | Naive is 1.0, so a value below 1.0 beats naive, and results compare across companies of different size. It is relative MAE, not the classical MASE, which scales by in-sample naive errors |
| Choice rule | **One-standard-error rule.** For each model take its mean absolute error at each origin (over the steps forecast from that origin), then the mean across origins and its standard error. Find the best model, and choose the simplest model whose mean is within one SE of the best | This is the standard one-SE convention for choosing among models with noisy error estimates (Breiman et al. 1984; Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*). It prefers the simpler model when the data cannot separate it from the best. It replaced a 5% margin rule I had set after the first run |
| Intervals | Empirical: half-width at each step is the conformal-style quantile (rank ceil((n+1) x level)) of the chosen model's absolute backtest errors at that step, so the interval is symmetric around the forecast. A step with fewer than 20 errors pools neighbouring steps (window widened one step each side) until it has 20. Clipped at 0 | Model-based Gaussian intervals were badly calibrated (section 3). Empirical intervals need no distribution and are checked by leave-one-origin-out |
| Sensitivity | Unique-roles target; chosen model refit on August onwards | Checks the survivorship adjustment and the pre-August floors (correction capped at 3x) |
| Cross-check | Forecast for the next 2 weeks vs snapshot `opened_per_week` | An independent, unbiased signal. NVIDIA flagged provisional (one interval) |

NVIDIA's snapshots lag the others (latest 16 Nov, the rest 8 Dec), so its last complete week is 9 Nov and its forecast starts three weeks earlier (16 Nov). The horizon is 8 steps for everyone.

## 3. Validation

**Backtest relative MAE, adjusted target** (below 1.0 beats naive; bold = chosen):

| Model | OpenAI | Anthropic | Databricks | NVIDIA |
|---|---|---|---|---|
| Naive | 1.000 | 1.000 | **1.000** | 1.000 |
| 4-week moving average | **0.923** | **0.931** | 0.924 | 0.921 |
| Simple exponential smoothing | 0.919 | 0.992 | 0.905 | 0.952 |
| Drift | 1.105 | 1.231 | 1.061 | 0.874 |
| Damped Holt | 0.978 | 1.643 | 1.046 | **0.840** |
| ARIMA (AIC grid) | 1.263 | 1.465 | 1.132 | 0.807 |
| Prophet | 1.126 | 2.193 | 1.117 | 0.748 |
| Origins / forecasts | 12 / 68 | 12 / 68 | 12 / 68 | 9 / 44 |

`rel_mae` is the pooled ratio; the one-SE rule uses the mean of per-origin errors, which weights each origin equally, so its ranking can differ slightly.

**One-SE selection** (mean absolute error per origin, roles per week, with its SE):

| Company | Best model | Best mean (SE) | Threshold (best + 1 SE) | Chosen (simplest inside) | Chosen mean (SE) | Naive mean (SE) |
|---|---|---|---|---|---|---|
| OpenAI | Simple exponential smoothing | 20.69 (2.60) | 23.29 | 4-week moving average | 21.36 (1.87) | 24.55 (2.71) |
| Anthropic | 4-week moving average | 23.30 (1.57) | 24.86 | 4-week moving average | 23.30 (1.57) | 27.06 (3.81) |
| Databricks | Simple exponential smoothing | 18.60 (1.67) | 20.28 | Naive | 19.13 (2.27) | 19.13 (2.27) |
| NVIDIA | Prophet | 65.43 (11.21) | 76.64 | Damped Holt | 74.62 (13.75) | 100.63 (14.49) |

**Which picks changed** since 30 Nov: OpenAI went back from naive to the 4-week moving average, because naive (24.55) is now outside its band (23.29). Anthropic moved from naive to the 4-week moving average, which is now its best model, and naive (27.06) is outside the band (24.86): the first time any model has beaten naive for Anthropic. Databricks stays naive (19.13, inside 20.28). NVIDIA stays damped Holt. OpenAI's and Databricks' picks have now changed at two refreshes running, so they sit near the edge of the band.

**Interval coverage** (share of backtest actuals inside the chosen model's intervals; empirical coverage is leave-one-origin-out, each origin tested against intervals built from the other origins' errors):

| Company (chosen model) | 80% model-based | 80% empirical | 95% model-based | 95% empirical |
|---|---|---|---|---|
| OpenAI (4-week average) | 55.9% | 79.4% | 89.7% | 95.6% |
| Anthropic (4-week average) | 89.7% | 79.4% | 100% | 98.5% |
| Databricks (naive) | 95.6% | 80.9% | 100% | 97.1% |
| NVIDIA (damped Holt) | 34.1% | 84.1% | 50.0% | 97.7% |

Before the review the coverage of the picks then in use (model-based) was OpenAI 83.8% and 98.5%, Anthropic 100% and 100%, Databricks 82.4% and 98.5% (damped Holt), NVIDIA 40.0% and 63.3% (Prophet). The empirical intervals are close to nominal for all four. The price is width: NVIDIA's backtest errors are large (the week of 2 Nov), so its 95% interval runs from 0 to about 437 to 476 around a forecast of about 182 to 215. The check reuses errors from later origins, so it is leave-one-out, not a pure out-of-time test. Every interval is built from at least 20 errors.

**Survivorship check.** On the unadjusted `new_roles_unique` series a trend model beats naive for every company (best relative MAE 0.70 to 0.90: Prophet for OpenAI and Databricks, ARIMA for NVIDIA, damped Holt for Anthropic), against 0.84 to 1.00 for the chosen models on the adjusted target. On the adjusted series a trend model is chosen only for NVIDIA. The unadjusted series carries the survivorship ramp, which trend models extrapolate; this is the reason the target is the adjusted series.

**Sensitivity of the forecast** (mean over the 8 weeks, against the base forecast):

| Company | Base | Unique-roles target (same model) | Refit from August (same model) |
|---|---|---|---|
| OpenAI | 94.0 | 78.8 (-16.2%) | 94.0 (0.0%) |
| Anthropic | 44.4 | 38.8 (-12.8%) | 44.4 (0.0%) |
| Databricks | 33.3 | 32.0 (-3.9%) | 33.3 (0.0%) |
| NVIDIA | 199.0 | 224.2 (+12.1%) | 299.7 (+50.2%) |

The moving average and naive use only the latest weeks, so refitting from August cannot change them. The unique-roles levels are lower for the first three mostly because the adjustment itself raises the series; less so for Databricks, whose naive forecast uses only the newest week, where the adjustment is small. NVIDIA is different: its trend model gives a higher forecast on the unique series (probably extrapolating the survivorship ramp) and on a shorter window, so its trend is not stable.

**Cross-check against snapshot inflow** (forecast for the next 2 weeks vs `opened_per_week`, 4 Nov to 8 Dec; NVIDIA 4 to 16 Nov):

| Company | Forecast, next 2 weeks | Snapshot opened per week | Ratio |
|---|---|---|---|
| OpenAI | 94.0 | 74.7 | 1.26 |
| Anthropic | 44.4 | 50.6 | 0.88 |
| Databricks | 33.3 | 45.7 | 0.73 |
| NVIDIA (provisional) | 184.6 | 145.8 | 1.27 |

All four are within 27% of the flows again (on 30 Nov the three naive forecasts were 0.29 to 0.72). Databricks' forecast is the lowest against its inflow, because its naive forecast repeats one modest week. The forecast counts unique roles and the flows count postings, so the ratio is a loose check, not a test.

**Sanity checks (run and fail loudly on every run of `forecast.py`):** same 8-step horizon for all four; same seven models for all four; no negative forecasts or bounds; lo95 <= lo80 <= forecast <= hi80 <= hi95; exactly one chosen model per company and target; weekly series contiguous; every interval built from at least 20 backtest errors; every model produced a forecast at every origin; and a leakage test that replaces all data after an origin with different values and confirms every model's forecast at that origin is unchanged (all models, all companies).

## 4. Outputs (`data/processed/`, all committed: no description text)

| File | What | Used in |
|---|---|---|
| `forecasts.csv` | Per company and step (1 to 8): `week_start`, `model`, `forecast`, empirical `lo80`, `hi80`, `lo95`, `hi95`, `n_errors` (errors behind the interval) | Tasks 8, 9, 10 |
| `backtest_metrics.csv` | Company x target x model: `mae`, `rel_mae` (relative MAE vs naive), `origin_mae`, `origin_mae_se`, `one_se_threshold`, `within_1se_of_best`, `best_model`, `chosen`, coverage at 80% and 95% (`_model` and `_empirical`), `n_origins`, `n_forecasts` | Task 9 |
| `forecast_sensitivity.csv` | Company x scenario (`base`, `unique_target`, `from_august`) x week: `forecast`, `base_forecast`, `diff_pct`, `n_weeks_fitted` | Task 9 |
| `forecast_crosscheck.csv` | Forecast for the next 2 weeks vs `opened_per_week`, `ratio`, `flows_provisional` | Task 9 |

`forecasts.csv` uses the shared structure of Task 5 (`company_name` + `week_start` + metrics), so it joins directly to `weekly_postings.csv`. The unit is weekly unique new roles, survivorship-adjusted. Forecasts do not refresh with the snapshot schedule; rerun `python src/forecast.py` after `trends.py`.

## 5. Key findings

**OpenAI (main company).**
- **Chosen model and why:** the 4-week moving average (naive on 30 Nov, the moving average on 23 Nov). Simple exponential smoothing has the lowest mean error (20.69); the moving average (21.36) is inside one SE of it and is the simplest model there, because naive (24.55) is now outside. It beats naive by 8% on relative MAE (0.923, MAE 20.0 roles a week).
- **Forecast:** a flat 94.0 new roles a week for 7 Dec to 25 Jan, the mean of the weeks of 9 to 30 Nov. The empirical 80% interval is about 58 to 130 and the 95% interval about 45 to 143. This is a level, not a trend. The low week of 23 Nov is one of the four weeks averaged, so the level is slightly low.
- **Agreement:** the forecast is 1.26 times the 74.7 roles a week OpenAI opened in the snapshots. OpenAI is the only company whose open stock grew (+8.3%, Task 5), and the forecast does not contradict that, but it cannot confirm acceleration either.
- **Sensitivity:** unchanged when refitted from August; 16% lower on the unique-roles target, which is the adjustment itself.

**Anthropic.** For the first time a model beats naive: the 4-week moving average is both the best by mean error (23.30) and the simplest model inside the band, with naive (27.06) outside (relative MAE 0.931; SES 0.992, damped Holt 1.643, Prophet 2.193). The forecast is a flat 44.4 a week (10.5 on 30 Nov, 40.5 on 23 Nov), the mean of the weeks of 9 to 30 Nov, which include the 10-role week of 23 Nov and the 69-role rebound of 30 Nov. The empirical 80% interval is about 16 to 73 at step 1 and 0 to 91 by step 6; the 95% interval reaches 0 to 113. Coverage is 79% and 98%. Cross-check ratio 0.88.

**Databricks.** Still naive (the 4-week moving average on 23 Nov). Simple exponential smoothing has the lowest mean error (18.60) and naive (19.13) is inside the band, so naive is chosen. The forecast is a flat 33.3 a week, the value of the week of 30 Nov (20.5 on 30 Nov, 54.4 on 23 Nov); the 80% interval is about 6 to 60 at step 1 and 0 to 72 from step 6. Cross-check ratio 0.73: it rests on one week and sits below the inflow, and Databricks' open stock is shrinking (Task 5).

**NVIDIA (provisional).**
- **Chosen model and why:** damped Holt (relative MAE 0.840), the simplest model inside one SE of Prophet, which has the lowest mean error. The first version chose Prophet.
- **Forecast:** rising from 182.1 (week of 16 Nov) to 215.3 (4 Jan). NVIDIA has no new data since 16 Nov; the forecast moved because the 26-week window now starts on 8 Jun (23 NVIDIA weeks, was 24) and the survival correction is re-estimated. The trend leans on the large week of 2 Nov (274 unique roles, flagged as a spike in Task 5), and the snapshot flows do not show growth: NVIDIA's open stock fell 2.4% over its one 12-day interval.
- **Reliability:** the empirical intervals are close to nominal in the backtest (84% and 98%) but very wide: the 80% interval is about 123 to 241 at step 1 and reaches 0 from step 5, and the 95% interval runs from 0 to about 437 to 476. The forecast itself is unstable: refit from August the damped Holt forecast is 50% higher, and on the unique-roles series 12% higher. The cross-check (1.27) uses provisional flows. Treat the NVIDIA forecast as a wide range, not a number.

**Across companies.** The forecast ranking by weekly new roles is NVIDIA (about 199 on average), OpenAI (94), Anthropic (44), Databricks (33). Anthropic now ranks above Databricks (on 23 and 30 Nov it was below). Only NVIDIA has a forecast that moves, and it is the one the checks trust least. On the unadjusted series trend models win for all four companies, which reflects the survivorship ramp rather than hiring.

## 6. Limitations

- **Short history.** 26 weekly points (NVIDIA 23), 9 to 12 backtest origins, only 4 to 5 with a full 8-week outcome. Model choice rests on small differences; the one-SE rule is the guard against over-reading them, and several models are inside the band for every company.
- **The target is an estimate.** `new_roles_adjusted` divides by a survival curve estimated from 34 days of closures, capped at 3x. Weeks before about August are floors, and adjusted growth moved about 30 points between two snapshots (Task 5). Forecasts will move when the series is refreshed.
- **One low week in the averages.** The week of 23 Nov, now confirmed low with complete data, is one of four weeks in the OpenAI and Anthropic moving averages, so those forecasts are slightly low. Databricks' naive forecast follows a single week, so one more snapshot can move it a lot.
- **Flat forecasts say nothing about direction.** The OpenAI, Anthropic and Databricks forecasts are levels. They answer "how many roles a week at the recent pace", not "will hiring grow".
- **Empirical intervals are approximate.** With 9 to 12 origins each interval rests on 20 to 33 pooled errors, so the 95% bound is close to the largest observed error. Intervals do not widen smoothly with the horizon because the data cannot resolve how error grows over 8 weeks. Coverage was checked leave-one-origin-out, which reuses errors from later origins.
- **NVIDIA is frozen at 16 Nov.** Its careers site has blocked the collector with a bot-check page (HTTP 429) since 20 Nov, after read timeouts on 19 Nov, so NVIDIA is no longer collected (Task 2, section 6). Its figures stay at the 16 Nov snapshot while the others move on.
- **NVIDIA is the weakest forecast.** Its data stop at 16 Nov (above), its flows are one interval, its series holds the 2 Nov spike, its backtest errors are large (so its intervals are very wide) and its damped Holt forecast moves a lot with the data window (+50% refit from August). Treat it as provisional.
- **Anthropic's series is jumpy.** The moving average beats naive only on this refresh, and the interval is wide (80%: 0 to 91 from step 6, around a forecast of 44.4).
- **Selection among seven models on the same backtest** still gives the chosen model an optimistic error. The one-SE rule limits this but does not remove it.
- **The horizon spans the year end.** The data holds no December or January, so how postings behave over the holidays is unknown, and the forecast ignores it.
- **No seasonality, no external drivers.** Hiring is not modelled against product launches, funding or the economy.

## 7. Update, 30 November snapshot

This report was written on the 23 Nov data. `forecast.py` was rerun after `trends.py` on the 30 Nov data, with no change to the method.

| Figure | 23 Nov | 30 Nov | Why |
|---|---|---|---|
| OpenAI model / forecast | 4-week moving average / 95.8 | **naive / 52.9** | Naive moved inside the one-SE band (25.01 against 25.20); it repeats the week of 23 Nov |
| Anthropic model / forecast | naive / 40.5 | naive / 10.5 | Same model; the latest week holds 10 unique roles |
| Databricks model / forecast | 4-week moving average / 54.4 | **naive / 20.5** | Naive moved inside the band (18.01 against 18.98) |
| NVIDIA model / forecast | damped Holt / 159.1 to 186.4 | damped Holt / 170.5 to 201.1 | No new NVIDIA data; the 26-week window now starts on 1 Jun |
| Cross-check ratios | 0.91 to 1.16 | 0.29 to 1.19 | The naive forecasts repeat a low week; the flows do not show that drop |

**What this means.** Two model picks changed (OpenAI and Databricks). Both were close calls under the one-SE rule, and both now repeat the week of 23 Nov, which coincides with US Thanksgiving and is the first week to depend on the 30 Nov snapshot. The forecasts for OpenAI, Anthropic and Databricks should not be read as a fall in hiring: the snapshot flows (Task 5) show OpenAI's open stock still growing. Rerun after the next snapshots before using these numbers.

## 8. Update, 8 December snapshot

`forecast.py` was rerun after `trends.py` on the 8 Dec data (OpenAI, Anthropic, Databricks; NVIDIA still not collected). The method is unchanged; `trends.py` now judges complete weeks from each company's last good snapshot (Task 5, section 9), which changed nothing this time because no snapshot was stale.

| Figure | 30 Nov | 8 Dec | Why |
|---|---|---|---|
| OpenAI model / step-1 forecast | naive / 52.9 | **4-week moving average / 94.0** | Naive (24.55) fell outside the band (23.29) |
| Anthropic model / step-1 forecast | naive / 10.5 | **4-week moving average / 44.4** | The moving average is now the best model; naive (27.06) is outside the band (24.86) |
| Databricks model / step-1 forecast | naive / 20.5 | naive / 33.3 | Same model; the latest week is now 30 Nov |
| NVIDIA model / step-1 forecast | damped Holt / 170.5 | damped Holt / 182.1 | No new NVIDIA data; window and survival correction moved |
| Cross-check ratios | 0.29 to 1.19 | 0.73 to 1.27 | The forecasts no longer repeat the week of 23 Nov |

**What this means.** The "floor, not a level" warning from 30 Nov no longer applies as written: no forecast now repeats the week of 23 Nov. The data confirm that week was genuinely low (not a stale snapshot), and it still pulls the OpenAI and Anthropic averages down a little. The forecasts are back near the snapshot inflow.
