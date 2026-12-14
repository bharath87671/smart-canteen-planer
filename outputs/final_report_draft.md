# Smart Canteen Food Waste Planner - Final Report (DRAFT)

> Auto-generated numbers from model `v1.0.0-a45373e2-s2026` (data hash `a45373e2463e`).
> Sections marked **>> STUDENT TO WRITE <<** need your own words, sources and judgement.
> Re-run `python -m canteen all` after any change so these numbers stay in sync.

## 1. Cover & abstract
Project ML-05 - Smart Canteen Food Waste Planner | Team TEAM-XX | Mentor TBD

**Abstract (150-200 words): >> STUDENT TO WRITE <<**
(State the question, the data, the censoring-aware model, and the headline result:
P3 vs P1 total cost 37,890 -> 27,846 INR over 15 holdout days.)

## 2. Problem & objectives
**Local problem context, stakeholders: >> STUDENT TO WRITE <<**

Measurable outcomes: FR-01..FR-05 (see docs/requirements_traceability.md).
Scope: next-service item demand forecast and prep quantities under unit cost, shelf life and shortage penalty
assumptions. Exclusions: no automated food-safety judgements; no leftover carry-over; unmet demand assumed lost.

## 3. Literature & sources
**Minimum 3 references + dataset licence statement: >> STUDENT TO WRITE <<**
Starting points: newsvendor model (Arrow, Harris & Marschak 1951; Silver, Pyke & Peterson inventory text);
censored-demand estimation / unconstraining (e.g. Tobit models; EM for censored counts);
negative-binomial count regression (Cameron & Trivedi, *Regression Analysis of Count Data*).
Dataset: see data/DATA_SOURCE_MANIFEST.md (synthetic generator + your own spot counts).

## 4. Data & EDA
- Rows: 360 raw, 341 usable; service days: 60; items: 6.
- Stock-out (censored) share of usable rows: 30.5%.
- Schema, cleaning log: `outputs/cleaning_log.csv`; reconciliation: `outputs/reconciliation_report.md`; EDA: `outputs/eda_summary.md`.
- Figures: `outputs/figures/fig1_daily_sales_censoring.png`, `fig2_stockout_rate.png`, `fig3_weekday_profile.png`.

## 5. Design & methods
- Split: chronological; train = usable rows before 2026-10-05; holdout = last 15 service days.
- Baselines: seasonal naive; mean of last 4 same-weekday sales (walk-forward).
- Candidates: (a) Poisson-mean GLM treating sales as demand; (b) **censoring-aware GLM** - EM replaces each sold-out
  target by E[D | D >= sold] under a negative-binomial with item dispersion; partial pooling of event/rain/exam effects;
  (c) gradient-boosted Poisson trees on the EM-corrected targets.
- Decision rule: newsvendor - prepare the smallest q with P(D <= q) >= Cu/(Cu+Co), capped at the safe batch limit.
- Settings: {'alpha': 0.001, 'em_iter': 12, 'seed': 2026, 'holdout_days': 15}.
**Why these choices (rationale in your words): >> STUDENT TO WRITE <<**

Cost matrix:
| item_id | item_name | price | unit_cost | salvage_value | shortage_penalty | shelf_life_hours | max_safe_batch |
|---|---|---|---|---|---|---|---|
| veg_meals | Veg Meals | 60 | 32 | 0 | 8 | 4 | 260 |
| chicken_biryani | Chicken Biryani | 110 | 70 | 0 | 20 | 3 | 170 |
| paneer_roll | Paneer Roll | 50 | 28 | 0 | 6 | 3 | 120 |
| curd_rice | Curd Rice | 40 | 18 | 0 | 4 | 4 | 140 |
| samosa | Samosa | 15 | 6 | 1 | 2 | 6 | 240 |
| fresh_juice | Fresh Juice | 35 | 15 | 0 | 5 | 2 | 120 |

## 6. Results & experiments
Demand used for scoring: synthetic ground-truth demand.

| model | MAE | RMSE | WAPE_% | bias | MAE_uncensored_rows | bias_uncensored_rows | cover_80% |
|---|---|---|---|---|---|---|---|
| seasonal_naive | 15.47 | 21.43 | 16.84 | -5.24 | 10.97 | 3.23 | nan |
| rolling_4wk_same_weekday | 12.93 | 19.88 | 14.08 | -5.97 | 7.36 | 2.28 | nan |
| glm_naive (sales=demand) | 11.92 | 19.97 | 12.97 | -7.27 | 5.80 | 0.64 | 0.67 |
| glm_censored_em (RECOMMENDED) | 11.17 | 18.84 | 12.15 | -3.96 | 6.68 | 3.29 | 0.76 |
| hgb_on_em_targets | 11.41 | 19.22 | 12.42 | -3.80 | 6.77 | 3.77 | 0.76 |

Error by data subset (recommended model vs rolling baseline):
| subset | n | MAE_model | MAE_baseline | bias_model | bias_baseline |
|---|---|---|---|---|---|
| item_id=chicken_biryani | 14 | 13.68 | 11.82 | -11.22 | -8.04 |
| item_id=curd_rice | 14 | 5.60 | 8.36 | 1.01 | -3.50 |
| item_id=fresh_juice | 15 | 10.78 | 14.10 | -4.47 | -9.43 |
| item_id=paneer_roll | 15 | 6.49 | 7.85 | -0.23 | -1.12 |
| item_id=samosa | 15 | 18.42 | 22.97 | -9.62 | -14.60 |
| item_id=veg_meals | 13 | 11.93 | 12.00 | 1.33 | 1.92 |
| event_flag=0 | 81 | 11.04 | 12.08 | -3.64 | -4.69 |
| event_flag=1 | 5 | 13.30 | 26.70 | -9.01 | -26.70 |
| day_type=exam | 29 | 9.75 | 13.47 | -4.49 | -9.94 |
| day_type=regular | 57 | 11.89 | 12.66 | -3.68 | -3.96 |
| censored=False | 62 | 6.68 | 7.36 | 3.29 | 2.28 |
| censored=True | 24 | 22.76 | 27.33 | -22.68 | -27.29 |
| flagged_surprise_day=False | 80 | 8.70 | 11.11 | -1.14 | -3.63 |
| flagged_surprise_day=True | 6 | 44.09 | 37.21 | -41.56 | -37.21 |

Three error examples (largest holdout errors):
| service_date | item_id | event_flag | units_prepared | units_sold | censored | true_or_est_demand | model_pred | baseline_pred | notes |
|---|---|---|---|---|---|---|---|---|---|
| 2026-10-14 | chicken_biryani | 0 | 105 | 103 | True | 176.00 | 92.30 | 104.80 | SURPRISE DAY: Unannounced inter-college cricket crowd; tray dropped |
| 2026-10-14 | samosa | 0 | 141 | 141 | True | 201.00 | 117.90 | 138.20 | SURPRISE DAY: Unannounced inter-college cricket crowd |
| 2026-10-14 | fresh_juice | 0 | 58 | 58 | True | 126.00 | 53.30 | 48.80 | SURPRISE DAY: Unannounced inter-college cricket crowd |

Policy simulation (15 days, INR):
| policy | waste_units | short_units | waste_cost | lost_sales_cost | total_cost | fill_rate_% | stockout_rows_% |
|---|---|---|---|---|---|---|---|
| P1_manager_as_recorded | 885.00 | 472.00 | 25379.00 | 12511.00 | 37890.00 | 94.00 | 26.70 |
| P2_rolling_baseline_+buffer | 742.00 | 472.00 | 20529.00 | 12194.00 | 32723.00 | 94.00 | 32.60 |
| P3_model_newsvendor | 393.00 | 592.00 | 7847.00 | 19999.00 | 27846.00 | 92.50 | 43.00 |

Figures: `fig4_holdout_forecast.png`, `fig5_policy_costs.png`. Sensitivity to the shortage penalty: `outputs/policy_sensitivity.csv`.

Acceptance tests (evidence in `outputs/acceptance_evidence/`):
# Acceptance test summary

| Test | Result |
|---|---|
| AT-01 | PASS |
| AT-02 | PASS |
| AT-03 | PASS |
| FR-01 reconciliation | PASS |
| NFR-01/03 safety + corrections | PASS |


**Interpretation, metric justification, what the surprising demand day taught you: >> STUDENT TO WRITE <<**

## 7. Safety & limitations
- No food-safety automation; recommendations are capped at `max_safe_batch`; same-day shelf life, no carry-over (NFR-01).
- Savings estimates declare costs, assumptions and horizon (`outputs/savings_report.md`, NFR-02).
- Closure days are excluded through `data/manual/day_corrections.csv` (NFR-03).
- Short horizon; synthetic data unless replaced with the real log; rain must be a forecast at use time;
  interval coverage on holdout is reported, not guaranteed; one canteen only.
**Privacy / data suitability / failure discussion: >> STUDENT TO WRITE <<**

## 8. Conclusion & appendix
**Practical findings, future improvements: >> STUDENT TO WRITE <<**
Appendix: source files in `canteen/`, tests in `tests/`, screenshots of `outputs/manager_dashboard.html`, repo link.
