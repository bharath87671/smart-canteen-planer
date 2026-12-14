# Savings estimate (NFR-02)

**Time horizon:** 15 service days (holdout from 2026-10-05), meal slot `lunch`.
**Currency:** INR. **Demand used for scoring:** synthetic ground-truth demand.

## Result
| Comparison | Total cost saved over horizon |
|---|---|
| P3 model-newsvendor vs P1 manager as recorded | INR 10,044 (26.5%) |
| P3 model-newsvendor vs P2 rolling baseline + 10% buffer | INR 4,877 (14.9%) |

| policy | waste_units | short_units | waste_cost | lost_sales_cost | total_cost | fill_rate_% | stockout_rows_% |
|---|---|---|---|---|---|---|---|
| P1_manager_as_recorded | 885.00 | 472.00 | 25379.00 | 12511.00 | 37890.00 | 94.00 | 26.70 |
| P2_rolling_baseline_+buffer | 742.00 | 472.00 | 20529.00 | 12194.00 | 32723.00 | 94.00 | 32.60 |
| P3_model_newsvendor | 393.00 | 592.00 | 7847.00 | 19999.00 | 27846.00 | 92.50 | 43.00 |

## Cost definitions
- Waste cost = leftover units x (unit_cost - salvage_value). Leftovers are never carried over (NFR-01: same-day shelf life).
- Lost-sales cost = unmet units x ((price - unit_cost) + shortage_penalty).
- Total cost = waste cost + lost-sales cost. Savings are differences in total cost between policies, not revenue.

## Cost matrix used (edit `config/team_config.json`)
| item_id | item_name | price | unit_cost | salvage_value | shortage_penalty | shelf_life_hours | max_safe_batch |
|---|---|---|---|---|---|---|---|
| veg_meals | Veg Meals | 60 | 32 | 0 | 8 | 4 | 260 |
| chicken_biryani | Chicken Biryani | 110 | 70 | 0 | 20 | 3 | 170 |
| paneer_roll | Paneer Roll | 50 | 28 | 0 | 6 | 3 | 120 |
| curd_rice | Curd Rice | 40 | 18 | 0 | 4 | 4 | 140 |
| samosa | Samosa | 15 | 6 | 1 | 2 | 6 | 240 |
| fresh_juice | Fresh Juice | 35 | 15 | 0 | 5 | 2 | 120 |

## Assumptions and limits
1. Unmet demand is lost (no back-orders, no substitution to another item).
2. No carry-over of leftovers; documented disposal (tray drops etc.) is ignored in the simulation for all policies.
3. Each item is optimised independently; no shared kitchen capacity beyond `max_safe_batch`.
4. Prices and costs are constant over the horizon. Estimates over 15 days are noisy: do not extrapolate
   to a year without re-running on a longer log.
5. P1 replays what the manager actually prepared; P2/P3 are counterfactuals evaluated on the same demand.
6. Synthetic ground truth makes the comparison exact; with a real log the demand for stocked-out rows is an estimate.
