# EDA and validity summary (T3)

## Missing values
| column | missing |
|---|---|
| units_prepared | 0 |
| units_sold | 0 |
| leftover_units | 0 |
| event_flag | 0 |
| rain_flag | 0 |

## Distribution per item (usable rows)
| item_id | units_prepared_mean | units_prepared_std | units_prepared_max | units_sold_mean | units_sold_std | units_sold_max | leftover_units_mean | leftover_units_std | leftover_units_max |
|---|---|---|---|---|---|---|---|---|---|
| chicken_biryani | 100.10 | 8.50 | 119 | 89.10 | 13.00 | 115 | 10.90 | 11.70 | 46 |
| curd_rice | 77.50 | 7.30 | 92 | 67.20 | 10.40 | 85 | 10.30 | 10.80 | 39 |
| fresh_juice | 55.60 | 5.10 | 65 | 45.90 | 10.60 | 64 | 9.70 | 9.70 | 35 |
| paneer_roll | 67.40 | 5.50 | 79 | 58.80 | 9.40 | 72 | 8.60 | 7.60 | 32 |
| samosa | 122.20 | 12.30 | 146 | 113.60 | 16.30 | 146 | 8.50 | 11.10 | 40 |
| veg_meals | 156.10 | 13.30 | 187 | 139.00 | 17.80 | 169 | 17.10 | 14.90 | 72 |

## Outliers (|x - mean| > 3 sd of units_sold)
| item_id | outliers_>3sd |
|---|---|
| chicken_biryani | 0 |
| curd_rice | 1 |
| fresh_juice | 0 |
| paneer_roll | 1 |
| samosa | 1 |
| veg_meals | 1 |

## Surprising demand day(s) observed
Rows flagged in notes: 3 on 2026-10-14

## Time ordering
All splits are chronological: the model trains on dates strictly before the holdout start. No random shuffling.

## Leakage risks and how they are handled
- `units_sold`, `leftover_units`, `sold_out_time` of the target day are only used as the training TARGET / censoring flag, never as features.
- Features (weekday, event_flag, day_type, rain_flag, item) must be known before service. `rain_flag` is the observed weather in history; at prediction time it must be the FORECAST. Replace with a forecast column if available.
- Event cancellations are applied through `data/manual/event_calendar.csv` so advice reacts to the latest plan.
- Hidden true demand (`data/raw/synthetic_truth.csv`) is read only by evaluation code, never by training.

## Censoring
Rows with `leftover_units == 0` are right-censored: observed sales are a LOWER BOUND on demand. See Figure 1 and Figure 2.

## Figures
- outputs/figures/fig1_daily_sales_censoring.png
- outputs/figures/fig2_stockout_rate.png
- outputs/figures/fig3_weekday_profile.png
