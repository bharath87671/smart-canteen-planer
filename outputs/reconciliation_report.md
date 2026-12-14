# Inventory reconciliation report (FR-01)

Rule: `units_prepared == units_sold + leftover_units + other_disposal_units`. Rows where this fails and no disposal explains it are `unexplained_gap` and are excluded from modelling until corrected by hand. Raw records are never modified.

- Total raw rows: 360
- balanced: 329
- balanced_documented_disposal: 12
- excluded_day: 6
- unexplained_gap: 13
- Usable rows: 341
- Censored (stock-out) rows among usable: 104 (30.5%)

## Stock-out (censoring) rate by item

| item_id | usable rows | censored rows | censored % |
|---|---|---|---|
| chicken_biryani | 57 | 15 | 26.3% |
| curd_rice | 55 | 16 | 29.1% |
| fresh_juice | 58 | 18 | 31.0% |
| paneer_roll | 58 | 15 | 25.9% |
| samosa | 59 | 28 | 47.5% |
| veg_meals | 54 | 12 | 22.2% |

## Unexplained gaps

| date | item | prepared | sold | leftover | disposal | gap |
|---|---|---|---|---|---|---|
| 2026-08-03 | paneer_roll | 70 | 56 | 12 | 0 | +2 |
| 2026-08-17 | veg_meals | 157 | 143 | 12 | 0 | +2 |
| 2026-08-20 | fresh_juice | 56 | 56 | 2 | 0 | -2 |
| 2026-08-31 | veg_meals | 161 | 109 | 50 | 0 | +2 |
| 2026-09-04 | veg_meals | 141 | 112 | 27 | 0 | +2 |
| 2026-09-23 | curd_rice | 77 | 74 | 5 | 0 | -2 |
| 2026-09-25 | curd_rice | 62 | 58 | 2 | 0 | +2 |
| 2026-10-01 | curd_rice | 76 | 75 | 3 | 0 | -2 |
| 2026-10-02 | chicken_biryani | 93 | 72 | 18 | 0 | +3 |
| 2026-10-08 | chicken_biryani | 112 | 112 | 3 | 0 | -3 |
| 2026-10-13 | curd_rice | 85 | 62 | 25 | 0 | -2 |
| 2026-10-21 | veg_meals | 180 | 145 | 32 | 0 | +3 |
| 2026-10-22 | veg_meals | 154 | 134 | 17 | 0 | +3 |
