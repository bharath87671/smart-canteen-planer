"""T3: EDA and validity checks. Writes outputs/eda_summary.md and the three required figures."""
import pandas as pd
from .metrics import md_table
from .paths import OUT, ensure_dirs
from . import plots


def run_eda(ledger, cfg):
    ensure_dirs()
    plots.eda_plots(ledger, cfg)
    u = ledger[ledger.usable]
    miss = ledger[["units_prepared", "units_sold", "leftover_units", "event_flag", "rain_flag"]].isna().sum()
    desc = u.groupby("item_id")[["units_prepared", "units_sold", "leftover_units"]].agg(["mean", "std", "max"]).round(1)
    desc.columns = ["_".join(c) for c in desc.columns]
    desc = desc.reset_index()
    out = u.groupby("item_id").units_sold.apply(
        lambda s: int(((s - s.mean()).abs() > 3 * s.std()).sum())).rename("outliers_>3sd").reset_index()
    surprise = ledger[ledger.notes.str.contains("SURPRISE", na=False)]
    txt = f"""# EDA and validity summary (T3)

## Missing values
{md_table(miss.rename('missing').reset_index().rename(columns={'index': 'column'}))}

## Distribution per item (usable rows)
{md_table(desc)}

## Outliers (|x - mean| > 3 sd of units_sold)
{md_table(out)}

## Surprising demand day(s) observed
{('Rows flagged in notes: ' + str(len(surprise)) + ' on ' + ', '.join(sorted({str(d.date()) for d in surprise.service_date}))) if len(surprise) else 'None flagged in notes. Record one genuinely surprising day (team constraint).'}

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
"""
    (OUT / "eda_summary.md").write_text(txt)
