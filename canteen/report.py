"""Draft of the mandatory final report (sections 1-8) filled with real measured numbers.
Narrative sections the student must write are marked  >> STUDENT TO WRITE <<."""
import pandas as pd
from .config import items_frame
from .metrics import md_table
from .paths import OUT, FIG, EVIDENCE, DOCS


def build(ledger, cfg, bundle, ev):
    res, sim = ev["results"].round(2), ev["sim"].round(1)
    sub = pd.read_csv(OUT / "error_by_subset.csv").round(2)
    worst = pd.read_csv(OUT / "worst_errors.csv").head(3)
    worst = worst[["service_date", "item_id", "event_flag", "units_prepared", "units_sold", "censored",
                   "true_or_est_demand", "model_pred", "baseline_pred", "notes"]].round(1)
    it = items_frame(cfg)[["item_name", "price", "unit_cost", "salvage_value", "shortage_penalty",
                           "shelf_life_hours", "max_safe_batch"]].reset_index()
    u = ledger[ledger.usable]
    acc = (EVIDENCE / "summary.md").read_text() if (EVIDENCE / "summary.md").exists() else "(run `python -m canteen acceptance`)"
    txt = f"""# Smart Canteen Food Waste Planner - Final Report (DRAFT)

> Auto-generated numbers from model `{bundle['version']}` (data hash `{bundle['data_hash']}`).
> Sections marked **>> STUDENT TO WRITE <<** need your own words, sources and judgement.
> Re-run `python -m canteen all` after any change so these numbers stay in sync.

## 1. Cover & abstract
Project ML-05 - Smart Canteen Food Waste Planner | Team {cfg['team_id']} | Mentor {cfg['mentor']}

**Abstract (150-200 words): >> STUDENT TO WRITE <<**
(State the question, the data, the censoring-aware model, and the headline result:
P3 vs P1 total cost {sim.iloc[0].total_cost:,.0f} -> {sim.iloc[2].total_cost:,.0f} {cfg['currency']} over {ev['n_days']} holdout days.)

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
- Rows: {len(ledger)} raw, {len(u)} usable; service days: {ledger.service_date.nunique()}; items: {ledger.item_id.nunique()}.
- Stock-out (censored) share of usable rows: {100 * u.censored.mean():.1f}%.
- Schema, cleaning log: `outputs/cleaning_log.csv`; reconciliation: `outputs/reconciliation_report.md`; EDA: `outputs/eda_summary.md`.
- Figures: `outputs/figures/fig1_daily_sales_censoring.png`, `fig2_stockout_rate.png`, `fig3_weekday_profile.png`.

## 5. Design & methods
- Split: chronological; train = usable rows before {bundle['holdout_start']}; holdout = last {cfg['holdout_days']} service days.
- Baselines: seasonal naive; mean of last 4 same-weekday sales (walk-forward).
- Candidates: (a) Poisson-mean GLM treating sales as demand; (b) **censoring-aware GLM** - EM replaces each sold-out
  target by E[D | D >= sold] under a negative-binomial with item dispersion; partial pooling of event/rain/exam effects;
  (c) gradient-boosted Poisson trees on the EM-corrected targets.
- Decision rule: newsvendor - prepare the smallest q with P(D <= q) >= Cu/(Cu+Co), capped at the safe batch limit.
- Settings: {bundle['settings']}.
**Why these choices (rationale in your words): >> STUDENT TO WRITE <<**

Cost matrix:
{md_table(it)}

## 6. Results & experiments
Demand used for scoring: {ev['dsrc']}.

{md_table(res)}

Error by data subset (recommended model vs rolling baseline):
{md_table(sub)}

Three error examples (largest holdout errors):
{md_table(worst)}

Policy simulation ({ev['n_days']} days, {cfg['currency']}):
{md_table(sim)}

Figures: `fig4_holdout_forecast.png`, `fig5_policy_costs.png`. Sensitivity to the shortage penalty: `outputs/policy_sensitivity.csv`.

Acceptance tests (evidence in `outputs/acceptance_evidence/`):
{acc}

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
"""
    (OUT / "final_report_draft.md").write_text(txt)
    (DOCS / "cost_assumption_sheet.csv").write_text(items_frame(cfg).drop(columns=["item_id"]).to_csv())
