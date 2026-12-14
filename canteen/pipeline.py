"""Data preparation, split, training, model registry, evaluation (FR-02/03/04/05 evidence)."""
import datetime as dt
import hashlib
import json
import joblib
import numpy as np
import pandas as pd

from . import __version__
from .config import load_config, items_frame
from .distribution import cond_mean_geq, ppf
from .errors import CanteenError
from .ledger import load_raw, reconcile, save_ledger
from .metrics import point_metrics, coverage, md_table
from .models import (CensoredDemandModel, BoostedDemandModel, rolling_baseline, seasonal_naive)
from .paths import (RAW_LOG, TRUTH, MODELS, OUT, DATA_PROC, EXPERIMENT_LOG, ensure_dirs)
from .simulate import simulate_policy, summarize, three_policies


def data_hash(path=RAW_LOG):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def prepare(save=True):
    ensure_dirs()
    ledger, cleaning = reconcile(load_raw())
    if save:
        save_ledger(ledger, cleaning)
    return ledger, cleaning


def split(ledger, holdout_days):
    days = sorted(ledger.loc[ledger.recon_status != "excluded_day", "service_date"].unique())
    if len(days) <= holdout_days + 10:
        raise CanteenError(f"Not enough service days ({len(days)}) for a {holdout_days}-day holdout.")
    hstart = pd.Timestamp(days[-holdout_days])
    train = ledger[ledger.usable & (ledger.service_date < hstart)].copy()
    hold = ledger[ledger.usable & (ledger.service_date >= hstart)].copy()
    return train, hold, hstart


def train(ledger, cfg, save=True):
    ensure_dirs()
    items = [i["item_id"] for i in cfg["items"]]
    tr, hold, hstart = split(ledger, cfg["holdout_days"])
    glm = CensoredDemandModel(items, censor_aware=True).fit(tr)
    naive = CensoredDemandModel(items, censor_aware=False).fit(tr)
    hgb = BoostedDemandModel(items, seed=cfg["seed"]).fit(tr, glm.y_adj_, glm.phi_)
    dh = data_hash()
    version = f"v{__version__}-{dh[:8]}-s{cfg['seed']}"
    bundle = dict(version=version, glm=glm, naive=naive, hgb=hgb, data_hash=dh,
                  holdout_start=str(hstart.date()), train_rows=len(tr),
                  trained_at=dt.datetime.now().isoformat(timespec="seconds"),
                  settings=dict(alpha=glm.alpha, em_iter=glm.n_iter, seed=cfg["seed"],
                                holdout_days=cfg["holdout_days"]))
    if save:
        path = MODELS / f"demand_model_{version}.joblib"
        joblib.dump(bundle, path)
        (MODELS / "latest.json").write_text(json.dumps(
            dict(version=version, path=path.name, data_hash=dh, holdout_start=bundle["holdout_start"],
                 train_rows=len(tr), trained_at=bundle["trained_at"], settings=bundle["settings"]), indent=2))
        log_experiment("train", bundle["settings"], {"train_rows": len(tr),
                       "censored_train_rows": int(tr.censored.sum()),
                       "phi": {k: round(v, 3) for k, v in glm.phi_.items()}}, version, dh)
    return bundle


def load_bundle():
    p = MODELS / "latest.json"
    if not p.exists():
        raise CanteenError("No trained model found. Run `python -m canteen train` first.")
    meta = json.loads(p.read_text())
    f = MODELS / meta["path"]
    if not f.exists():
        raise CanteenError(f"Model file {f.name} is missing. Re-run `python -m canteen train`.")
    return joblib.load(f)


def log_experiment(kind, settings, metrics, version, dh):
    ensure_dirs()
    with open(EXPERIMENT_LOG, "a") as f:
        f.write(json.dumps(dict(ts=dt.datetime.now().isoformat(timespec="seconds"), kind=kind,
                                model_version=version, data_hash=dh, settings=settings,
                                metrics=metrics), default=float) + "\n")


def eval_demand(hold, model):
    """Demand used for scoring/simulation.
    Synthetic data: the hidden true demand (evaluation only). Real data: sold for uncensored rows,
    E[D | D >= sold] for censored rows (an ESTIMATE -- declared in every report)."""
    if TRUTH.exists():
        t = pd.read_csv(TRUTH, parse_dates=["service_date"])[["service_date", "item_id", "true_demand"]]
        m = hold[["service_date", "item_id"]].merge(t, how="left", on=["service_date", "item_id"])
        if m.true_demand.notna().all():
            return pd.Series(m.true_demand.to_numpy(), index=hold.index), "synthetic ground-truth demand"
    mu = model.predict_mu(hold)
    d = hold.units_sold.astype(float).copy()
    for k in hold.index[hold.censored]:
        d[k] = cond_mean_geq(hold.units_sold[k], mu[k], model.phi_for(hold.item_id[k]))
    return d, "observed sales; censored rows replaced by model-estimated E[D | D >= sold]"


def evaluate(ledger, cfg, bundle, make_plots=True):
    ensure_dirs()
    tr, hold, hstart = split(ledger, cfg["holdout_days"])
    glm, naive, hgb = bundle["glm"], bundle["naive"], bundle["hgb"]
    D, dsrc = eval_demand(hold, glm)
    lo_t = (1 - cfg["forecast_interval"]) / 2
    hi_t = 1 - lo_t

    preds = {"seasonal_naive": seasonal_naive(ledger, hold),
             "rolling_4wk_same_weekday": rolling_baseline(ledger, hold),
             "glm_naive (sales=demand)": naive.predict_mu(hold),
             "glm_censored_em (RECOMMENDED)": glm.predict_mu(hold),
             "hgb_on_em_targets": hgb.predict_mu(hold)}
    mods = {"glm_naive (sales=demand)": naive, "glm_censored_em (RECOMMENDED)": glm,
            "hgb_on_em_targets": hgb}
    unc = ~hold.censored.to_numpy()
    rows = []
    for name, p in preds.items():
        m_all = point_metrics(D, p)
        m_unc = point_metrics(hold.units_sold[unc], p[unc])
        row = {"model": name, "MAE": m_all["MAE"], "RMSE": m_all["RMSE"], "WAPE_%": m_all["WAPE_%"],
               "bias": m_all["bias"], "MAE_uncensored_rows": m_unc["MAE"], "bias_uncensored_rows": m_unc["bias"]}
        if name in mods:
            lo = [ppf(lo_t, m, mods[name].phi_for(i)) for m, i in zip(p, hold.item_id)]
            hi = [ppf(hi_t, m, mods[name].phi_for(i)) for m, i in zip(p, hold.item_id)]
            row[f"cover_{int(cfg['forecast_interval'] * 100)}%"] = coverage(D, lo, hi)
        rows.append(row)
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "results_table.csv", index=False)

    # error analysis by data subset (recommended model vs rolling baseline)
    rec = glm.predict_mu(hold)
    base = preds["rolling_4wk_same_weekday"]
    hold["flagged_surprise_day"] = hold.groupby("service_date").notes.transform(
        lambda s: bool(s.str.contains("SURPRISE", na=False).any()))
    sub = []
    for col in ["item_id", "event_flag", "day_type", "censored", "flagged_surprise_day"]:
        for v, idx in hold.groupby(col).groups.items():
            ix = hold.index.get_indexer(idx)
            a = D.iloc[ix]
            sub.append({"subset": f"{col}={v}", "n": len(idx),
                        "MAE_model": float(np.abs(rec.iloc[ix] - a).mean()),
                        "MAE_baseline": float(np.abs(base.iloc[ix] - a).mean()),
                        "bias_model": float((rec.iloc[ix] - a).mean()),
                        "bias_baseline": float((base.iloc[ix] - a).mean())})
    pd.DataFrame(sub).to_csv(OUT / "error_by_subset.csv", index=False)

    err = hold[["service_date", "item_id", "event_flag", "day_type", "units_prepared",
                "units_sold", "censored", "notes"]].copy()
    err["true_or_est_demand"], err["model_pred"], err["baseline_pred"] = D, rec, base
    err["abs_err_model"] = (err.model_pred - err.true_or_est_demand).abs()
    err.sort_values("abs_err_model", ascending=False).head(10).to_csv(OUT / "worst_errors.csv", index=False)

    # FR-04 policy simulation (+ sensitivity to shortage penalty, CP-5)
    sim_rows, detail = [], {}
    pol = three_policies(ledger, hold, glm, cfg)
    for name, q in pol.items():
        r = simulate_policy(hold, q, D, cfg)
        detail[name] = r
        sim_rows.append(summarize(r, name))
    sim = pd.DataFrame(sim_rows)
    sim.to_csv(OUT / "policy_simulation.csv", index=False)
    sens = []
    for pm in (0.5, 1, 2, 3):
        for name, q in three_policies(ledger, hold, glm, cfg, penalty_mult=pm).items():
            s = summarize(simulate_policy(hold, q, D, cfg, penalty_mult=pm), name)
            s["penalty_mult"] = pm
            s["total_prepared"] = float(np.sum(q))
            sens.append(s)
    pd.DataFrame(sens).to_csv(OUT / "policy_sensitivity.csv", index=False)

    n_days = hold.service_date.nunique()
    write_savings_report(cfg, sim, n_days, dsrc, hstart, hold)
    log_experiment("evaluate", bundle["settings"],
                   {"holdout_days": n_days, "demand_source": dsrc,
                    "results": results.round(3).to_dict("records"),
                    "policies": sim.round(1).to_dict("records")},
                   bundle["version"], bundle["data_hash"])
    if make_plots:
        from . import plots
        plots.holdout_plot(hold, D, rec, glm, base, cfg)
        plots.policy_plot(sim)
    return dict(results=results, sim=sim, detail=detail, hold=hold, D=D, dsrc=dsrc,
                preds=preds, sens=pd.DataFrame(sens), n_days=n_days)


def write_savings_report(cfg, sim, n_days, dsrc, hstart, hold):
    cur = cfg["currency"]
    p1 = sim[sim.policy.str.startswith("P1")].iloc[0]
    p2 = sim[sim.policy.str.startswith("P2")].iloc[0]
    p3 = sim[sim.policy.str.startswith("P3")].iloc[0]
    items = items_frame(cfg)[["item_name", "price", "unit_cost", "salvage_value", "shortage_penalty",
                              "shelf_life_hours", "max_safe_batch"]].reset_index()
    def sav(a, b):
        return f"{cur} {a.total_cost - b.total_cost:,.0f} ({100 * (a.total_cost - b.total_cost) / a.total_cost:.1f}%)"
    txt = f"""# Savings estimate (NFR-02)

**Time horizon:** {n_days} service days (holdout from {hstart.date()}), meal slot `{cfg['meal_slot']}`.
**Currency:** {cur}. **Demand used for scoring:** {dsrc}.

## Result
| Comparison | Total cost saved over horizon |
|---|---|
| P3 model-newsvendor vs P1 manager as recorded | {sav(p1, p3)} |
| P3 model-newsvendor vs P2 rolling baseline + {int(100 * cfg['baseline_buffer'])}% buffer | {sav(p2, p3)} |

{md_table(sim.round(1))}

## Cost definitions
- Waste cost = leftover units x (unit_cost - salvage_value). Leftovers are never carried over (NFR-01: same-day shelf life).
- Lost-sales cost = unmet units x ((price - unit_cost) + shortage_penalty).
- Total cost = waste cost + lost-sales cost. Savings are differences in total cost between policies, not revenue.

## Cost matrix used (edit `config/team_config.json`)
{md_table(items)}

## Assumptions and limits
1. Unmet demand is lost (no back-orders, no substitution to another item).
2. No carry-over of leftovers; documented disposal (tray drops etc.) is ignored in the simulation for all policies.
3. Each item is optimised independently; no shared kitchen capacity beyond `max_safe_batch`.
4. Prices and costs are constant over the horizon. Estimates over {n_days} days are noisy: do not extrapolate
   to a year without re-running on a longer log.
5. P1 replays what the manager actually prepared; P2/P3 are counterfactuals evaluated on the same demand.
6. Synthetic ground truth makes the comparison exact; with a real log the demand for stocked-out rows is an estimate.
"""
    (OUT / "savings_report.md").write_text(txt)
