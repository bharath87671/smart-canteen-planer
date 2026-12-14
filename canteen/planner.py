"""FR-03 / FR-05: safe quantity rules, per-item uncertainty, manager override. Also NFR-01..03."""
import csv
import datetime as dt
import numpy as np
import pandas as pd

from .config import items_frame
from .distribution import optimal_qty, expected_units, ppf
from .errors import CanteenError
from .paths import EVENTS, OVERRIDE_LOG, ensure_dirs


def load_events(path=EVENTS):
    if path.exists():
        e = pd.read_csv(path)
        if len(e):
            e["service_date"] = pd.to_datetime(e["service_date"])
            return e
    return pd.DataFrame(columns=["service_date", "event_name", "status"])


def event_flag_for(date, calendar):
    """planned/held -> 1 ; cancelled or absent -> 0   (so cancelling an event changes advice)."""
    d = pd.Timestamp(date)
    hit = calendar[calendar.service_date == d]
    return int(len(hit) > 0 and hit.iloc[-1]["status"] in ("planned", "held"))


def next_service_date(ledger):
    d = ledger.service_date.max() + pd.Timedelta(days=1)
    while d.dayofweek >= 5:
        d += pd.Timedelta(days=1)
    return d


def scenario_rows(cfg, date, event, rain, day_type):
    ids = [i["item_id"] for i in cfg["items"]]
    return pd.DataFrame({"service_date": pd.Timestamp(date), "item_id": ids,
                         "event_flag": int(event), "rain_flag": int(rain), "day_type": day_type})


def cost_params(cfg, penalty_mult=1.0, waste_mult=1.0):
    """Per-item overage/underage cost. penalty_mult scales the shortage penalty only;
    waste_mult scales the cost of a leftover unit (use >1 for more perishable items)."""
    it = items_frame(cfg)
    over = it["overage_cost"] * waste_mult
    under = (it["price"] - it["unit_cost"]) + it["shortage_penalty"] * penalty_mult
    return over, under


def recommend(model, cfg, date, event, rain=0, day_type="regular", penalty_mult=1.0,
              waste_mult=1.0, interval=None, overrides=None):
    if penalty_mult < 0 or waste_mult <= 0:
        raise CanteenError("penalty_mult must be >= 0 and waste_mult > 0.")
    interval = interval or cfg.get("forecast_interval", 0.8)
    lo_t, hi_t = (1 - interval) / 2, 1 - (1 - interval) / 2
    it = items_frame(cfg)
    over, under = cost_params(cfg, penalty_mult, waste_mult)
    rows = scenario_rows(cfg, date, event, rain, day_type)
    mu = model.predict_mu(rows)
    out = []
    for k, r in rows.iterrows():
        i = r.item_id
        m, phi = float(mu[k]), model.phi_for(i)
        q, capped, cr = optimal_qty(m, phi, under[i], over[i], it.loc[i, "max_safe_batch"])
        w, s = expected_units(q, m, phi)
        rec = dict(item_id=i, item_name=it.loc[i, "item_name"], forecast_mean=m,
                   lo=ppf(lo_t, m, phi), hi=ppf(hi_t, m, phi), critical_ratio=cr,
                   rec_qty=q, cap_applied=bool(capped), max_safe_batch=int(it.loc[i, "max_safe_batch"]),
                   exp_waste_units=w, exp_short_units=s,
                   exp_waste_cost=w * over[i], exp_lost_cost=s * under[i],
                   exp_total_cost=w * over[i] + s * under[i],
                   override_qty=np.nan, override_exp_total_cost=np.nan, final_qty=q)
        if overrides and i in overrides:
            oq = overrides[i][0]
            validate_override(i, oq, it)
            ow, os_ = expected_units(oq, m, phi)
            rec.update(override_qty=oq, override_exp_total_cost=ow * over[i] + os_ * under[i], final_qty=oq)
        out.append(rec)
    return pd.DataFrame(out)


def validate_override(item_id, qty, items):
    if item_id not in items.index:
        raise CanteenError(f"Unknown item '{item_id}'. Valid items: {', '.join(items.index)}")
    if qty != int(qty) or qty < 0:
        raise CanteenError(f"Override for {item_id} must be a non-negative whole number (got {qty}).")
    cap = int(items.loc[item_id, "max_safe_batch"])
    if qty > cap:
        raise CanteenError(f"Override for {item_id}={int(qty)} exceeds the safe batch limit {cap} "
                           "(NFR-01: food-safety / stock-life constraints cannot be overridden here).")


def parse_overrides(pairs, reason):
    """['veg_meals=150', ...] -> {item: (qty, reason)}"""
    res = {}
    for p in pairs or []:
        if "=" not in p:
            raise CanteenError(f"Bad override '{p}'. Use item_id=quantity, e.g. veg_meals=150")
        k, v = p.split("=", 1)
        try:
            res[k.strip()] = (int(v), reason)
        except ValueError:
            raise CanteenError(f"Override quantity must be a whole number: '{p}'")
    return res


def log_overrides(date, rec_df, overrides):
    ensure_dirs()
    new = not OVERRIDE_LOG.exists()
    with open(OVERRIDE_LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["logged_at", "service_date", "item_id", "model_qty", "override_qty", "reason",
                        "model_exp_total_cost", "override_exp_total_cost"])
        for _, r in rec_df.iterrows():
            if r.item_id in (overrides or {}):
                w.writerow([dt.datetime.now().isoformat(timespec="seconds"), pd.Timestamp(date).date(),
                            r.item_id, r.rec_qty, int(r.override_qty), overrides[r.item_id][1],
                            round(r.exp_total_cost, 2), round(r.override_exp_total_cost, 2)])
