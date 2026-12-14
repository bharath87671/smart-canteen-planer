"""FR-04: simulate waste cost + lost-sales cost under three prep policies."""
import numpy as np
import pandas as pd

from .config import items_frame
from .distribution import optimal_qty
from .models import rolling_baseline
from .planner import cost_params


def simulate_policy(rows, qty, demand, cfg, penalty_mult=1.0, waste_mult=1.0):
    over, under = cost_params(cfg, penalty_mult, waste_mult)
    q = np.asarray(qty, float)
    d = np.asarray(demand, float)
    sold = np.minimum(q, d)
    left = q - sold
    short = d - sold
    res = rows[["service_date", "item_id"]].copy()
    res["prepared"], res["demand"], res["sold"] = q, d, sold
    res["waste_units"], res["short_units"] = left, short
    res["waste_cost"] = left * rows.item_id.map(over).to_numpy()
    res["lost_sales_cost"] = short * rows.item_id.map(under).to_numpy()
    res["total_cost"] = res.waste_cost + res.lost_sales_cost
    return res


def summarize(res, name):
    return {"policy": name,
            "waste_units": res.waste_units.sum(), "short_units": res.short_units.sum(),
            "waste_cost": res.waste_cost.sum(), "lost_sales_cost": res.lost_sales_cost.sum(),
            "total_cost": res.total_cost.sum(),
            "fill_rate_%": 100 * res.sold.sum() / max(res.demand.sum(), 1e-9),
            "stockout_rows_%": 100 * (res.short_units > 0).mean()}


def three_policies(ledger, hold, model, cfg, penalty_mult=1.0, waste_mult=1.0):
    """P1 manager as-recorded | P2 rolling baseline + fixed buffer | P3 model + newsvendor quantile."""
    it = items_frame(cfg)
    over, under = cost_params(cfg, penalty_mult, waste_mult)
    cap = hold.item_id.map(it.max_safe_batch)
    p1 = hold.units_prepared
    base = rolling_baseline(ledger, hold)
    p2 = np.minimum(np.ceil(base * (1 + cfg.get("baseline_buffer", 0.10))), cap)
    mu = model.predict_mu(hold)
    p3 = pd.Series([optimal_qty(m, model.phi_for(i), under[i], over[i], it.loc[i, "max_safe_batch"])[0]
                    for m, i in zip(mu, hold.item_id)], index=hold.index)
    return {"P1_manager_as_recorded": p1,
            "P2_rolling_baseline_+buffer": p2,
            "P3_model_newsvendor": p3}
