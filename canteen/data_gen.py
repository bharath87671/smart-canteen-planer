"""Transparent synthetic canteen log generator.

Produces a *raw* manual-log style CSV (with realistic problems: sell-outs that hide true demand,
a closure day, documented disposal, injected leftover entry errors, one surprise demand day)
plus a separate synthetic_truth.csv that is used ONLY for evaluation, never for training.
Replace data/raw/canteen_log_raw.csv with the canteen's approved manual log for real work.
"""
import numpy as np
import pandas as pd
from .config import load_config, items_frame
from .paths import RAW_LOG, TRUTH, EVENTS, CORRECTIONS, DATA_RAW, ensure_dirs

DOW_FACTOR = {0: 1.00, 1: 1.00, 2: 1.05, 3: 1.00, 4: 0.85}


def _band(price):
    return "low" if price < 25 else ("mid" if price < 70 else "high")


def generate(cfg=None, seed=None):
    ensure_dirs()
    cfg = cfg or load_config()
    rng = np.random.default_rng(seed if seed is not None else cfg["seed"])
    items = items_frame(cfg)
    start = pd.Timestamp(cfg["start_date"])
    n_weeks = cfg["n_weeks"]
    exam_weeks = set(cfg.get("exam_weeks", []))
    days = [start + pd.Timedelta(days=7 * w + d) for w in range(n_weeks) for d in range(5)]

    def day_at(week, dow):
        return start + pd.Timedelta(days=7 * week + dow)

    # --- calendar of notable days (deterministic so the story is reproducible) ---
    events = {
        day_at(2, 3): ("Tech Fest", "held"),
        day_at(4, 2): ("Inter-dept Quiz", "cancelled"),
        day_at(7, 2): ("Cultural Day", "held"),
        day_at(9, 3): ("Alumni Meet", "held"),
        day_at(11, 0): ("Sports Day", "cancelled"),
        day_at(n_weeks, 0): ("Placement Drive", "planned"),   # next service day
    }
    half_day = {day_at(3, 4)}
    closure = {day_at(5, 1): "Closed - water supply failure"}
    surprise = {day_at(10, 2): ("Unannounced inter-college cricket crowd",
                               {"chicken_biryani": 2.0, "fresh_juice": 2.2, "samosa": 1.9})}

    rows, truth = [], []
    for d in days:
        wk = (d - start).days // 7
        dow = d.dayofweek
        ev = 1 if events.get(d, (None, None))[1] == "held" else 0
        rain = int(rng.random() < 0.22)
        dtype = "exam" if wk in exam_weeks else ("half_day" if d in half_day else "regular")
        is_closed = d in closure
        for iid, it in items.iterrows():
            mu = it["base_demand"] * DOW_FACTOR[dow] * (1 + 0.004 * wk)
            mu *= 1 + it["event_lift"] * ev
            mu *= 1 + it["rain_lift"] * rain
            mu *= 1 + (it["exam_lift"] if dtype == "exam" else 0.0)
            if dtype == "half_day":
                mu *= 0.6
            note = ""
            if d in surprise:
                mu *= surprise[d][1].get(iid, 1.0)
                if iid in surprise[d][1]:
                    note = "SURPRISE DAY: " + surprise[d][0]
            phi = it["dispersion"]
            demand = int(rng.negative_binomial(mu / (phi - 1), 1 / phi))

            if is_closed:
                rows.append(dict(service_date=d.date(), meal_slot=cfg["meal_slot"], item_id=iid,
                                 units_prepared=0, units_sold=0, leftover_units=0,
                                 other_disposal_units=0, price_band=_band(it["price"]),
                                 event_flag=ev, day_type=dtype, rain_flag=rain,
                                 sold_out_time="", notes=closure[d], data_source="synthetic"))
                truth.append(dict(service_date=d.date(), item_id=iid, true_demand=np.nan,
                                  true_leftover=0, injected_entry_error=0))
                continue

            # Manager's historic prep rule: weekday-aware but NOT event/rain/exam aware.
            base_prep = it["base_demand"] * DOW_FACTOR[dow] * (1 + 0.004 * wk)
            prep = int(round(base_prep * (1.12 + rng.normal(0, 0.06))))
            prep = int(min(max(prep, 1), it["max_safe_batch"]))
            disposal = 0
            dnote = ""
            if rng.random() < 0.04:
                disposal = int(rng.integers(1, 5))
                dnote = rng.choice(["tray dropped", "staff meal", "quality reject"])
            avail = prep - disposal
            sold = min(avail, demand)
            leftover = avail - sold
            sold_out_time = ""
            if leftover == 0 and demand > avail and rng.random() < 0.85:
                minutes = int(30 + 105 * (avail / max(demand, 1)))
                sold_out_time = f"{12 + minutes // 60:02d}:{minutes % 60:02d}"
            rec_left, err = leftover, 0
            if rng.random() < 0.025:
                shift = int(rng.choice([-3, -2, 2, 3]))
                if leftover + shift >= 0 and shift != 0:
                    rec_left, err = leftover + shift, 1
            notes = "; ".join([x for x in (note, dnote) if x])
            rows.append(dict(service_date=d.date(), meal_slot=cfg["meal_slot"], item_id=iid,
                             units_prepared=prep, units_sold=sold, leftover_units=rec_left,
                             other_disposal_units=disposal, price_band=_band(it["price"]),
                             event_flag=ev, day_type=dtype, rain_flag=rain,
                             sold_out_time=sold_out_time, notes=notes, data_source="synthetic"))
            truth.append(dict(service_date=d.date(), item_id=iid, true_demand=demand,
                              true_leftover=leftover, injected_entry_error=err))

    pd.DataFrame(rows).to_csv(RAW_LOG, index=False)
    pd.DataFrame(truth).to_csv(TRUTH, index=False)
    pd.DataFrame([dict(service_date=k.date(), event_name=v[0], status=v[1])
                  for k, v in sorted(events.items())]).to_csv(EVENTS, index=False)
    pd.DataFrame([dict(service_date=k.date(), action="exclude_closure", reason=v)
                  for k, v in closure.items()]).to_csv(CORRECTIONS, index=False)
    pd.DataFrame(columns=["service_date", "item_id", "observed_units_sold_at_close",
                          "observed_leftover", "observer", "notes"]
                 ).to_csv(DATA_RAW / "observed_spot_counts_TEMPLATE.csv", index=False)
    return len(rows)
