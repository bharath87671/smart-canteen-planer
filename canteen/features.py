"""Features known BEFORE the service starts (no leakage: never uses sold/leftover of the target day)."""
import numpy as np
import pandas as pd

DEV_SCALE = 0.05


def build_X(df, item_ids):
    d = pd.to_datetime(df["service_date"])
    dow = d.dt.dayofweek.to_numpy()
    ev = df["event_flag"].astype(float).to_numpy()
    rain = df["rain_flag"].astype(float).to_numpy()
    exam = (df["day_type"] == "exam").astype(float).to_numpy()
    cols = {}
    for k in range(1, 5):                      # Monday is the reference weekday
        cols[f"dow_{k}"] = (dow == k).astype(float)
    cols["half_day"] = (df["day_type"] == "half_day").astype(float).to_numpy()
    # Shared (pooled) effects: well-estimated from all items together.
    cols["event"], cols["rain"], cols["exam"] = ev, rain, exam
    for i in item_ids:
        m = (df["item_id"] == i).astype(float).to_numpy()
        cols[f"item_{i}"] = m
        # Item-specific DEVIATIONS from the pooled effect. Scaled down so the ridge penalty
        # shrinks them toward zero (partial pooling) -- few event days per item otherwise
        # give noisy, even wrong-signed, item effects.
        cols[f"{i}:event"] = DEV_SCALE * m * ev
        cols[f"{i}:rain"] = DEV_SCALE * m * rain
        cols[f"{i}:exam"] = DEV_SCALE * m * exam
    return pd.DataFrame(cols, index=df.index)


def build_tree_X(df, item_ids):
    idx = {i: k for k, i in enumerate(item_ids)}
    d = pd.to_datetime(df["service_date"])
    return np.column_stack([
        df["item_id"].map(idx).to_numpy(float),
        d.dt.dayofweek.to_numpy(float),
        df["event_flag"].astype(float).to_numpy(),
        df["rain_flag"].astype(float).to_numpy(),
        (df["day_type"] == "exam").astype(float).to_numpy(),
        (df["day_type"] == "half_day").astype(float).to_numpy(),
    ])
