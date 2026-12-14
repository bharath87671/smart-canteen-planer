import numpy as np
import pandas as pd


def point_metrics(actual, pred):
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    err = p - a
    return {"n": int(len(a)),
            "MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "WAPE_%": float(100 * np.abs(err).sum() / max(a.sum(), 1e-9)),
            "bias": float(err.mean())}


def coverage(actual, lo, hi):
    a = np.asarray(actual, float)
    return float(np.mean((a >= np.asarray(lo)) & (a <= np.asarray(hi))))


def md_table(df, floatfmt="{:.2f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)
