"""FR-01 inventory reconciliation, data validation and stock-out censoring flags."""
import pandas as pd
from .errors import CanteenError
from .paths import RAW_LOG, CORRECTIONS, DATA_PROC, OUT, ensure_dirs

REQUIRED = ["service_date", "meal_slot", "item_id", "units_prepared", "units_sold",
            "leftover_units", "price_band", "event_flag", "day_type"]
OPTIONAL_DEFAULTS = {"other_disposal_units": 0, "rain_flag": 0, "sold_out_time": "", "notes": ""}


def load_raw(path=RAW_LOG):
    if not path.exists():
        raise CanteenError(f"Raw log not found: {path}. Run `python -m canteen generate-data` "
                           "or place the canteen's manual log there.")
    df = pd.read_csv(path)
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        raise CanteenError(f"Raw log is missing required columns: {miss}")
    for c, v in OPTIONAL_DEFAULTS.items():
        if c not in df.columns:
            df[c] = v
    df["service_date"] = pd.to_datetime(df["service_date"], errors="coerce")
    if df["service_date"].isna().any():
        raise CanteenError("Some service_date values could not be parsed (use YYYY-MM-DD).")
    for c in ["units_prepared", "units_sold", "leftover_units", "other_disposal_units",
              "event_flag", "rain_flag"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["sold_out_time"] = df["sold_out_time"].fillna("").astype(str)
    df["notes"] = df["notes"].fillna("").astype(str)
    return df


def load_corrections(path=CORRECTIONS):
    if path.exists():
        c = pd.read_csv(path)
        if len(c):
            c["service_date"] = pd.to_datetime(c["service_date"])
            return c
    return pd.DataFrame(columns=["service_date", "action", "reason"])


def reconcile(raw, corrections=None, tolerance=0):
    """Return ledger with recon_gap, recon_status, usable, censored, plus a cleaning log."""
    corrections = load_corrections() if corrections is None else corrections
    df = raw.copy()
    log = []

    # basic validity
    bad_missing = df[REQUIRED[3:6] + ["event_flag"]].isna().any(axis=1)
    for _, r in df[bad_missing].iterrows():
        log.append((r.service_date.date(), r.item_id, "missing_value", "row excluded"))
    neg = (df[["units_prepared", "units_sold", "leftover_units", "other_disposal_units"]] < 0).any(axis=1)
    for _, r in df[neg].iterrows():
        log.append((r.service_date.date(), r.item_id, "negative_value", "row excluded"))
    dup = df.duplicated(["service_date", "meal_slot", "item_id"], keep="first")
    for _, r in df[dup].iterrows():
        log.append((r.service_date.date(), r.item_id, "duplicate_row", "later duplicate dropped"))
    df = df[~dup].copy()

    df["other_disposal_units"] = df["other_disposal_units"].fillna(0)
    df["recon_gap"] = (df["units_prepared"] - df["units_sold"] - df["leftover_units"]
                       - df["other_disposal_units"])

    manual_days = set(corrections.loc[corrections["action"].astype(str).str.startswith("exclude"),
                                      "service_date"]) if len(corrections) else set()
    day_prep = df.groupby("service_date")["units_prepared"].transform("sum")
    is_closed = df["service_date"].isin(manual_days) | (day_prep == 0)

    status = pd.Series("balanced", index=df.index)
    status[df["other_disposal_units"] > 0] = "balanced_documented_disposal"
    status[df["recon_gap"].abs() > tolerance] = "unexplained_gap"
    status[df["units_prepared"] == 0] = "not_prepared"
    status[is_closed] = "excluded_day"
    status[bad_missing.reindex(df.index, fill_value=False) | neg.reindex(df.index, fill_value=False)] = "invalid_row"
    df["recon_status"] = status
    df["usable"] = df["recon_status"].isin(["balanced", "balanced_documented_disposal"])

    for _, r in df[df.recon_status == "unexplained_gap"].iterrows():
        log.append((r.service_date.date(), r.item_id, f"unexplained_gap({int(r.recon_gap):+d})",
                    "excluded from training/evaluation; needs manual check"))
    for d in sorted(set(df.loc[is_closed, "service_date"])):
        why = corrections.loc[corrections.service_date == d, "reason"]
        log.append((d.date(), "ALL", "closure/manual exclusion",
                    f"day excluded ({why.iloc[0] if len(why) else 'zero prep all items'})"))

    # --- censoring: stock-out hides true demand ---
    df["available"] = df["units_prepared"] - df["other_disposal_units"]
    df["censored"] = df["usable"] & (df["leftover_units"] == 0)
    df["censor_reason"] = ""
    df.loc[df.censored, "censor_reason"] = "sold_out_no_leftover"
    has_time = df["sold_out_time"].str.len() > 0
    df.loc[df.censored & has_time, "censor_reason"] = "sold_out_time_logged"
    incons = df["usable"] & has_time & (df["leftover_units"] > 0)
    for _, r in df[incons].iterrows():
        log.append((r.service_date.date(), r.item_id, "sold_out_time_but_leftover>0",
                    "kept; flagged for manual review"))
    df["day_of_week"] = df["service_date"].dt.dayofweek
    cleaning = pd.DataFrame(log, columns=["service_date", "item_id", "issue", "action"])
    return df.sort_values(["service_date", "item_id"]).reset_index(drop=True), cleaning


def save_ledger(ledger, cleaning):
    ensure_dirs()
    ledger.to_csv(DATA_PROC / "reconciled_ledger.csv", index=False)
    cleaning.to_csv(OUT / "cleaning_log.csv", index=False)
    s = ledger["recon_status"].value_counts().to_dict()
    usable = ledger[ledger.usable]
    lines = [
        "# Inventory reconciliation report (FR-01)",
        "",
        "Rule: `units_prepared == units_sold + leftover_units + other_disposal_units`. "
        "Rows where this fails and no disposal explains it are `unexplained_gap` and are "
        "excluded from modelling until corrected by hand. Raw records are never modified.",
        "",
        f"- Total raw rows: {len(ledger)}",
        *[f"- {k}: {v}" for k, v in sorted(s.items())],
        f"- Usable rows: {len(usable)}",
        f"- Censored (stock-out) rows among usable: {int(usable.censored.sum())} "
        f"({100 * usable.censored.mean():.1f}%)",
        "",
        "## Stock-out (censoring) rate by item",
        "",
        "| item_id | usable rows | censored rows | censored % |",
        "|---|---|---|---|",
    ]
    for iid, g in usable.groupby("item_id"):
        lines.append(f"| {iid} | {len(g)} | {int(g.censored.sum())} | {100 * g.censored.mean():.1f}% |")
    lines += ["", "## Unexplained gaps", ""]
    gaps = ledger[ledger.recon_status == "unexplained_gap"]
    if len(gaps):
        lines += ["| date | item | prepared | sold | leftover | disposal | gap |", "|---|---|---|---|---|---|---|"]
        for _, r in gaps.iterrows():
            lines.append(f"| {r.service_date.date()} | {r.item_id} | {int(r.units_prepared)} | {int(r.units_sold)} | "
                         f"{int(r.leftover_units)} | {int(r.other_disposal_units)} | {int(r.recon_gap):+d} |")
    else:
        lines.append("None.")
    (OUT / "reconciliation_report.md").write_text("\n".join(lines) + "\n")
