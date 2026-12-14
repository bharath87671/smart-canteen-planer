"""AT-01..AT-03 plus supporting checks (FR-01, NFR-01, NFR-03). Each returns (passed, evidence_text)."""
import datetime as dt
import numpy as np
import pandas as pd

from .config import items_frame
from .errors import CanteenError
from .metrics import md_table
from .paths import EVIDENCE, TRUTH, ensure_dirs
from .pipeline import split
from .planner import (recommend, load_events, event_flag_for, next_service_date, validate_override)

HDR = "Generated {ts}\nModel version: {ver}   Data hash: {dh}\n" + "=" * 78 + "\n"


def _hdr(bundle):
    return HDR.format(ts=dt.datetime.now().isoformat(timespec="seconds"),
                      ver=bundle["version"], dh=bundle["data_hash"])


def at01(ledger, cfg, bundle):
    """A best-selling item sells out early -> model must not treat observed sales as demand."""
    tr, _, _ = split(ledger, cfg["holdout_days"])
    glm, naive = bundle["glm"], bundle["naive"]
    cens = tr[tr.censored]
    best = tr.groupby("item_id").units_sold.mean().sort_values(ascending=False)
    item = next(i for i in best.index if (cens.item_id == i).sum() >= 3)
    c = cens[cens.item_id == item].copy()
    c["demand_est_censor_aware"] = glm.y_adj_.loc[c.index]
    c["model_mean_censor_aware"] = glm.predict_mu(c)
    c["model_mean_naive"] = naive.predict_mu(c)
    truth_note = ""
    ok_truth = True
    if TRUTH.exists():
        t = pd.read_csv(TRUTH, parse_dates=["service_date"])
        c = c.merge(t[["service_date", "item_id", "true_demand"]], on=["service_date", "item_id"], how="left")
        b_aware = float((c.demand_est_censor_aware - c.true_demand).mean())
        b_naive = float((c.units_sold - c.true_demand).mean())
        ok_truth = abs(b_aware) < abs(b_naive)
        truth_note = (f"Synthetic ground truth (evaluation only): mean error vs true demand on these rows -> "
                      f"'sales = demand' {b_naive:+.1f}, censor-aware estimate {b_aware:+.1f}  "
                      f"[{'PASS' if ok_truth else 'FAIL'}: censor-aware bias is smaller]\n")
    all_flagged = bool(tr[tr.item_id == item].eval("leftover_units == 0").eq(tr[tr.item_id == item].censored).all())
    uplift = (c.demand_est_censor_aware - c.units_sold)
    ok_lb = bool((uplift >= -1e-9).all() and uplift.mean() > 0)
    date = next_service_date(ledger)
    rc = recommend(glm, cfg, date, 0).set_index("item_id").loc[item]
    rn = recommend(naive, cfg, date, 0).set_index("item_id").loc[item]
    ok_rec = rc.rec_qty >= rn.rec_qty
    cols = ["service_date", "units_prepared", "units_sold", "sold_out_time", "demand_est_censor_aware",
            "model_mean_naive", "model_mean_censor_aware"]
    show = c[cols].copy()
    show["service_date"] = show.service_date.dt.date
    show = show.head(8)
    passed = all_flagged and ok_lb and ok_rec and ok_truth
    txt = _hdr(bundle) + f"""AT-01  A best-selling item sells out early
Item under test (highest mean sales with >=3 stock-outs in training): {item}
Stock-out rows for this item in training: {len(c)} of {int((tr.item_id == item).sum())}

Evidence table (first 8 stock-out days):
{md_table(show, '{:.1f}')}

Check 1 - every row with leftover=0 is flagged censored: {all_flagged}
Check 2 - censor-aware demand estimate >= observed sales on all sold-out rows, mean uplift {uplift.mean():+.1f} units: {ok_lb}
{truth_note}Check 3 - next-service advice ({date.date()}, no event, regular day) for {item}:
    naive 'sales = demand' model -> prepare {int(rn.rec_qty)} (mean {rn.forecast_mean:.1f})
    censoring-aware model        -> prepare {int(rc.rec_qty)} (mean {rc.forecast_mean:.1f}, {int(round(100*cfg['forecast_interval']))}% interval {int(rc.lo)}-{int(rc.hi)})
    censor-aware >= naive: {ok_rec}

RESULT: {'PASS' if passed else 'FAIL'}
"""
    return passed, txt


def at02(ledger, cfg, bundle):
    """One planned event is cancelled -> advice responds to the changed event feature."""
    glm = bundle["glm"]
    cal = load_events()
    date = next_service_date(ledger)
    if event_flag_for(date, cal) == 0:
        planned = cal[(cal.service_date > ledger.service_date.max()) & (cal.status == "planned")]
        if not len(planned):
            raise CanteenError("AT-02 needs a planned event after the last logged day in data/manual/event_calendar.csv")
        date = planned.service_date.min()
    ev_name = cal[cal.service_date == date].event_name.iloc[0]
    cancelled = cal.copy()
    cancelled.loc[cancelled.service_date == date, "status"] = "cancelled"
    f_plan, f_canc = event_flag_for(date, cal), event_flag_for(date, cancelled)
    a = recommend(glm, cfg, date, f_plan).set_index("item_id")
    b = recommend(glm, cfg, date, f_canc).set_index("item_id")
    cmp_ = pd.DataFrame({"item_id": a.index, "mean_with_event": a.forecast_mean.values,
                         "mean_cancelled": b.forecast_mean.values,
                         "qty_with_event": a.rec_qty.values, "qty_cancelled": b.rec_qty.values})
    cmp_["qty_change"] = cmp_.qty_cancelled - cmp_.qty_with_event
    ok = (f_plan == 1 and f_canc == 0 and cmp_.qty_cancelled.sum() < cmp_.qty_with_event.sum()
          and (cmp_.qty_change < 0).any() and (cmp_.qty_change <= 0).all())
    txt = _hdr(bundle) + f"""AT-02  One planned event is cancelled
Event: '{ev_name}' on {pd.Timestamp(date).date()} (data/manual/event_calendar.csv: planned -> cancelled)
event_flag fed to the model: planned = {f_plan}, after cancellation = {f_canc}

{md_table(cmp_, '{:.1f}')}

Total units to prepare: with event {int(cmp_.qty_with_event.sum())} -> cancelled {int(cmp_.qty_cancelled.sum())} ({int(cmp_.qty_change.sum()):+d})
Expected: advice falls for event-sensitive items and never rises: {ok}

RESULT: {'PASS' if ok else 'FAIL'}
"""
    return ok, txt


def at03(ledger, cfg, bundle, mults=(0.5, 1.0, 2.0, 3.0)):
    """Mentor changes shortage penalty -> show impact on quantity and expected cost trade-off."""
    glm = bundle["glm"]
    cal = load_events()
    date = next_service_date(ledger)
    ev = event_flag_for(date, cal)
    rows, per_item = [], {}
    for m in mults:
        r = recommend(glm, cfg, date, ev, penalty_mult=m)
        per_item[m] = r.set_index("item_id").rec_qty
        rows.append(dict(penalty_mult=m, total_qty=int(r.rec_qty.sum()),
                         exp_waste_units=r.exp_waste_units.sum(), exp_short_units=r.exp_short_units.sum(),
                         exp_waste_cost=r.exp_waste_cost.sum(), exp_lost_cost=r.exp_lost_cost.sum(),
                         exp_total_cost=r.exp_total_cost.sum()))
    t = pd.DataFrame(rows)
    pi = pd.DataFrame(per_item)
    pi.columns = [f"qty @x{m}" for m in mults]
    mono_q = bool((np.diff(t.total_qty) >= 0).all() and (pi.diff(axis=1).iloc[:, 1:] >= 0).all().all())
    mono_w = bool((np.diff(t.exp_waste_units) >= -1e-9).all())
    mono_s = bool((np.diff(t.exp_short_units) <= 1e-9).all())
    ok = mono_q and mono_w and mono_s
    cur = cfg["currency"]
    txt = _hdr(bundle) + f"""AT-03  Mentor changes shortage penalty
Service date {pd.Timestamp(date).date()} (event_flag={ev}); penalty_mult scales each item's shortage_penalty
(lost margin is unchanged). Costs in {cur}; each row is the expected cost of the quantities re-optimised for that penalty.

{md_table(t, '{:.1f}')}

Per-item recommended quantity:
{md_table(pi.reset_index(), '{:.0f}')}

Trade-off reading: a higher penalty raises quantity ({mono_q}), expected leftover rises ({mono_w}),
expected unmet demand falls ({mono_s}).

RESULT: {'PASS' if ok else 'FAIL'}
"""
    return ok, txt


def check_fr01(ledger):
    """Reconciliation catches every injected leftover entry error (synthetic) and flags no false positives."""
    flagged = ledger[ledger.recon_status == "unexplained_gap"]
    if not TRUTH.exists():
        return True, f"FR-01: {len(flagged)} unexplained gaps flagged (no ground truth to score against).\n"
    t = pd.read_csv(TRUTH, parse_dates=["service_date"])
    t = t[t.injected_entry_error == 1]
    inj = set(zip(t.service_date, t.item_id))
    got = set(zip(flagged.service_date, flagged.item_id))
    ok = inj == got
    return ok, (f"FR-01 reconciliation: injected entry errors={len(inj)}, flagged={len(got)}, "
                f"missed={len(inj - got)}, false alarms={len(got - inj)} -> {'PASS' if ok else 'FAIL'}\n")


def check_nfr(ledger, cfg, bundle):
    glm = bundle["glm"]
    items = items_frame(cfg)
    date = next_service_date(ledger)
    lines, ok = [], True
    r = recommend(glm, cfg, date, 1, penalty_mult=50.0)       # extreme penalty must still respect the cap
    cap_ok = bool((r.rec_qty <= r.max_safe_batch).all())
    lines.append(f"NFR-01 safe batch cap respected with penalty x50: {cap_ok} (capped items: {int(r.cap_applied.sum())})")
    try:
        validate_override("veg_meals", int(items.loc['veg_meals', 'max_safe_batch']) + 1, items)
        over_ok = False
    except CanteenError:
        over_ok = True
    lines.append(f"NFR-01 override above safe batch limit rejected: {over_ok}")
    closed = ledger[ledger.recon_status == "excluded_day"]
    tr, hold, _ = split(ledger, cfg["holdout_days"])
    clos_ok = len(closed) == 0 or not (closed.service_date.isin(tr.service_date).any()
                                       or closed.service_date.isin(hold.service_date).any())
    lines.append(f"NFR-03 manually corrected closure days ({closed.service_date.nunique()}) excluded from train/holdout: {clos_ok}")
    ok = cap_ok and over_ok and clos_ok
    return ok, "\n".join(lines) + "\n"


def run_all(ledger, cfg, bundle):
    ensure_dirs()
    results = []
    for name, fn in (("AT-01", at01), ("AT-02", at02), ("AT-03", at03)):
        ok, txt = fn(ledger, cfg, bundle)
        (EVIDENCE / f"{name}.txt").write_text(txt)
        results.append((name, ok))
    ok1, t1 = check_fr01(ledger)
    ok2, t2 = check_nfr(ledger, cfg, bundle)
    (EVIDENCE / "supporting_checks.txt").write_text(_hdr(bundle) + t1 + t2)
    results += [("FR-01 reconciliation", ok1), ("NFR-01/03 safety + corrections", ok2)]
    summ = ["# Acceptance test summary", "", "| Test | Result |", "|---|---|"]
    summ += [f"| {n} | {'PASS' if ok else 'FAIL'} |" for n, ok in results]
    (EVIDENCE / "summary.md").write_text("\n".join(summ) + "\n")
    return results
