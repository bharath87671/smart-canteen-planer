"""Command line interface:  python -m canteen <command>   (see README)."""
import argparse
import sys
import warnings
import pandas as pd

from . import data_gen, pipeline, eda, acceptance, dashboard, report
from .config import load_config
from .errors import CanteenError
from .metrics import md_table
from .paths import OUT, ensure_dirs
from .planner import (recommend, load_events, event_flag_for, next_service_date, parse_overrides,
                      log_overrides)

warnings.filterwarnings("ignore")


def _setup():
    cfg = load_config()
    ledger, cleaning = pipeline.prepare()
    return cfg, ledger


def cmd_generate(a):
    cfg = load_config()
    n = data_gen.generate(cfg, seed=a.seed)
    print(f"Wrote {n} synthetic rows to data/raw/ (seed={a.seed or cfg['seed']}). "
          "Replace canteen_log_raw.csv with the approved manual log for real use.")


def cmd_reconcile(a):
    cfg, ledger = _setup()
    print((OUT / "reconciliation_report.md").read_text())


def cmd_eda(a):
    cfg, ledger = _setup()
    eda.run_eda(ledger, cfg)
    print("EDA written to outputs/eda_summary.md and outputs/figures/")


def cmd_train(a):
    cfg, ledger = _setup()
    b = pipeline.train(ledger, cfg)
    print(f"Saved model {b['version']} (train rows={b['train_rows']}, holdout starts {b['holdout_start']}).")


def cmd_evaluate(a):
    cfg, ledger = _setup()
    b = pipeline.train(ledger, cfg)
    ev = pipeline.evaluate(ledger, cfg, b)
    print(md_table(ev["results"].round(2)), "\n")
    print(md_table(ev["sim"].round(1)))
    print("\nDemand used for scoring:", ev["dsrc"])
    print("Files: outputs/results_table.csv, policy_simulation.csv, savings_report.md, figures/")


def cmd_recommend(a):
    cfg = load_config()
    ledger, _ = pipeline.prepare(save=False)
    b = pipeline.load_bundle()
    date = pd.Timestamp(a.date) if a.date else next_service_date(ledger)
    if date.dayofweek >= 5:
        raise CanteenError(f"{date.date()} is a weekend; the canteen log covers Mon-Fri.")
    cal = load_events()
    ev = event_flag_for(date, cal) if a.event == "auto" else int(a.event == "yes")
    ov = parse_overrides(a.override, a.reason or "")
    if ov and not a.reason:
        raise CanteenError("Please give --reason when overriding a quantity.")
    r = recommend(b["glm"], cfg, date, ev, rain=int(a.rain == "yes"), day_type=a.day_type,
                  penalty_mult=a.penalty_mult, waste_mult=a.waste_mult, overrides=ov)
    show = r[["item_id", "forecast_mean", "lo", "hi", "rec_qty", "max_safe_batch", "exp_waste_units",
              "exp_short_units", "exp_total_cost", "override_qty", "override_exp_total_cost"]]
    print(f"Prep advice for {date.date()}  (event={ev}, rain={a.rain}, day_type={a.day_type}, "
          f"penalty x{a.penalty_mult}, waste x{a.waste_mult})  model {b['version']}")
    print(f"Interval = {int(cfg['forecast_interval'] * 100)}% prediction interval for demand.\n")
    print(md_table(show.round(1)))
    print(f"\nTotal expected cost (model qty): {cfg['currency']} {r.exp_total_cost.sum():,.0f}")
    if ov:
        log_overrides(date, r, ov)
        print("Overrides logged to outputs/override_log.csv")


def cmd_dashboard(a):
    cfg, ledger = _setup()
    b = pipeline.train(ledger, cfg)
    ev = pipeline.evaluate(ledger, cfg, b)
    date = pd.Timestamp(a.date) if a.date else next_service_date(ledger)
    p = dashboard.build(ledger, cfg, b, date, ev)
    print(f"Dashboard written: {p}")


def cmd_acceptance(a):
    cfg, ledger = _setup()
    b = pipeline.load_bundle() if not a.retrain else pipeline.train(ledger, cfg)
    res = acceptance.run_all(ledger, cfg, b)
    for n, ok in res:
        print(f"{n:35s} {'PASS' if ok else 'FAIL'}")
    print("Evidence logs: outputs/acceptance_evidence/")
    return 0 if all(ok for _, ok in res) else 1


def cmd_all(a):
    ensure_dirs()
    if a.regenerate or not (OUT.parent / "data" / "raw" / "canteen_log_raw.csv").exists():
        data_gen.generate(load_config())
    cfg, ledger = _setup()
    eda.run_eda(ledger, cfg)
    b = pipeline.train(ledger, cfg)
    ev = pipeline.evaluate(ledger, cfg, b)
    res = acceptance.run_all(ledger, cfg, b)
    dashboard.build(ledger, cfg, b, next_service_date(ledger), ev)
    report.build(ledger, cfg, b, ev)
    print(md_table(ev["results"].round(2)), "\n")
    print(md_table(ev["sim"].round(1)), "\n")
    for n, ok in res:
        print(f"{n:35s} {'PASS' if ok else 'FAIL'}")
    print("\nOpen outputs/manager_dashboard.html ; report draft: outputs/final_report_draft.md")
    return 0 if all(ok for _, ok in res) else 1


def main(argv=None):
    p = argparse.ArgumentParser(prog="canteen", description="Smart Canteen Food Waste Planner (ML-05)")
    s = p.add_subparsers(dest="cmd", required=True)
    g = s.add_parser("generate-data", help="create synthetic raw log + truth + calendars")
    g.add_argument("--seed", type=int, default=None); g.set_defaults(f=cmd_generate)
    s.add_parser("reconcile", help="FR-01 ledger check").set_defaults(f=cmd_reconcile)
    s.add_parser("eda", help="EDA + figures").set_defaults(f=cmd_eda)
    s.add_parser("train", help="fit + save versioned model").set_defaults(f=cmd_train)
    s.add_parser("evaluate", help="holdout metrics + 3-policy simulation").set_defaults(f=cmd_evaluate)
    r = s.add_parser("recommend", help="prep quantities for a service day")
    r.add_argument("--date"); r.add_argument("--event", choices=["auto", "yes", "no"], default="auto")
    r.add_argument("--rain", choices=["yes", "no"], default="no")
    r.add_argument("--day-type", choices=["regular", "exam", "half_day"], default="regular")
    r.add_argument("--penalty-mult", type=float, default=1.0, help="scale shortage penalty (mentor what-if)")
    r.add_argument("--waste-mult", type=float, default=1.0, help="scale leftover cost (perishability what-if)")
    r.add_argument("--override", nargs="*", help="item_id=qty manager override(s)")
    r.add_argument("--reason", help="why the manager overrides")
    r.set_defaults(f=cmd_recommend)
    d = s.add_parser("dashboard", help="manager-facing HTML dashboard")
    d.add_argument("--date"); d.set_defaults(f=cmd_dashboard)
    ac = s.add_parser("acceptance", help="run AT-01..AT-03 and write evidence")
    ac.add_argument("--retrain", action="store_true"); ac.set_defaults(f=cmd_acceptance)
    al = s.add_parser("all", help="run the whole pipeline end to end")
    al.add_argument("--regenerate", action="store_true", help="regenerate synthetic data first")
    al.set_defaults(f=cmd_all)
    a = p.parse_args(argv)
    try:
        return a.f(a) or 0
    except CanteenError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    except pd.errors.EmptyDataError:
        print("Error: an input CSV is empty.", file=sys.stderr)
        return 2
