"""Run:  python -m unittest discover -s tests -v"""
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from canteen import data_gen, pipeline, acceptance, distribution as dist
from canteen.config import load_config, items_frame
from canteen.errors import CanteenError
from canteen.ledger import reconcile
from canteen.paths import RAW_LOG
from canteen.planner import recommend, validate_override, parse_overrides


def _raw(rows):
    cols = ["service_date", "meal_slot", "item_id", "units_prepared", "units_sold", "leftover_units",
            "other_disposal_units", "price_band", "event_flag", "day_type", "rain_flag", "sold_out_time", "notes"]
    df = pd.DataFrame(rows, columns=cols)
    df["service_date"] = pd.to_datetime(df["service_date"])
    return df


class TestLedger(unittest.TestCase):          # FR-01
    def setUp(self):
        d = "2026-08-03"
        self.raw = _raw([
            (d, "lunch", "a", 100, 90, 10, 0, "mid", 0, "regular", 0, "", ""),   # balanced
            (d, "lunch", "b", 100, 100, 0, 0, "mid", 0, "regular", 0, "13:40", ""),  # sold out -> censored
            (d, "lunch", "c", 100, 90, 7, 3, "mid", 0, "regular", 0, "", "tray"),   # documented disposal
            (d, "lunch", "d", 100, 90, 5, 0, "mid", 0, "regular", 0, "", ""),    # gap of +5, no disposal
        ])
        empty = pd.DataFrame(columns=["service_date", "action", "reason"])
        self.led, _ = reconcile(self.raw, empty)

    def test_statuses(self):
        s = self.led.set_index("item_id").recon_status
        self.assertEqual(s["a"], "balanced")
        self.assertEqual(s["c"], "balanced_documented_disposal")
        self.assertEqual(s["d"], "unexplained_gap")

    def test_gap_excluded_from_usable(self):
        self.assertFalse(self.led.set_index("item_id").usable["d"])

    def test_censoring_flag(self):
        c = self.led.set_index("item_id").censored
        self.assertTrue(c["b"]); self.assertFalse(c["a"])

    def test_closure_day_excluded(self):                       # NFR-03
        corr = pd.DataFrame({"service_date": [pd.Timestamp("2026-08-03")], "action": ["exclude_closure"],
                             "reason": ["water"]})
        led, _ = reconcile(self.raw, corr)
        self.assertFalse(led.usable.any())

    def test_missing_column_message(self):
        from canteen.ledger import load_raw
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "x.csv"; pd.DataFrame({"service_date": ["2026-01-01"]}).to_csv(p, index=False)
            with self.assertRaises(CanteenError):
                load_raw(p)


class TestDistribution(unittest.TestCase):
    def test_newsvendor_monotone_in_underage(self):
        q = [dist.optimal_qty(100, 1.5, u, 30, 10_000)[0] for u in (5, 20, 60)]
        self.assertTrue(q[0] <= q[1] <= q[2])

    def test_cap_applied(self):
        q, capped, _ = dist.optimal_qty(100, 1.5, 1000, 1, 90)
        self.assertEqual(q, 90); self.assertTrue(capped)

    def test_censored_mean_above_bound(self):
        self.assertGreater(dist.cond_mean_geq(120, 100, 1.5), 120)

    def test_expected_units_identity(self):                    # E[leftover]-E[unmet] = q - mean
        w, s = dist.expected_units(110, 100, 1.5)
        self.assertAlmostEqual(w - s, 110 - 100, places=2)


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        if not RAW_LOG.exists():
            data_gen.generate(cls.cfg)
        cls.ledger, _ = pipeline.prepare(save=False)
        cls.bundle = pipeline.train(cls.ledger, cls.cfg, save=False)

    def test_fr01_reconciliation_recall(self):
        self.assertTrue(acceptance.check_fr01(self.ledger)[0])

    def test_at01_censoring(self):
        ok, txt = acceptance.at01(self.ledger, self.cfg, self.bundle); self.assertTrue(ok, txt)

    def test_at02_event_cancelled(self):
        ok, txt = acceptance.at02(self.ledger, self.cfg, self.bundle); self.assertTrue(ok, txt)

    def test_at03_penalty_change(self):
        ok, txt = acceptance.at03(self.ledger, self.cfg, self.bundle); self.assertTrue(ok, txt)

    def test_nfr_safety(self):
        ok, txt = acceptance.check_nfr(self.ledger, self.cfg, self.bundle); self.assertTrue(ok, txt)

    def test_split_is_chronological(self):
        tr, hold, hs = pipeline.split(self.ledger, self.cfg["holdout_days"])
        self.assertLess(tr.service_date.max(), hold.service_date.min())

    def test_override_validation(self):
        items = items_frame(self.cfg)
        with self.assertRaises(CanteenError): validate_override("veg_meals", -1, items)
        with self.assertRaises(CanteenError): validate_override("nope", 5, items)
        with self.assertRaises(CanteenError): parse_overrides(["veg_meals"], "r")
        validate_override("veg_meals", 100, items)

    def test_recommendation_within_cap_and_interval_ordered(self):
        r = recommend(self.bundle["glm"], self.cfg, "2026-10-26", 1)
        self.assertTrue((r.rec_qty <= r.max_safe_batch).all())
        self.assertTrue((r.lo <= r.hi).all())

    def test_invalid_penalty_rejected(self):
        with self.assertRaises(CanteenError):
            recommend(self.bundle["glm"], self.cfg, "2026-10-26", 0, penalty_mult=-1)

    def test_censor_aware_beats_naive_on_stockout_days(self):
        tr, hold, _ = pipeline.split(self.ledger, self.cfg["holdout_days"])
        D, _ = pipeline.eval_demand(hold, self.bundle["glm"])
        c = hold.censored.to_numpy()
        b_aware = (self.bundle["glm"].predict_mu(hold)[c] - D[c]).mean()
        b_naive = (self.bundle["naive"].predict_mu(hold)[c] - D[c]).mean()
        self.assertLess(abs(b_aware), abs(b_naive))


if __name__ == "__main__":
    unittest.main()
