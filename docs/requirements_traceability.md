# Requirement-to-test traceability (T1)

| Req | Statement (short) | Implementation | Test / evidence |
|---|---|---|---|
| FR-01 | Check prepared = sold + leftover (+ documented disposal) | `canteen/ledger.py::reconcile` | `tests::TestLedger.*`, `acceptance.check_fr01` -> `outputs/acceptance_evidence/supporting_checks.txt`, `outputs/reconciliation_report.md` |
| FR-02 | Seasonal/rolling baseline + candidate model | `models.py` (`rolling_baseline`, `seasonal_naive`, `CensoredDemandModel`, `BoostedDemandModel`) | `outputs/results_table.csv`, `error_by_subset.csv`, `figures/fig4_*` |
| FR-03 | Safe quantity rules + document censoring | `distribution.optimal_qty`, `planner.recommend`, `ledger` censor flag | AT-01, `tests::TestDistribution.*`, `outputs/figures/fig1,2` |
| FR-04 | Waste + lost-sales cost under 3 policies | `simulate.py::three_policies` | `outputs/policy_simulation.csv`, `policy_sensitivity.csv`, `savings_report.md` |
| FR-05 | Per-item uncertainty + manager override | `planner.recommend`, `validate_override`, `dashboard.py` | `outputs/manager_dashboard.html`, `outputs/override_log.csv`, `tests::test_override_validation` |
| NFR-01 | Never ignore food-safety / stock-life | `max_safe_batch` cap; no carry-over; overrides above cap refused | `acceptance.check_nfr` |
| NFR-02 | Savings declare costs, assumptions, horizon | `pipeline.write_savings_report` | `outputs/savings_report.md` |
| NFR-03 | Manual correction of closure days | `data/manual/day_corrections.csv` -> `ledger.reconcile` | `tests::test_closure_day_excluded`, `check_nfr` |
| AT-01 | Best seller sells out early | `acceptance.at01` | `outputs/acceptance_evidence/AT-01.txt` |
| AT-02 | Planned event cancelled | `acceptance.at02` | `outputs/acceptance_evidence/AT-02.txt` |
| AT-03 | Mentor changes shortage penalty | `acceptance.at03` | `outputs/acceptance_evidence/AT-03.txt` |

Use case (T1 one-pager, **student to write**): decision user = canteen manager deciding tomorrow's batch sizes at ~16:00 the day before;
target = unconstrained lunch-slot demand per item; output = prep quantity + 80% interval; exclusions = food-safety judgement, carry-over, pricing.
