# Mentor checkpoints (Section 11)

| CP | Evidence to bring | Where |
|---|---|---|
| CP-1 | Inventory reconciliation + censored days | `outputs/reconciliation_report.md`, `cleaning_log.csv`, `figures/fig1`, `fig2` |
| CP-2 | Event calendar approved; no fabricated observed sales | `data/manual/event_calendar.csv`, `data/DATA_SOURCE_MANIFEST.md` (observed spot counts are real; synthetic rows labelled `data_source=synthetic`) |
| CP-3 | Baseline, forecast intervals, by-item errors | `outputs/results_table.csv`, `error_by_subset.csv`, `figures/fig4` |
| CP-4 | Defend waste-vs-stock-out penalty choices | `config/team_config.json`, `outputs/policy_sensitivity.csv`, `acceptance_evidence/AT-03.txt` |
| CP-5 | Live variation of perishability / penalty | `python -m canteen recommend --penalty-mult X --waste-mult Y` or the dashboard sliders |

# Demo script (3-5 min)
1. (30s) Problem + why sold-out sales understate demand (`fig1`).
2. (45s) `python -m canteen reconcile` - gaps and censored days.
3. (60s) `python -m canteen evaluate` - baseline vs model, policy costs.
4. (60s) Dashboard: toggle event off (AT-02), slide penalty up (AT-03), type an override above the safe max (refused).
5. (45s) `python -m canteen acceptance` - three PASS lines and evidence folder.
6. (30s) Limitations: synthetic vs real, short horizon, no food-safety automation.

# Submission checklist
- [ ] SRS.pdf (the original document you were given - not included here)
- [ ] final_report.pdf (finish `outputs/final_report_draft.md`, export to PDF)
- [ ] README.md, requirements.txt, source code, data/source manifest, results table
- [ ] Acceptance-test evidence (`outputs/acceptance_evidence/`) + screenshots
- [ ] 3-5 minute demonstration video
- [ ] Real data + your own holdout partition; AI disclosure completed
