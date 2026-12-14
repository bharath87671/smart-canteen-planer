# Experiment journal (T7)

Machine log: `outputs/experiment_log.jsonl` (one line per `train` / `evaluate`: timestamp, model version, data hash, settings, metrics).
Add your reasoning here. Every change after a mentor checkpoint must be recorded.

| # | Date | Change | Why | Effect | Decision |
|---|---|---|---|---|---|
| 1 | (auto) | Baseline: mean of last 4 same-weekday sales | Simple, interpretable reference | Holdout MAE ~12.9 | Keep as baseline |
| 2 | (auto) | GLM treating sales as demand | Shows the censoring bias | Underpredicts on sold-out days (bias -7.3 vs -4.0 for censor-aware) | Reject as final |
| 3 | (auto) | EM censoring correction (NegBin tail) | Sold-out sales are lower bounds | MAE 11.2, 80% interval coverage 0.76 | Recommended |
| 4 | (auto) | Item-specific event/rain/exam effects, unpooled | First attempt | AT-02 failed: paneer_roll advice *rose* when the event was cancelled (only 2 event days per item in training) | Replace |
| 5 | (auto) | Pooled effects + item deviations shrunk by `DEV_SCALE` (grid 0.35, 0.1, 0.05, 0.02) | Partial pooling for rare events | 0.05 gave sign-consistent advice and lowest MAE (11.17); MAE is flat across 0.05-0.35 | Use 0.05. **Caveat:** I looked at holdout MAE during this choice, so holdout is slightly optimistic. Re-tune on a validation window of your own data |
| 6 | (auto) | Added HGB Poisson trees on EM targets | Non-linear alternative | Same accuracy as GLM, less interpretable | Keep as alternative only |

## Your entries
(Date | what you tried | what you expected | what happened | what you will do next)
