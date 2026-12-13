# v2 improvement protocol

Written after the v1 evaluation (`PROTOCOL.md`), in response to weak v1 performance
(Dd2 AUC 0.735, HepG2 AUC 0.767; neural network statistically tied with baselines).
v1 files, frozen hashes and reports are untouched; v2 lives in `tcams/v2.py`,
`tcams/v2_report.py`, `reports/v2/` and `artifacts/v2/`.

## Integrity rules
- Labels, thresholds (potency >= 6.3, Dd2 >= 80, HepG2 <= 20), metric code
  (`tcams/metrics.py`) and the 695-compound candidate set are unchanged.
- The candidate set was scored once for v1, so it is **not pristine**. It is used
  here only for a single final scoring, after choices are frozen on disk
  (`artifacts/v2/frozen_v2.json`, hashed to the code and data). No v2 decision used it.
- Training pool: every non-candidate compound with complete endpoints whose
  Murcko scaffold does not occur in the candidate set (11,969 compounds, of which
  2,778 meet the potency cutoff). 465 compounds were excluded for scaffold overlap.
  Compounds below the potency cutoff are used for training only; evaluation is on
  eligible compounds only, as in v1.
- All selection: scaffold-grouped 5-fold CV on the pool, scored on eligible
  held-out-fold rows by joint log loss (the v1 criterion). Search seed 20261201,
  report seeds 20261202/3, search sampling seed 20261203, network seeds 1-3.
- The ensemble (equal-weight mean of tuned NN, random forest, gradient boosting) and
  its temperature (from out-of-fold CV predictions) were declared before the final run.
- Every rung of the ablation ladder was declared in advance and is reported,
  including those that did not beat the ensemble on the held-out set.

## Limits
- CV numbers used for selection are optimistic; the held-out numbers are the
  honest estimate. Intervals cover test sampling only (scaffold bootstrap).
- Replay/scheduler stages (`REPLAY_PROTOCOL.md`, `SCHEDULER_PROTOCOL.md`) were not
  re-run with the v2 model and their frozen results still describe v1.
