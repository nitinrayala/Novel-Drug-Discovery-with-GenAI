# Scheduler comparison: frozen candidate-pool results

Run on 28 November 2026 from the design frozen in `reports/scheduler_frozen.json`
(`tcams/scheduler.py`, `SCHEDULER_PROTOCOL.md` with Amendments 1 and 2, and the development
summary, all unchanged since the freeze). Candidate pool: 695 compounds, 283 of which pass both
assays. Five seeds (11, 23, 37, 53, 71). One unit per assay unless stated. Every output of the runs
the protocol listed is reported here; nothing was re-run with a changed design.

## Verdict

**The pre-registered success rule is not met.** It is evaluated on the primary configuration only
(cost 1:1, Dd2 >= 80, HepG2 <= 20, 3D7 >= 6.3) and asks that the full method beat the better
model-ranked fixed route at 5 or more of the 8 grid budgets (mean paired difference positive and
positive in at least 4 of 5 seeds). The expectation recorded in Amendment 1, that it would not,
held.

| policy (neural unless stated) | budgets counted of 8 |
|---|---|
| **full** | **2** |
| full, RF / logistic | 4 / 4 |
| full without exploration | 4 |
| full, HepG2 always first | 1 |
| full, Dd2 always first | 0 |
| full without retraining | 0 |
| complete-records-only learning | 1 |
| compound-only (10% / 0% exploration) | 0 / 0 |
| uncertainty-aware compound-only | 0 |

Two of the 8 grid budgets (1,200 and 1,390) cannot count: both methods have found all 283 hits by
then, so the difference is zero. In practice the rule asks for 5 of the 6 informative budgets.

## The full method against the better fixed route

| extra assays | 100 | 200 | 400 | 600 | 800 | 1000 | 1200 | 1390 |
|---|---|---|---|---|---|---|---|---|
| full, mean hits | 30.6 | 71.2 | 142.0 | 198.0 | 246.8 | 279.8 | 283 | 283 |
| better fixed route | 40.0 | 74.0 | 136.2 | 194.0 | 239.4 | 274.8 | 283 | 283 |
| difference | -9.4 | -2.8 | +5.8 | +4.0 | +7.4 | +5.0 | 0 | 0 |
| seeds ahead (of 5) | 0 | 0 | 3 | 3 | 4 | 5 | 0 | 0 |

Behind early, ahead by about 3% from 400 assays. The seed-to-seed spread is large: at 600 assays the
per-seed gain is -2, -11, +20, +6, +7, so the mean leans on one seed.

## Decomposition (mean paired difference in hits; * = seed-level 95% interval excludes zero)

| effect | 100 | 200 | 400 | 800 |
|---|---|---|---|---|
| total: full - better fixed | -9.4* | -2.8* | +5.8 | +7.4 |
| retraining: full - no retraining | +0.6 | +2.4 | +9.6* | +16.2* |
| test selection, frozen model: no retraining - better fixed | -10.0* | -5.2* | -3.8* | -8.8* |
| adaptive first-assay choice: full - HepG2-first | +0.2 | +0.6 | +0.6 | +2.4 |
| adaptive first-assay choice: full - Dd2-first | 0.0 | -1.4 | +5.8 | +9.8* |
| retrained fixed HepG2-first - static HepG2-first | -8.4* | -3.4* | +5.2 | +5.0 |
| exploration: full - no exploration | -1.0 | -4.0 | -2.6 | -1.4* |
| partial-record learning: full - complete only | +0.8 | -0.2 | +5.6 | +3.2 |
| full - compound-only (10% exploration) | -5.4* | +3.8 | +14.0* | +27.2* |

Reading: retraining on revealed results is what helps. The adaptive test-selection logic does not
help and, with a frozen model, hurts. Choosing the first assay adaptively is indistinguishable from
always starting with HepG2. Exploration costs hits. The early deficit is partly batching: on average
16.6 compounds have passed one assay and are waiting for the next batch at 100 assays, 4.2 at 200,
4.4 at 400 and 10.0 at 800 (mean over seeds). A fixed route that finishes each compound at once
has none, so this cost of paid-for but unconfirmed compounds persists into the budgets where the
full method is otherwise ahead.

## Ceilings

Oracle test order on the model's own ranking, as a share of hits over the better fixed route (neural):
cost 1:1, 3-7% (+1.6 to +16.8 hits across 100-1000 assays); cost 1:3, 3-7%; cost 3:1, 2-4%. The full
method realized +4.0 to +7.4 hits at 400-800 assays against ceilings of +9.4 to +16.8, but its
test-selection effect was negative, so the realized gain came from retraining and not from ordering.
Under random ranking the ceiling is 9-13% (`reports/ceilings/summary.csv`).

## Sensitivity (budgets counted of 8; never changes the primary verdict)

| setting | full | full, no exploration | HepG2 first | Dd2 first | no retraining |
|---|---|---|---|---|---|
| primary | 2 | 4 | 1 | 0 | 0 |
| cost 1:3 (HepG2 costs 3x) | 4 | 5 | 0 | 4 | 0 |
| cost 3:1 (Dd2 costs 3x) | 0 | 4 | 0 | 0 | 0 |
| Dd2 >= 70 | 3 | 5 | 4 | 0 | 0 |
| Dd2 >= 90 | 3 | 4 | 1 | 1 | 1 |
| HepG2 <= 10 | 2 | 3 | 1 | 0 | 0 |
| HepG2 <= 30 | 4 | 5 | 2 | 5 | 0 |
| 3D7 >= 6.6 (441 compounds) | 0 | 0 | 0 | 0 | 0 |

At cost 3:1 the full RF variant reaches 6. About 60 policy-by-setting cells are tabulated, so a few
cells at 5 are what chance produces; none is the primary full method. 3D7 >= 6.0 was not run
(Amendment 2: it would need the frozen `data.py` changed).

## Other comparators

The uncertainty-aware comparator is indistinguishable from plain compound-only selection
(difference -3.2 to +3.0 hits across budgets, one interval excluding zero in six). It is an adaptation
with a three-member spread, not a reproduction of the published method. Compound-only selection buys
both assays for every compound and is clearly worse than the full method from 400 assays.

## Pool-level intervals (added after the run; analysis only)

`python -m tcams.pool_bootstrap` resamples whole scaffolds of the candidate pool, holding the frozen
trajectories fixed, and reconstructs per-compound confirmation. It first checks that the reconstruction
reproduces every frozen hit count exactly. These intervals are wider than the seed-level ones above, as
anticipated, because the five seeds share one pool.

| extra assays | 100 | 400 | 800 | 1000 |
|---|---|---|---|---|
| full - better fixed route | -9.4 [-14.6, -4.4] | +5.8 [-7.0, 20.6] | +7.4 [-0.8, 16.2] | +5.0 [2.6, 7.8] |
| retraining | +0.6 [-2.0, 3.2] | +9.6 [-4.4, 25.0] | +16.2 [7.2, 27.0] | +8.6 [5.2, 12.8] |
| test selection, frozen model | -10.0 [-15.0, -5.2] | -3.8 [-8.0, 0.6] | -8.8 [-13.6, -4.2] | -3.6 [-7.2, -0.6] |
| adaptive first-assay choice (vs HepG2 first) | +0.2 [-1.4, 1.8] | +0.6 [-11.0, 10.6] | +2.4 [-2.4, 7.2] | +1.0 [-0.2, 2.6] |

At pool level the full method's gain over the better fixed route excludes zero only at 100 assays (negative) and
1,000 assays; the +4 to +7 hits at 400-800 assays are not distinguishable from zero. The harmful effect of
test selection with a frozen model is the most robust finding (it excludes zero at 100, 200, 600, 800 and 1,000
assays). Approximation: a different pool would also change which compounds are tested and how the budget is
spent; this does not simulate that.

## Why adaptive first-assay choice adds nothing

With independent tests that stop at the first failure, running Dd2 first is cheaper in expectation exactly when
cost_D / (1 - pass_D) <= cost_H / (1 - pass_H), the classical series-system ordering rule. The scheduler's route
comparison, cost_D + pass_D cost_H against cost_H + pass_H cost_D, is the same inequality: checked algebraically
and on 200,000 random cases with no disagreement. The rule only matters when the ordering differs between
compounds. The neural model prefers Dd2 first for 1.4% of candidate compounds (0-4.9% across seeds), so its
adaptive choice is HepG2-first for 98.6% of them; RF and logistic flip for 15.9% and 26.2%, which is estimation
noise. A fixed order is optimal in this regime.

## Joint versus independent models (task B1; non-candidate data only)

`python -m tcams.b1_dependence`: 2,778 non-candidate compounds, five-fold scaffold-grouped cross-validation,
calibration on a held-out slice of each training fold, intervals from resampling scaffolds. Differences are neural
minus baseline; positive loss differences mean the joint network is worse.

| quantity | estimate [95% interval] |
|---|---|
| joint log loss, neural - RF | +0.027 [0.010, 0.044] |
| joint Brier, neural - RF | +0.011 [0.002, 0.021] |
| both-pass AUC, neural - RF | -0.007 [-0.021, 0.006] |
| joint log loss, neural - logistic | +0.001 [-0.012, 0.012] |
| joint Brier, neural - logistic | -0.003 [-0.010, 0.003] |
| residual correlation between endpoints, RF models | -0.017 [-0.061, 0.028] |
| residual correlation between endpoints, logistic models | -0.008 [-0.052, 0.039] |
| observed minus product both-pass rate, RF / logistic | -0.005 [-0.024, 0.014] / +0.014 [-0.006, 0.035] |

The joint network is significantly worse than RF and tied with logistic regression. The outcomes are independent
given structure to within a correlation of about 0.05, so the marginal odds ratio of about 1.17 reflects shared
structure and not a direct dependence the joint model could use.

## Calibration under selection (task B4)

`python -m tcams.b4_calibration` replays the primary full method with the predicted pass probability of every
purchase logged. The scheduler file is frozen, so the loop is re-implemented there and must reproduce the frozen
action sequence and results exactly for all five seeds, or it aborts; it did. Predicted is the model's probability
that the purchased assay passes (marginal for a first assay, conditional on the first pass for a second).

| purchases | n | predicted | observed | gap | ECE |
|---|---|---|---|---|---|
| unselected reference, Dd2 (all candidates, seed-trained model) | 3,475 | 0.683 | 0.717 | -0.033 | 0.049 |
| unselected reference, HepG2 | 3,475 | 0.524 | 0.563 | -0.039 | 0.065 |
| first assay, HepG2 | 3,033 | 0.506 | 0.529 | -0.024 | 0.034 |
| first assay, Dd2 | 442 | 0.578 | 0.509 | +0.069 | 0.094 |
| second assay, Dd2 (given HepG2 passed) | 1,605 | 0.783 | 0.776 | +0.007 | 0.025 |
| second assay, HepG2 (given Dd2 passed) | 225 | 0.770 | 0.756 | +0.015 | 0.051 |

By round, HepG2-first gaps are -0.071 (batches 0-4), -0.040 (5-14) and -0.003 (15+). Calibration does not degrade
once the scheduler selects compounds: there is no systematic optimism, the model is mildly under-confident early
(the candidate pool passes more often than the training data, 71.7% and 56.3% against 67.2% and 49.2%), and it
converges as retraining adds data. The exception is Dd2-first purchases in late rounds (n = 293, gap +0.139), a small
subset that mixes the model's rare Dd2-first preferences with exploration picks; it should not be over-read.

## Limits

- One pool of 695 compounds, five seeds that share it. The seed-level intervals in the main tables ignore
  pool-sampling variability and five pairs make them wide; the pool-level intervals above address it
  approximately and are wider. The pool had already been read through the simulator by the Week 2
  and Week 3 fixed routes and by the oracle ceilings; no scheduler had been run on it.
- The success rule is an operationalization written before the run; it is strict at saturation.
- Findings apply to this selected TCAMS pool with two single-concentration assays and assumed costs.
- The development replay, run before the freeze, gave a more favorable picture (the full neural method
  met the rule at 5 of 8). That pool is optimistic by construction and is not evidence; the frozen result
  above is.

## Reproduce

```bash
python -m tcams.scheduler run --pool candidate                  # needs reports/scheduler_frozen.json
python -m tcams.scheduler_report --pool candidate               # decomposition, rounds, backlog
python -m tcams.model_ceilings --pool candidate --costs 1:1
python -m tcams.figures_scheduler                               # reports/figures/scheduler_candidate.png
python -m tcams.pool_bootstrap                                  # pool-level intervals
python -m tcams.b1_dependence                                   # joint vs independent, non-candidate data
python -m tcams.b4_calibration                                  # calibration under selection
```

Outputs are in `reports/scheduler_candidate*/` (one folder per setting), `reports/ceilings/`, and
`reports/figures/`.
