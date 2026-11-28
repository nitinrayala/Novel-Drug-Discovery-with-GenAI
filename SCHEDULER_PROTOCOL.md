# Scheduler comparison protocol (frozen before any scheduler run)

Written after Weeks 1-2 and before any adaptive-scheduler result exists. Values
come from the 27 September 2026 proposal unless marked DECISION. Nothing here
may be changed after the first scheduler comparison is run; changes must be
added as dated amendments and reported as post-hoc.

## Data and models allowed in the replay

- Use only models trained on the replay-training reservoir (seed sets of ~200
  training + ~100 calibration compounds, seeds 11, 23, 37, 53, 71).
- `artifacts/full_dataset/` was trained on the candidate pool. It must never
  drive a replay or be cited as performance (its metrics are in-sample).
- Candidate labels are only reachable through the simulator.
- Model improvements, if any, are chosen on development data only and recorded
  as amendments before the final replay.

## Frozen settings

- Primary cutoffs: 3D7 >= 6.3, Dd2 >= 80% pass, HepG2 <= 20% pass.
- Primary costs: 1 unit per assay (cD = cH = 1). Sensitivity: 1:3 and 3:1.
- Batch size: 32 assay actions; outcomes are used only after the batch ends.
- Exploration: 10% of actions in the main method; also run 0% for the ablation.
- Ranking rule: untested compounds by pBoth / lower expected route cost;
  partially tested compounds by conditional pass chance / remaining test cost.
- Budget grid: the Week 2 additional-budget grid (0, 100, 200, 400, 600, 800,
  1000, 1200, 1390). Start cost (about 600) is reported in all total-budget curves.
- Seeds: 11, 23, 37, 53, 71, identical pools and budgets for all methods.
- Threshold sensitivity grid (DECISION, to be fixed before final run): 3D7 in
  {6.0, 6.3, 6.6}; Dd2 in {70, 80, 90}; HepG2 in {10, 20, 30}, varied one at a time.

## Comparators

1. Random and potency-ranked fixed routes (done in Week 2).
2. Model-ranked Dd2-first and HepG2-first fixed routes.
3. Compound-only active learning that buys both tests.
4. Joint model with fixed routes.
5. Adaptive route with complete-record-only learning.
6. Full method with and without exploration.
7. Uncertainty-aware multi-assay comparator, labelled as an adaptation.

## Success criteria (DECISION)

- Primary endpoint: confirmed hits at matched total cost, reported per seed as
  paired differences with mean and range across the five seeds.
- The full method counts as better only if it beats the best model-ranked fixed
  route (expected: HepG2-first) at matched cost at most budgets in the grid,
  not at one cherry-picked budget, and the paired difference is positive in
  at least four of five seeds.
- If it does not, report it as a negative result. Do not tune on candidate
  labels to change that outcome.
- Report early and later rounds separately (scaffold-shift caveat).

## Primary predictor (DECISION)

- Primary: the joint neural ensemble. The random forest and logistic baselines
  run through the same scheduler as a robustness check.
- Neural and RF are close on held-out data, so a tie between them is an
  acceptable finding.

## Claims not made

No clinical, resistance-ratio or human-safety claims. Results apply to the
selected TCAMS pool. No prospective or chronological claims.

## Amendment 1 (28 November 2026, written before any scheduler run)

Amendments settle points the protocol left open. They are not post-hoc: no
scheduler result existed when they were written, and `tcams/scheduler.py` had not
yet been run on any pool.

### Disclosure of earlier candidate-label exposure

Candidate outcomes have been read through the simulator before this amendment, by
analyses that are not scheduler results: the Week 2 and Week 3 fixed-route runs, the
static learning-curve evaluation (`reports/final_*`), and, on 28 November 2026, the
headroom diagnostic's candidate-pool confirmation and the oracle ceilings with random
ranking (`reports/headroom.json`, `reports/ceilings/`). Oracle policies read outcomes
by construction. None of these ran an adaptive scheduler, but they inform what to
expect, and that is recorded below.

### Decisions

1. **Next-test rule.** A compound that is untested, or has passed exactly one
   assay, is eligible. A compound with any recorded failure, or both results, is
   not. An untested compound is scored pBoth / min(expected cost of the Dd2-first
   route, expected cost of the HepG2-first route) and its next assay is the first
   assay of the cheaper route (Dd2 on an exact tie). A compound that passed one
   assay is scored (conditional pass chance of the other assay) / (that assay's
   cost). Ties are broken by compound id.
2. **Batch composition.** A batch takes the top-scoring eligible compounds, one
   action each, so a compound's second assay can only be requested in a later batch.
   Results are used only after the batch ends, and no assay is requested twice.
3. **Exploration.** With exploration fraction e, round(e x 32) of the 32 actions are
   exploration actions: random eligible compounds not already in the batch, at most
   one per Murcko scaffold and avoiding scaffolds already in the batch (any shortfall
   is filled from the remaining eligible compounds). An exploration action uses the
   same next-test rule as any other. The random draw is seeded by (run seed, batch
   index). Main method e = 0.10; ablation e = 0.
4. **Within-batch order and budget.** Exploitation actions run in descending score
   order and exploration actions are spread evenly among them. A run stops at the
   first action it cannot afford. A run with budget B therefore equals the prefix of
   a longer run, so every grid budget is read from one trajectory per seed and
   policy.
5. **Retraining.** After every batch each model is refit from scratch with the
   frozen development configuration, model seeds (run seed + 0, 1000, 2000), and
   temperature calibrated on the run's fully observed calibration seed set. Partial
   learning trains on the seed records plus every compound with at least one recorded
   result, using the partial likelihood. Complete-record-only learning uses the seed
   records plus compounds with both results. The random forest and logistic models fit
   each endpoint on its own recorded results.
6. **Compound-only comparator (3).** Each batch is 16 compounds ranked by pBoth, both
   assays bought for each (32 actions), no early stop. It is run at exploration 0.10,
   matched to the main method, and at 0, and both are reported.
7. **Reference route and success rule.** The reference at each budget and predictor
   is the better, by five-seed mean hits, of that predictor's model-ranked Dd2-first
   and HepG2-first fixed routes (the Week 3 routes). Picking the better of two noisy
   means favours the reference, which is conservative for the new method. A budget
   counts when the full method's mean paired difference over that reference is positive
   and positive in at least four of five seeds. The full method meets the success
   criterion when at least five of the eight nonzero grid budgets count.
8. **Deferred.** Comparator 7 (uncertainty-aware multi-assay) and the threshold
   sensitivity grid each need design choices that are not made here. Each will be
   specified in its own dated amendment before it is run. Cost-ratio sensitivity (1:3,
   3:1) uses this same code.
9. **Oracle rows.** Oracle-order and oracle-ranking policies are reported as upper
   bounds. They are not comparators and do not enter the success rule.
10. **Development replay.** Scheduler code is debugged on the development partition as
    the pool (seed sets still from the replay reservoir). The frozen model configuration
    was chosen on development data, so those numbers are optimistic and are not evidence.
11. **Freeze.** The candidate-pool run is gated on `reports/scheduler_frozen.json`,
    which records hashes of `tcams/scheduler.py`, this file and the development summary,
    and the run refuses if any has changed.

### Expectation recorded before any scheduler run

The full method is not expected to meet the success criterion. Perfect test ordering
adds about 9-13% to hits at equal cost under random ranking and less under a good
ranking, the two assays are close to independent (odds ratio about 1.1), and the
neural and independent models are close on held-out data. If the full method does
meet it, that is a surprise to be reported as one.

### Addendum to decision 9 (28 November 2026, still before any scheduler run)

The oracle-order ceiling on the model's own ranking (`tcams/model_ceilings.py`) is an
oracle row under decision 9, and its candidate-pool run is gated behind the same freeze
as the scheduler. It bounds only what choosing the test order per compound can add to a
fixed ranking. It does not bound the gain from retraining on revealed results, and the
success rule in decision 7 compares against the fixed routes, so a scheduler could meet
it through retraining alone. To separate the two effects, one diagnostic policy is added
to the runs, `full_no_retrain`: the full scheduling logic (per-test choice, conditional
second test, exploration) with the model fixed at its seed-trained state. Results will
be reported as a decomposition of the full method's gain over the better fixed route:
retraining effect = full minus full_no_retrain; test-selection effect = full_no_retrain
minus the better fixed route. The decomposition is descriptive and is not part of the
success rule. Compound-only active learning (comparator 3) is not used for this purpose,
because it buys both tests for every compound and so differs in cost per compound as well
as in retraining.

### Addendum 2 (28 November 2026, after the development replay, before any candidate run)

The first development-pool replay (pool and numbers optimistic, not evidence) showed the
full neural method meeting decision 7 at exactly the threshold, with the gain coming
entirely from retraining and a negative test-selection effect (the full logic with a frozen
model did worse than the better fixed route at most budgets). One explanation is the
batching rule: a compound's second assay waits for the next batch, so adaptive policies carry
a backlog of half-tested compounds that fixed routes, which finish each compound at once, never
have. To test this like for like, two diagnostic policies are added, `full_dd2_first` and
`full_hepg2_first`: identical batching, exploration and retraining to the full method, but
every untested compound starts with the named assay. Reported effects, all descriptive and
outside the success rule: test choice = full minus each of these; retraining of a fixed order =
each of these minus the static fixed route with the same first assay. The number of compounds
waiting for their second assay at each budget is reported for every policy. This addendum was
prompted by development-pool results and is recorded here so that it is not mistaken for a
prospective choice made without them.

## Amendment 2 (28 November 2026, before the freeze and before any candidate run)

Completes the comparators and the sensitivity design that Amendment 1 deferred, so that
the single frozen design covers everything the protocol lists. Decisions made here use no
candidate-pool scheduler result.

1. **Comparator 7, uncertainty-aware multi-assay (an adaptation, not a reproduction).**
   Policy `uncertainty_ucb`: compound-only batches (16 compounds, both assays each),
   ranked by the neural ensemble's mean pBoth plus kappa times the standard deviation of
   pBoth across the three members' uncalibrated predictions. kappa = 1.0, fixed now and not
   tuned on any data. Exploration is 0, since the bonus is its exploration mechanism.
   Neural predictor only (the spread needs an ensemble). It is inspired by uncertainty-aware
   multi-assay active learning (ChemScreener); it is not that method, and with three members
   the spread is a crude estimate. Its comparison with `compound_only_0` shows what the
   uncertainty bonus adds.
2. **Threshold sensitivity grid.** One cutoff varied at a time around the primary
   (3D7 >= 6.3, Dd2 >= 80, HepG2 <= 20):
   - Dd2 in {70, 90} and HepG2 in {10, 30}: pass labels are recomputed from the stored
     endpoint values. Partition membership and seed sets are unchanged.
   - 3D7 >= 6.6: seed sets and the pool are restricted to compounds at or above 6.6.
   - 3D7 >= 6.0 is **not run**. It needs compounds below the 6.3 eligibility cut that the
     frozen data pipeline never produces, and adding them means editing `tcams/data.py`,
     which is covered by the frozen-implementation hashes. It is declared out of scope
     rather than approximated.
   Sensitivity runs use the "core" policies only (full neural, full_no_explore,
   full_no_retrain, full_dd2_first, full_hepg2_first), after the primary run, with the same
   frozen code. They are reported alongside the primary and never change the success verdict,
   which is evaluated on the primary configuration at cost 1:1 only.
3. **What is run on the candidate pool, in order:** the primary comparison (all policies,
   cost 1:1); cost ratios 1:3 and 3:1 (all policies); the threshold grid (core policies); the
   oracle ordering on the model's own ranking at the three cost ratios. Nothing else, and
   nothing is re-run with a changed design. If anything fails to run, the failure is reported
   and fixed only as a bug, never as a design change.
4. **Reporting commitment.** Every output of those runs is reported whatever it shows,
   including the pre-registered expectation in Amendment 1 being wrong, and the success rule
   is applied exactly as written in decision 7 of Amendment 1.
