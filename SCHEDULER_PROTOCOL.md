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
