# Week 2 fixed-route replay

Run `python -m tcams.replay` from the project root. Results are written to
`reports/replay_week2/`. The eligible table must match the source checksum in
`reports/data_audit.json`.

- Use the existing scaffold-disjoint candidate, training reservoir and
  calibration reservoir partitions. Candidate eligibility requires 3D7 potency
  of at least 6.3 and both measured follow-up assays. Dd2 passes at 80% or
  higher and HepG2 passes at 20% or lower.
- Start each paired run with the same training and calibration IDs, selected by
  whole scaffold groups using the existing targets of 200 and 100 compounds.
  Use seeds 11, 23, 37, 53 and 71 and the existing calibration seed offset of
  17. Charge both assays on each starting compound. 3D7 potency is a sunk cost.
  The fixed rankings do not need the starting labels, but incur their cost for
  comparison with future models initialized on those labels.
- Rank candidates by seeded random permutation or descending known 3D7 potency.
  Start from candidate ID order so random permutations are reproducible and
  potency ties break by ID. Reuse each ranking for both fixed assay orders.
  Proceed to the next ranked compound after a first-assay failure. After a
  first-assay pass, purchase the second assay when affordable.
- Use one unit per follow-up assay. Match budgets within each seed and report
  both additional and total budgets. Starting cost can differ across seeds
  because scaffold groups are indivisible. The additional budget grid is 0,
  100, 200, 400, 600, 800, 1000, 1200 and twice the candidate count.
- The simulator reveals only the purchased thresholded result. A hit requires
  two purchased passes. Report remaining budget, candidates with a first pass
  awaiting follow-up, confirmed scaffold count, fraction of all candidate hits
  recovered and total cost per hit. Stop when the route has no remaining
  candidate or the required assay is unaffordable.
