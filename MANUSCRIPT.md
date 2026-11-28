# Does choosing which assay to run next help? A pre-registered test on antimalarial hit confirmation

*Draft, 28 November 2026. Every number is reproducible from the repository; see Section 9.*

## Abstract

Confirming a screening hit usually takes several assays, and running them all on every compound is
expensive. We ask whether a learning system that chooses which compound to test next, and which assay to run
first, confirms more hits for the same spend than a fixed test order. We build a replay benchmark from the
GSK TCAMS antimalarial collection, in which recorded Dd2 and HepG2 results are revealed only by spending a
simulated budget, and we first compute three data-only bounds that predict how much scheduling could help:
perfect test ordering could save about 10% of spend, the two assays are close to independent (odds ratio 1.16, and
no residual correlation once structure is accounted for), and perfect ranking would add about seven times as many hits as
perfect ordering. We then froze a scheduler design,
including its success rule, and ran it once on a held-out pool of 695 compounds. **The pre-registered success
rule was not met:** the full method beat the better fixed route at 2 of 8 budgets, against 5 required. A
decomposition shows why. Retraining on revealed results helps (+16 confirmed hits at 800 assays), adaptive
test selection with a frozen model hurts (−9), and choosing the first assay adaptively adds nothing, as
classical sequential-testing theory predicts when one assay is the better first test for almost every compound.
A joint model of the two outcomes was no better than independent models. Gains that appeared on an optimistic
development pool did not carry over. We report the null with its mechanism and the limits of a single pool.

## 1. Introduction

A promising molecule is rarely confirmed by one measurement. A hit may need a potency check against a drug-
resistant strain and a counterscreen against a human cell line before it earns follow-up, and each assay costs
money. Two decisions follow. Which compound should be examined next, and which of its assays should be run
first? Running the same assay first for every compound may waste effort, and a learning system might do better.

We test that idea with the strongest evaluation we can run without new experiments: public results act as a
hidden answer sheet, and a scheduler must spend a simulated budget to reveal each one. Three choices shape the
work. We compute data-only bounds before building anything, so that a null result can be explained. We write
the full protocol, including the success rule, before the first scheduler run and freeze the code by hash. And we
decompose any gain into its parts instead of reporting one number, because a scheduler that chooses tests and
retrains a model can win for either reason.

**Contributions.** (i) A pre-build diagnostic, three numbers computed from recorded outcomes alone, that bounds
what test scheduling can deliver. (ii) A reproducible replay benchmark on TCAMS with a pre-registered
comparison. (iii) A negative result with a mechanism. We do not claim a new ordering rule: the rule our scheduler
uses for the first assay is a classical result (Section 6.3).

## 2. Related work

*Sequential testing.* Choosing the order of tests that stop at the first failure is a classical problem. For
independent tests the optimal order sorts them by non-decreasing cost divided by failure probability, and when
outcomes may be dependent the problem is NP-complete (Ünlüyurt, 2025). Recent work treats uncertain failure
probabilities (Tan and Nagarajan, 2026). Our scheduler's first-assay rule is this classical rule (Section 6.3).

*Cost-aware acquisition in machine learning.* POCA (Astorga et al., 2024) acquires labels and features under
partial observability and acquisition cost, using language-model surrogates on tabular data. Neporozhnii et al.
(2025) treat high-throughput screening as sequential subset selection and choose which compounds to run. From their
abstracts, neither studies a confirmatory cascade where a failure ends testing. Bi et al. (2026) ask whether a
learned acquisition rule should replace a fixed measurement plan, on image and transcriptomic archives, with a
held-out decision test; in the portions we read it uses no malaria data and does not learn from partial assay records.

We did not find a study that combines a hit-confirmation replay on a public antimalarial collection with
partial-record learning, per-test scheduling, and a pre-registered success rule. A short literature search is not a
proof that none exists, and several adjacent works listed in the notes below were not read in full.

## 3. Benchmark

**Data.** The GSK TCAMS collection (Gamo et al., 2010) from the ChEMBL-NTD deposition (CC0; SHA-256
`1cc5521c…d658c6`). The export has 13,519 rows, 13,187 with all three measurements. After largest-fragment
canonicalization and duplicate merging, 3,473 unique structures have known 3D7 potency (pXC50) of at least 6.3
and both follow-up results; 1,224 (35.2%) pass both. Known 3D7 potency is treated as already measured. A compound
**passes** Dd2 at 80% inhibition or higher and HepG2 at 20% or lower; it is **confirmed** only when it passes
both. Dd2 here is single-concentration inhibition, not a resistance ratio, and HepG2 is a cell-line counterscreen,
not a safety result.

**Splits.** Compounds are grouped by Bemis–Murcko scaffold and whole scaffolds are assigned to partitions:
development (1,389), replay-training (1,215), replay-calibration (174) and a held-out candidate pool (695, of
which 283 pass both). Seed sets of about 200 training and 100 calibration compounds, charged at both assays, start
every run. Costs are one unit per assay; 1:3 and 3:1 are sensitivity scenarios, not laboratory prices.

**Models.** Morgan fingerprints (radius 2, 2,048 bits) plus known potency feed a one-hidden-layer network with a
four-class softmax over the joint (Dd2, HepG2) outcome, trained by exact likelihood for complete records and by
the summed compatible probability for partial ones. Independent random-forest and logistic models, whose joint
probability is the product of endpoint probabilities, are the baselines. Configuration was chosen on development
data only.

## 4. A pre-build headroom diagnostic

Three quantities, computable from recorded outcomes before any model is trained:

- **Order headroom.** The share of the better fixed route's spend that an oracle, knowing which assay each
  compound fails, would save by running that assay first.
- **Outcome dependence.** The odds ratio between the two outcomes: if one result barely informs the other,
  conditioning on it cannot help.
- **Ranking headroom.** The cost per hit under the better fixed route divided by the cost per hit of testing only
  true hits.

We fit the diagnostic on the 2,778 non-candidate compounds and read it on the candidate pool as a held-out check
(Figure 1). Order headroom is 10.3% on the design set and 9.9% on the candidate pool; the odds ratio is 1.17
[0.99, 1.37] and 1.08 [0.78, 1.51]; ranking headroom is 2.2× and 1.9×. Ranking by known potency is worse than
random in its top tenth (0.46× and 0.49× the base rate), because more potent compounds are more cytotoxic. Asymmetric
costs do not open headroom: 6.2% when Dd2 costs three times as much and 11.0% when HepG2 does. The design-set
estimate lands within about a percentage point of the held-out value, which is the evidence that the diagnostic
transfers within this collection.

![Headroom diagnostic](reports/figures/headroom_diagnostic.png)

*Figure 1. (a) Room for choosing the test order. (b) Odds ratio between the outcomes. (c) Enrichment from ranking
on known potency.*

Perfect ranking is worth far more than perfect ordering: with a random ranking at equal costs an oracle ranking adds
about 99 hits at 400 assays against 14 for an oracle ordering. An oracle ordering on the model's own ranking adds 3–7% of hits on the candidate pool at equal costs (2–4% when Dd2
costs three times as much), less than the 9–13% under a random ranking, because a better ranking leaves fewer
failures to reorder.

## 5. Pre-registered scheduler comparison

**Method.** In batches of 32 assay actions, the scheduler scores each compound's next assay from model
predictions, buys the top actions, reveals the results only after the batch ends, and refits the model. An
untested compound is scored by the predicted both-pass probability divided by the expected cost of the cheaper
route; a compound that has passed one assay is scored by the conditional chance that the other passes, per unit cost.
A compound that fails is never tested again. Ten percent of actions are exploration over distinct scaffolds. Runs
end at the first unaffordable action, so a run with a smaller budget is a prefix of a longer one.

**Comparators.** The better of the model-ranked Dd2-first and HepG2-first fixed routes (the reference); the same
logic without retraining, without exploration, with the first assay forced, and with complete-records-only
learning; compound-only selection that buys both assays; an uncertainty-aware compound-only adaptation; and RF
and logistic predictors.

**Pre-registration.** `SCHEDULER_PROTOCOL.md` fixed the comparators and the success rule before any scheduler ran.
Amendments added before the freeze settled open points and added diagnostic policies; one was prompted by the
development replay and says so. The design was then frozen by hash of the scheduler (`d076229f…`), the protocol
(`34001dc4…`) and the development summary (`165cc7d0…`), and run once on the candidate pool. The pool had been read
by earlier fixed-route runs and oracle analyses, which are disclosed; no scheduler had touched it. The success
rule: the full method must beat the better fixed route of the same predictor at five or more of eight budgets, with
a positive mean paired difference in at least four of five seeds at each counted budget. It is evaluated on the
primary configuration only. We recorded in advance that we expected it not to be met.

## 6. Results

### 6.1 The success rule is not met

| policy | budgets counted (of 8) |
|---|---|
| **full, neural** | **2** |
| full, RF / logistic | 4 / 4 |
| full without exploration | 4 |
| full, complete-records-only learning | 1 |
| full, HepG2 always first / Dd2 always first | 1 / 0 |
| full without retraining | 0 |
| compound-only selection, uncertainty-aware adaptation | 0, 0 |

At 1,200 and 1,390 assays every method has found all 283 hits, so those budgets cannot count. The full method is
behind at 100 and 200 assays (−9.4, −2.8 hits) and ahead by 4–7 hits (about 3%) from 400 to 1,000, with large
seed-to-seed spread (at 600 assays the per-seed gain runs from −11 to +20).

### 6.2 Decomposition

Mean paired difference in confirmed hits; intervals resample whole scaffolds of the pool (Section 8).

| extra assays | 100 | 400 | 800 | 1000 |
|---|---|---|---|---|
| full − better fixed route | −9.4 [−14.6, −4.4] | +5.8 [−7.0, 20.6] | +7.4 [−0.8, 16.2] | +5.0 [2.6, 7.8] |
| retraining (full − no retraining) | +0.6 [−2.0, 3.2] | +9.6 [−4.4, 25.0] | +16.2 [7.2, 27.0] | +8.6 [5.2, 12.8] |
| test selection, frozen model (no retraining − better fixed) | −10.0 [−15.0, −5.2] | −3.8 [−8.0, 0.6] | −8.8 [−13.6, −4.2] | −3.6 [−7.2, −0.6] |
| adaptive first-assay choice (full − HepG2 first) | +0.2 [−1.4, 1.8] | +0.6 [−11.0, 10.6] | +2.4 [−2.4, 7.2] | +1.0 [−0.2, 2.6] |

Retraining on revealed results is the source of the gain, test selection with a frozen model hurts at every
informative budget, and the adaptive first-assay choice is never distinguishable from always starting with HepG2.
Exploration costs hits (−1.4 at 800 assays, seed-level interval excluding zero). Batching also costs: on average
16.6 compounds have passed one assay and await the next batch at 100 assays, and 10.0 at 800, so they are paid for
but not yet confirmed.

### 6.3 Why the first-assay choice adds nothing

With independent tests that stop at the first failure, running Dd2 first is cheaper in expectation exactly when
c<sub>D</sub>/(1−p<sub>D</sub>) ≤ c<sub>H</sub>/(1−p<sub>H</sub>), where p is the probability of passing. Our route-cost
comparison, c<sub>D</sub> + p<sub>D</sub>c<sub>H</sub> versus c<sub>H</sub> + p<sub>H</sub>c<sub>D</sub>, is algebraically
the same inequality (we confirmed it numerically on 200,000 random cases with no disagreement), so the scheduler
applies the classical ordering rule. That rule only helps when the ordering differs between compounds. Here HepG2 is the
more selective assay for almost every compound: the neural model prefers Dd2 first for 1.4% of candidate compounds
(0–4.9% across seeds), so its "adaptive" choice is HepG2-first for 98.6% of them. The random-forest and logistic
models flip for 16% and 26%, which reflects noisier per-compound estimates and not information. A fixed order is
optimal in this regime.

### 6.4 Joint models versus independent models

Using only non-candidate compounds (2,778; five-fold scaffold-grouped cross-validation, calibrated on held-out
slices of each training fold), the joint network is no better than independent models. Joint log loss, neural minus
RF, is +0.027 [0.010, 0.044] and Brier +0.011 [0.002, 0.021], so RF is significantly better; against logistic regression
the differences are +0.001 [−0.012, 0.012] and −0.003 [−0.010, 0.003]. The two outcomes are conditionally independent
given structure: the correlation between the independent models' residuals is −0.017 [−0.061, 0.028] for RF and
−0.008 [−0.052, 0.039] for logistic, and the product of their probabilities misses the observed both-pass rate by
−0.005 [−0.024, 0.014]. The marginal association (odds ratio 1.17) is explained by shared structure. Independent
per-endpoint models already learn from partial records, which removes the main reason for a joint likelihood here.

### 6.5 Sensitivity

Cost ratios of 1:3 and 3:1 and one-at-a-time thresholds (Dd2 at 70 and 90, HepG2 at 10 and 30, 3D7 at 6.6) leave the
primary verdict unchanged: the full neural method counts at most 4 of 8 budgets in any setting. A few diagnostic
variants reach 5 or 6 in single settings, which among about 60 policy-by-setting cells is what chance produces. A
3D7 cutoff of 6.0 was not run because it needs compounds below the frozen eligibility cut.

### 6.6 Calibration under selection

A model calibrated on a random seed set need not stay calibrated on the compounds a greedy scheduler picks.
Replaying the primary run with predicted pass probabilities logged (and verified against the frozen trajectories),
HepG2-first purchases, the bulk of the run, are well calibrated (predicted 0.506, observed 0.529; expected calibration
error 0.034, n = 3,033), as are conditional second-assay probabilities (gaps of +0.007 and +0.015). The model is
mildly under-confident early (about −0.07 in the first five batches), because the candidate pool passes more often than the
training data, and converges to a gap of −0.003 by late rounds. Selection did not introduce optimism. The exception
is Dd2-first purchases in late rounds (n = 293, gap +0.14), a small subset not worth over-reading.

## 7. Discussion

Choosing which assay to run first did not help here, and the theory says why: when one assay is the better first
test for nearly every compound, a fixed order is optimal. What helped was retraining on revealed results, an
active-learning effect that works through better ranking, which is where the diagnostic found most of the room. The
development-pool replay, which looked favourable (the full neural method met the rule at 5 of 8 budgets), was
optimistic because the model configuration had been tuned on that data. The pre-registered, held-out result is the
one to rely on, and the gap between them is itself a caution for studies that report only a development replay.

The practical reading is narrow. For a two-assay confirmation cascade with one clearly more selective assay, fix the
order and put effort into ranking and retraining. The diagnostic's value is that it says so before anything is built.

## 8. Limitations

One collection, one held-out pool of 695 compounds, and five seeds that share it. Seed-level intervals ignore
pool-sampling variability; the pool-level intervals in 6.2 hold the trajectories fixed and resample scaffolds, which
approximates but does not simulate a different pool. The pool had been read through the simulator by non-scheduler
analyses before the run. The success rule is a pre-specified operationalization and is strict at saturation. The
findings concern two single-concentration assays with assumed costs; Dd2 inhibition does not support resistance
claims and HepG2 is not a safety claim. The diagnostic has been checked on this collection only, and only where it predicts little
headroom; whether it detects headroom where it exists is untested. The
uncertainty-aware comparator is an adaptation with a three-member spread, not a reproduction of any published
method.

## 9. Reproducibility

Code, protocol, amendments, frozen hashes, per-action trajectories and all tables are in the repository. The frozen
design is `reports/scheduler_frozen.json`; results are in `SCHEDULER_RESULTS.md`; the audit reproduces byte-for-byte
across operating systems after line-ending normalization (Windows to Linux), as do the committed Week 2 and Week 3
fixed-route results. The suite has 101 tests, and the scheduler's were mutation-tested. Commands are in
`README.md`.

## References

- Astorga, N., Liu, T., Seedat, N., and van der Schaar, M. (2024). Active learning with LLMs for partially
  observed and cost-aware scenarios. *NeurIPS 2024*.
- Bi, J., Pinilla, S., and Zhu, C. (2026). Held-out evidence resolves follow-up measurement decisions in
  biological screens. arXiv:2607.27651.
- Gamo, F.-J., et al. (2010). Thousands of chemical starting points for antimalarial lead identification.
  *Nature*. doi:10.1038/nature09107.
- Neporozhnii, I., Roy, J., Bengio, E., and Hartford, J. (2025). Efficient biological data acquisition through
  inference set design. *ICLR 2025*.
- Tan, R., and Nagarajan, V. (2026). Distributionally robust k-of-n sequential testing. arXiv:2603.23705.
- Ünlüyurt, T. (2025). Sequential testing problem: A follow-up review. *Discrete Applied Mathematics*, 377,
  356–369. arXiv:2511.15742.

<!--
Author notes before submission (not part of the paper):
- The classical ordering rule is credited in the review to its reference [17]; I could not confirm whose result that
  is. Find the original attribution rather than guessing.
- Read before citing; seen only as search results: "Deep Batch Active Learning for Drug Discovery" (bioRxiv
  10.1101/2023.07.26.550653), "Active Learning for Budget-Constrained TCR-pMHC Wet-Lab Validation" (bioRxiv 2026),
  and a 2026 Bayesian cost model of sequential screening (PMC13401866).
- Fill in volume and page numbers for the Nature paper and the DOI check.
- The related-work search was a handful of web queries, not a systematic review.
-->
