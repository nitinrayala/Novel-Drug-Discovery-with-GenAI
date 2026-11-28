# When Is Adaptive Assay Scheduling Worth It?

**A reproducible TCAMS confirmation benchmark, a pre-build headroom diagnostic, and a bounded test of whether adaptive scheduling adds anything.**

Revised 28 November 2026. This plan supersedes `Malarial_drug_prediction_updated_1.pdf` ("Which Test Next?") and `PFCAN_PROJECT.md`.
Status (28 Nov 2026): the existing pipeline is verified, with every committed result reproducing exactly. The diagnostic (A1), paired contrasts (A2), oracle ceilings (A3) and the adaptive scheduler (B0) are done. The scheduler design was frozen and run once on the held-out candidate pool, and **the pre-registered success rule is not met**: the full method beats the better fixed route at 2 of 8 budgets, and 5 are required. Results are in [SCHEDULER_RESULTS.md](SCHEDULER_RESULTS.md).

---

## 1. Why the plan changed

The original proposal asked whether an adaptive scheduler confirms more hits than a fixed test order at matched budget. That question now has a pre-registered answer on this dataset: **no**. The frozen scheduler did not meet the success rule on the held-out candidate pool. Before the scheduler was built, direct computation had bounded the question: perfect test ordering could add at most about 9–13% to hits at equal cost under a random ranking and 3–7% under the model's own ranking, the two assays are close to independent, and by far the largest headroom is in ranking. The result agrees with that and adds a mechanism: the part of the scheduler that helps is retraining on revealed results, not choosing which test to run.

Rather than build on hope, this plan put the cheap measurements first and built the scheduler (task B0) as a pre-registered test against a measured ceiling: a benchmark, a diagnostic that says in advance how much a scheduler could add, and a bounded answer to whether it adds anything.

This is a smaller claim than the original, and one the evidence supports. Much of it is already done.

---

## 2. Contribution

Three things, in descending order of how much they matter:

1. **A pre-build headroom diagnostic.** Three cheap quantities, computable from any partially-observed multi-assay screening table before a single model is trained, that bound what adaptive scheduling can possibly deliver. It reads only recorded outcomes, so it can be run before any model exists.
2. **A reproducible TCAMS confirmation benchmark**: versioned data with checksums, a hidden-result simulator, frozen splits and seeds, and fixed-route baselines.
3. **A pre-registered negative result with a mechanism.** The frozen adaptive scheduler does not beat the better fixed route under the pre-registered rule on the held-out pool. A decomposition says why: retraining on revealed results helps (+9.6 to +16.2 hits at 400–800 assays), adaptive test selection with a frozen model hurts (−3.8 to −10.0), and choosing the first assay adaptively is no better than always starting with HepG2. The joint network is not clearly better than independent models in this setting.

### The diagnostic (the novel, transferable piece)

Before building a scheduler, compute:

| Quantity | What it bounds | TCAMS value |
|---|---|---|
| **Order headroom** = (best fixed route − oracle route) / best fixed route | The most that choosing test order can ever save | **10.2%** (design 10.3%, candidate 9.9%) |
| **Assay dependence** = odds ratio between the two pass/fail outcomes | Whether conditioning on the first result can inform the second | **1.16** [1.01, 1.34]; candidate pool **1.08** [0.78, 1.51], independence not rejected |
| **Ranking headroom** = best-fixed cost-per-hit ÷ oracle cost-per-hit | How much is available to compound selection instead | **2.1×** (design 2.20×, candidate 1.92×) |

The argument is that these three numbers predict, ahead of time, that effort belongs in ranking rather than scheduling. TCAMS is the worked example, and the diagnostic has been checked on this collection only, in the direction of predicting little headroom.

---

## 3. Verified facts

Everything here has been recomputed from source, not taken from the earlier proposal.

**Data provenance — confirmed.** Downloaded from `https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLNTD/set1_gsk/chemblntd_gsk.txt.gz`; SHA256 `1cc5521c77b1d1758fc708f0295d380cd429ebe038c6c45dd7cfe7b782d658c6`, matching `data/raw/chemblntd_gsk.txt.provenance.json` byte-for-byte. 13,519 rows, 13,187 complete. License CC0.

**Audit reproduces.** An independent recount without RDKit canonicalization gives 3,484 eligible / 1,226 both-pass against the frozen pipeline's 3,473 / 1,224. The difference is exactly the dedup step. The audit in `reports/data_audit.json` is trustworthy.

**Full-pool route arithmetic** (eligible pool, equal costs, stop after a failure):

| Policy | Assays |
|---|---|
| Buy both always | 6,946 |
| Dd2-first | 5,837 |
| **HepG2-first (best fixed)** | **5,230** |
| Oracle ordering | 4,697 |
| **Maximum possible order saving** | **533 = 10.2%** |

Note HepG2-first is the cheaper fixed route, not Dd2-first. An earlier draft had this backwards and consequently overstated the headroom.

**The two assays are close to independent.** P(HepG2 pass | Dd2 pass) = 0.517; P(HepG2 pass | Dd2 fail) = 0.480; marginal 0.505; odds ratio 1.16 [1.01, 1.34] on the full pool and 1.08 [0.78, 1.51] on the 695-compound candidate pool, where independence cannot be rejected. Conditional updating after the first result is worth about 3.7 percentage points, which is the likely reason the joint 4-class model does not beat two independent models by much. This is a *marginal* association, though: outcomes could still be dependent given structure, so the joint-versus-independent model comparison (task B1) is the decisive test, not this ratio.

**Correction (headroom arithmetic).** An earlier draft quoted ranking headroom as 2.4×. That divided Dd2-first spend by the oracle, but HepG2-first is the cheaper fixed route. Against the best fixed route it is 2.1×.

**Potency is a weak and partly harmful ranking signal.** In the design set (no candidate labels) the top 10% by `pXC50_3D7` has a hit rate 0.46× the base rate, and the held-out candidate pool reproduces it at 0.49×. At the top 25–50% it is 0.86–0.96×, roughly random. More potent compounds are more HepG2-toxic (mean pXC50 6.87 for HepG2-fail vs 6.67 for pass). In the five-seed replay (`reports/replay_week2/summary.csv`) potency ranking is clearly worse than random at a 100-assay budget (15.0 vs 24.6 mean hits) and indistinguishable at 400 (104.0 vs 101.0).

**Correction.** An earlier draft quoted "random 98 vs potency 86 at budget 400" as general evidence. That was seed 11 alone; the five-seed means show no difference at that budget.

**Existing results: model class does not matter, but ranking does.** From `reports/final_summary.json`, the independent RF beats the joint network:

| metric | neural joint | RF |
|---|---|---|
| both_auc | 0.769 | **0.787** |
| both_brier | 0.190 | **0.184** |
| hepg2_auc | 0.767 | **0.806** |

From `reports/routes_week3/summary.csv` and `reports/replay_week2/summary.csv` (mean of five seeds, equal costs, 283 true hits among the 695 candidates, best of the two fixed orders chosen after the fact, so slightly optimistic for every column but oracle):

| extra assays | random | potency | logistic | RF | neural | oracle ranking |
|---|---|---|---|---|---|---|
| 100 | 24.6 | 15.0 | 38.4 | 33.4 | 40.0 | 50 |
| 200 | 53.0 | 49.0 | 69.4 | 66.4 | 74.0 | 100 |
| 400 | 101.0 | 104.0 | 131.8 | 126.2 | 136.2 | 200 |
| 600 | 153.4 | 153.0 | 185.6 | 184.8 | 194.0 | 283 |
| 800 | 205.4 | 211.0 | 235.8 | 239.2 | 239.4 | 283 |

Paired five-seed contrasts (`python -m tcams.contrasts`; 70 intervals in `reports/contrasts/paired_differences.csv`). All seeds share one candidate pool, so these intervals ignore pool-sampling variability and are optimistic on that axis.

- **Model vs random: a robust gain.** 28 of 30 intervals exclude zero, all positive, +6.6 to +50.6 hits. The two exceptions are RF with HepG2-first at the two smallest budgets.
- **Model vs model: a mild lean, not a tie.** Neural minus RF or logistic excludes zero in 7 of 20 intervals, 6 positive and 1 negative (neural minus RF, Dd2-first, 800 assays: −6.2 [−10.1, −2.3]). About one crossing is expected by chance among 20 intervals with no true difference, so the lean toward the joint network at small budgets is probably real but small, a few hits, and the intervals are correlated because they share seeds.
- **The order effect depends on the ranking.** HepG2-first beats Dd2-first by +2.8 to +19.4 hits under random ranking (5 of 5 intervals exclude zero) and by −1.2 to +12.0 for the neural ranking (4 of 5), but by nothing distinguishable from zero for logistic or RF (0 of 5 each; RF's point estimates are negative at low budgets). A better ranking leaves fewer failing compounds, so there is less for any ordering to save.

At 400–600 extra assays the best model closes only about 31–36% of the gap between random and oracle ranking, so most of the remaining headroom is in prediction quality, not in scheduling.

**Oracle ceilings in hits** (`python -m tcams.ceilings`, run through the same simulator; the harness first reproduces 12 committed Week 2 cells exactly). With random ranking and equal costs, perfect test ordering adds +3.2 to +24.0 hits over the best fixed order (8.7–13.5%), matching the 10% bound computed from assay counts. Perfect ranking adds +25 to +130 hits (+99 at 400 assays), about seven times more. Asymmetric costs do not open headroom: the order ceiling is 4.3–8.9% when Dd2 costs 3× and 8.2–16.4% when HepG2 does (noisy at small budgets; the analytic bounds are 5.8–6.2% and 9.8–11.0%). These ceilings use a *random* ranking. I expected a good ranking to shrink the order ceiling, because fewer compounds would fail. The development pool did not show that (7–12% of hits, close to the random-ranking figure), but that pool is optimistic and was not representative. On the held-out candidate pool, oracle ordering on the model's own ranking adds 3–7% of hits at cost 1:1 (+9.4 to +16.8 hits at 400–800 assays), 3–7% at 1:3 and 2–4% at 3:1 (`reports/ceilings/model_ranked_candidate*.csv`). The expectation was right and the development pool misleading.

**Provenance.** The diagnostic now runs inside the pipeline (`python -m tcams.diagnose`, writing `reports/headroom.json`) on the canonicalized table, which reproduces the committed audit byte-for-byte once line endings are normalized (the audit was produced on Windows). Design-set values use only non-candidate partitions; candidate-pool values are a held-out confirmation, in line with PROTOCOL.md's rule that candidate labels stay with the evaluator.

---

## 4. What already exists

All committed at `71825e2` and now restored. `data.py`, `model.py`, `metrics.py` and `experiment.py` are covered by the frozen-implementation hashes in `experiment.py`, so new analysis lives in new modules (`headroom.py`, `diagnose.py`, `integrity.py`) instead of editing them.

| Module | Lines | Role |
|---|---|---|
| `tcams/data.py` | 148 | Download, standardize, audit, split |
| `tcams/model.py` | 231 | Joint partial-observation classifier |
| `tcams/experiment.py` | 238 | Training / evaluation driver |
| `tcams/replay.py` | 159 | Hidden-result simulator + cost accounting |
| `tcams/routes.py` | 104 | Fixed-route and model-route scheduling |
| `tcams/report.py` | 197 | Figures and summaries |
| `tcams/metrics.py`, `predict.py`, `fit_full.py`, `verify.py` | 249 | Support |
| `tests/` (4 files) | 189 | Data, model, replay, route tests |

Reports already produced: data audit, model comparison, calibration, week-2 fixed routes, week-3 model routes.

**The simulator, the cost accounting and the baselines are done.** What is missing is statistical rigor (seeds, paired tests) and the analysis that explains the nulls.

---

## 5. The three results that make the paper

**R1 — The headroom diagnostic.** Order headroom 10.2% (design 10.3%, candidate 9.9%), assay dependence OR 1.16 (candidate 1.08, independence not rejected), ranking headroom 2.1×. The design estimate, computed without candidate labels, lands within about a point of the held-out candidate value for order headroom and reproduces the potency finding, which is the evidence that the diagnostic transfers. Presented as a general method with TCAMS as the worked case. *Done (task A1).*

**R2 — Does adaptive scheduling beat the better fixed route? Not under the pre-registered rule.** The design was frozen (`reports/scheduler_frozen.json`) and run once on the held-out candidate pool; the full record is in `SCHEDULER_RESULTS.md`. The full neural method beats the better fixed route at 2 of the 8 grid budgets (5 are required; RF 4, logistic 4, full without exploration 4; nothing reaches 5). It is behind at 100–200 assays (−9.4, −2.8) and ahead by about 3% from 400 (+5.8, +4.0, +7.4, +5.0 hits), with large seed-to-seed spread (at 600 assays the per-seed gain runs from −11 to +20). The earlier development-pool preview, where the neural method met the rule at 5 of 8, was optimistic and did not hold. What the gain is made of, at 800 extra assays (mean paired difference in hits; * = 95% interval excludes zero):

| effect | difference |
|---|---|
| retraining on revealed results (full − no retraining) | +16.2* |
| test selection with a frozen model (vs better fixed route) | −8.8* |
| adaptive first-assay choice (full − HepG2 always first) | +2.4 |
| exploration (full − no exploration) | −1.4* |
| partial-record learning (full − complete records only) | +3.2 |

The figure is `reports/figures/scheduler_candidate.png`. Batching costs something throughout: about 17 compounds have passed one assay and are waiting for the next batch at 100 assays, and about 10 at 800. The cost-ratio runs and the threshold grid never change the verdict: the full neural method reaches at most 4 of 8 in any setting, and a few diagnostic variants reaching 5 or 6 in single settings (full RF at cost 3:1 reaches 6) are what about 60 tabulated cells would produce by chance. The supportable claim is that active learning on partial records helps and adaptive test choice does not, which is what the headroom diagnostic predicts.

**R3 — Does the joint partial-observation model beat independent models? The evidence does not support it.** On static discrimination the independent RF wins (both-pass AUC 0.787 vs 0.769 and Brier 0.184 vs 0.190, `final_summary.json`). In the earlier fixed-route contrasts the joint network tended to be slightly ahead at small budgets. In the frozen scheduler comparison the neural variant meets the rule at 2 of 8 budgets against 4 each for RF and logistic, which are fit per endpoint on the same partial records; that is a count, not a paired test between them. Task B1 should compare joint and independent models paired and at matched budget, and test dependence *given structure*, since the marginal odds ratio cannot rule it out.

**Supporting finding — potency is a weak ranking signal on TCAMS.** A short, practically useful warning: do not prioritize TCAMS follow-ups by 3D7 potency. The top decile is enriched only 0.46–0.49× (worse than random) because potency anti-correlates with passing the cytotoxicity counterscreen; the lower deciles are roughly random.

---

## 6. Work remaining — three weeks

### Week A — Analysis and rigor
- **A1. Done.** `tcams/headroom.py` (kept out of `metrics.py`, which is hash-frozen), `python -m tcams.diagnose`, 13 passing tests. Design-set estimate fitted without candidate labels; candidate pool reported as held-out confirmation.
- **A2. Done.** The existing Week 2 and Week 3 results reproduce byte-for-byte on a fresh Linux environment (CPU torch 2.14.0, Python 3.14); `python -m tcams.contrasts` adds paired 95% intervals over the five seeds, and `python -m tcams.pool_bootstrap` adds scaffold-resampled pool-level intervals for the scheduler differences (wider; it holds trajectories fixed, an approximation).
- **A3. Done.** `python -m tcams.ceilings` adds oracle-order and oracle-ranking rows for random ranking at three cost ratios, validated against committed Week 2 cells. `python -m tcams.model_ceilings` adds the oracle order on the model's own ranking, the bound the scheduler is measured against (development pool first; candidate pool after the freeze, at three cost ratios).
- **A4. Done.** Cost ratios 1:3 and 3:1 and the threshold grid (Dd2 at 70 and 90, HepG2 at 10 and 30, 3D7 at 6.6) ran on the candidate pool under the freeze. The oracle bound had suggested asymmetric costs would not create headroom, and they did not: the order ceiling is 2–4% when Dd2 costs 3× and 3–7% when HepG2 does. None of the settings changes the primary verdict (`SCHEDULER_RESULTS.md`). A 3D7 cutoff of 6.0 was not run.

### Week B — Explanation and robustness
- **B0. Done.** `tcams/scheduler.py` was built to `SCHEDULER_PROTOCOL.md` (Amendments 1 and 2 and two addenda), validated, frozen, and run once on the candidate pool: the primary comparison, both cost ratios, the threshold grid and the model-ranked oracle ceilings. The success rule is not met (`SCHEDULER_RESULTS.md`). Every step exited with status 0, and all 1,920 candidate cells passed the invariant checks (no overspend, mispriced assay, duplicate assay, or test after a failure). Comparator 7 was built as an adaptation (`uncertainty_ucb`) and is indistinguishable from plain compound-only selection. A 3D7 cutoff of 6.0 was declared out of scope in Amendment 2 because it would need the hash-frozen `data.py` changed. Reporting code (`scheduler_report.py`, `figures_scheduler.py`) sits outside the frozen file.
- **B1. Done** (`python -m tcams.b1_dependence`, non-candidate data only, scaffold-grouped cross-validation). The joint network is not better than independent models: versus RF its joint log loss is +0.027 [0.010, 0.044] and Brier +0.011 [0.002, 0.021] (positive is worse), and versus logistic regression the differences are +0.001 [−0.012, 0.012] and −0.003 [−0.010, 0.003]. The outcomes are independent given structure: residual correlation −0.017 [−0.061, 0.028] (RF) and −0.008 [−0.052, 0.039] (logistic), and the product of independent probabilities misses the observed both-pass rate by −0.005 [−0.024, 0.014]. So the marginal odds ratio of about 1.17 reflects shared structure, and independent per-endpoint models already learn from partial records.
- **B2. Built into B0** as the `complete_only` policy. Development preview: learning from partial records beats complete-only learning by +9.6 to +22.4 hits at 600–1390 assays (significant at 600–1200). Needs the candidate-pool confirmation.
- **B3. Implemented** in `scheduler_report.py`: hits per assay and the share of each batch whose scaffold was already labelled, by round. Development preview for the full method: that share rises from about 0.45 in the first five batches to about 0.58 from batch 15, and hits per assay fall from about 0.33 to 0.27, so later rounds are no longer unfamiliar-family predictions, as the caveat said.
- **B4. Done** (`python -m tcams.b4_calibration`). Calibration does not degrade under selection: HepG2-first purchases (n = 3,033) have predicted 0.506 against observed 0.529 (ECE 0.034) and conditional second-assay probabilities are within 0.015; the model is mildly under-confident early (about −0.07) and converges by late rounds. The re-implemented loop was checked against the frozen trajectories for all five seeds. A small Dd2-first subset in late rounds (n = 293) is over-predicted by 0.14.

### Week C — Write-up
- **C1. Partly done.** What reproduces: the audit (byte-for-byte after line-ending normalization), the Week 2 and Week 3 results, the scheduler's reference routes (240 of 240 cells), and the frozen design (`require_frozen` passes after all post-run work). Not done: a single command that regenerates every table from the raw checksum; the commands are listed in `README.md` instead.
- **C2. Done for the main results.** `reports/figures/headroom_diagnostic.png` and `reports/figures/scheduler_candidate.png`. Calibration plots exist from the earlier prediction stage; none for the scheduler (see B4).
- **C3. Drafted** in `MANUSCRIPT.md`, leading with the diagnostic. A draft, not a submission: its closing comment block lists what the author must still verify.
- **C4. Done at search level, with limits.** A handful of web searches plus reading the sources that mattered. Findings: the first-assay rule is the classical series-system ordering rule (Ünlüyurt 2025), so it cannot be claimed as new; no study found that combines a public antimalarial hit-confirmation replay, partial-record learning, per-test scheduling and a pre-registered success rule; the closest cost-aware acquisition work (POCA, Neporozhnii et al., Bi et al.) addresses different problems. This is not a systematic review. The diagnostic's novelty claim should stay modest: a practical data-only check specialized to screening cascades, resting on classical sequential-testing results.

---

## 7. Risks and honesty requirements

- **Novelty of the diagnostic is unverified.** Active feature acquisition and cost-sensitive sequential testing are established fields. Do the §6 C4 search before claiming the diagnostic is new; the honest fallback is "a practical pre-build check specialized to screening cascades," which is still useful.
- **Not scooped, as far as checked.** arXiv:2607.27651 ("Held-out evidence resolves follow-up measurement decisions in biological screens") is adjacent — it also charges information costs — but it tests whether to *adopt* a learned rule rather than choosing which assay to run, uses Cell Painting / LINCS / CTRP rather than malaria data, and does not do partial-label learning. Cite it; it does not pre-empt this work.
- **Negative results need tighter statistics than positive ones.** An underpowered null is not a finding. Seeds, paired tests and confidence intervals are mandatory, and the oracle rows are what turn "no difference" into "no difference, and here is the ceiling that explains it."
- **Scope honestly.** Findings apply to the TCAMS eligible pool, a hit-enriched selected set, with two single-concentration assays and assumed costs. Dd2 single-point inhibition does not support resistance claims; HepG2 is not a safety claim.
- **Do not oversell the diagnostic.** It bounds what is achievable; it does not prove a scheduler is useless in general.
- **One dataset, one pool, five seeds that share it.** The null may not transfer, and the intervals ignore pool-sampling variability. Read it as "not shown to help here", with the decomposition as the reason, not as a general result.
- **The pool was not unread.** Earlier fixed-route runs and oracle ceilings had read candidate outcomes through the simulator, which `SCHEDULER_PROTOCOL.md` discloses. No adaptive scheduler had touched it, and the design was frozen before the first run.

---

## 8. Publication targets

Realistic: *Journal of Cheminformatics*, *J. Chem. Inf. Model.*, or an ML-for-molecules workshop (NeurIPS AI4Science, ICLR MLDD). All three accept benchmark and negative-results papers with released code. With one collection and a pre-registered null, a workshop or short paper is the realistic target.

---

## 9. Immediate next steps

Done: the working tree, the source checksum, the diagnostic, the paired and pool-level intervals, the oracle ceilings, the scheduler, the freeze, the candidate run, the joint-versus-independent test, the calibration check (B4), the literature check at search level, the figures, and a manuscript draft.

1. **Author checks listed at the end of `MANUSCRIPT.md`:** find who the classical ordering rule is credited to, read the three works seen only as search results, and complete the Nature reference.
2. **A single regeneration command** (task C1), if the paper is submitted with an artifact.
