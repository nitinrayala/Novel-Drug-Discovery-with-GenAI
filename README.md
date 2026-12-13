# TCAMS joint Dd2 / HepG2 neural network

One small network estimates four outcomes: both fail, only HepG2 passes, only Dd2
passes, and both pass. It takes 2,048 Morgan fingerprint bits plus known 3D7
potency. It can learn from one or two observed follow-up tests per compound.

The project implements the **first prediction stage** of
`Malarial_drug_prediction_updated_1.pdf`. The later budget-aware scheduler and full
research benchmark are separate stages. Read [PROTOCOL.md](PROTOCOL.md) for frozen
thresholds, chemical standardization, splits, model selection and evaluation rules.
After evaluation, [reports/MODEL_CARD.md](reports/MODEL_CARD.md) contains actual
performance, limitations and figures. No inference result is clinical safety advice.

## Use the trained model (PowerShell)

The local `.venv` contains the dependencies. The trained model is represented by
`artifacts/model_manifest.json` and its five checkpoint files. Keep them together.

Create a CSV with columns `SMILES` and `pXC50_3D7` (additional ID columns are kept):

```powershell
.venv/Scripts/python -m tcams.predict --input your_compounds.csv --output predictions.csv
```

Each output row contains four joint probabilities, two marginal pass probabilities,
and the probability of passing the remaining test conditional on the first passing.
`both_pass_between_seed_std` measures variation across trained ensembles; it is
not a validated confidence interval. Rows below potency 6.3 are flagged outside
the evaluated eligibility population. Invalid structures and missing/nonfinite
potency values are rejected rather than silently imputed.

## Reproduce from a fresh checkout

Python 3.11+; this run uses Python 3.13 on CPU. No paid API or GPU required.
Do not delete existing results to rerun experiments: use a fresh project copy.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-lock.txt
.venv/Scripts/python -m tcams.data
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m tcams.experiment tune
.venv/Scripts/python -m tcams.experiment partial
# Inspect reports/development_summary.json before freezing choices.
.venv/Scripts/python -m tcams.experiment freeze
.venv/Scripts/python -m tcams.experiment evaluate
.venv/Scripts/python -m tcams.report
.venv/Scripts/python -m tcams.verify
```

Data preparation downloads the official EMBL-EBI GSK contributed table only if
absent. Provenance records its URL, timestamp and SHA-256. Cleaned data, duplicate
audit, fixed split assignments and feature arrays go to `data/processed/`.
Cached training configurations and completed final runs can resume after an
interruption. Changing the frozen protocol or dataset invalidates evaluation.
Training never uses candidate labels for epoch or hyperparameter selection.

## Full-data CUDA fit

With CUDA-enabled PyTorch and the processed tables available, run
`python -m tcams.fit_full`. The command fits five joint ensembles on CUDA and
fits the scikit-learn random forest and logistic baselines on CPU. It writes to
`artifacts/full_dataset/`. It uses all unique compounds with at least one
observed follow-up assay, including compounds below the replay potency cutoff.
Missing 3D7 potency is median-imputed during fitting. CSV inference still
requires finite 3D7 potency.

Use `--manifest artifacts/full_dataset/model_manifest.json` with
`tcams.predict` to select the full-data neural models. Their probabilities are
uncalibrated. The earlier held-out candidates are included in this fit, so use
separately trained models for replay and independent evaluation.

## v2: improved predictor (see PROTOCOL_V2.md)

Held-out Dd2 AUC 0.735 -> 0.826, HepG2 AUC 0.767 -> 0.853, joint Brier 0.589 -> 0.486
(full tables, CV ladder and paired bootstrap in `reports/v2/V2_RESULTS.md` / `.pdf`).
Reproduce after `tcams.data` (about 2-3 hours on CPU):

```powershell
.venv/Scripts/python -m tcams.v2 features   # pool, count fingerprints, descriptors
.venv/Scripts/python -m tcams.v2 search     # CV hyperparameter search, then freezes choices
.venv/Scripts/python -m tcams.v2 ladder     # CV ablation ladder, ensemble temperature
.venv/Scripts/python -m tcams.v2 final      # one-time candidate scoring
.venv/Scripts/python -m tcams.v2_report     # figures, markdown, PDF
.venv/Scripts/python -m pytest -q tests/test_v2.py
```

## Replay, scheduler and analysis stages

These follow the prediction stage. The plan and current status are in
[RESEARCH_PLAN.md](RESEARCH_PLAN.md); the frozen rules are in
[REPLAY_PROTOCOL.md](REPLAY_PROTOCOL.md) and [SCHEDULER_PROTOCOL.md](SCHEDULER_PROTOCOL.md)
(including its dated amendments). Run from the project root after `tcams.data`.

```bash
python -m tcams.diagnose         # headroom bounds; design set fitted without candidate labels
python -m tcams.replay           # Week 2 fixed routes (random and potency ranking)
python -m tcams.routes           # Week 3 model-ranked fixed routes
python -m tcams.ceilings         # oracle ordering / ranking ceilings, random ranking
python -m tcams.contrasts        # paired seed-level intervals over the saved route results
python -m tcams.scheduler run --pool development   # adaptive scheduler, debugging pool only
python -m tcams.model_ceilings --pool development  # oracle ordering on the model's own ranking
python -m tcams.scheduler_report --pool development  # effect decomposition, early vs late rounds, backlog
python -m tcams.figures_scheduler --pool candidate   # reports/figures/scheduler_candidate.png
python -m tcams.figures_headroom                     # reports/figures/headroom_diagnostic.png
python -m tcams.pool_bootstrap                       # pool-level (scaffold-resampled) intervals; needs the freeze
python -m tcams.b1_dependence                        # joint vs independent models, non-candidate data only
python -m tcams.b4_calibration                       # calibration under selection; needs the freeze
```

The design was frozen and run once on the candidate pool; the pre-registered success rule is
not met. The full record is in [SCHEDULER_RESULTS.md](SCHEDULER_RESULTS.md).

The candidate pool is held by the evaluator. `scheduler run --pool candidate` and
`model_ceilings --pool candidate` refuse unless `python -m tcams.scheduler freeze` has
recorded hashes of the scheduler, the protocol and the development summary, and none has
changed since. Development-pool numbers are optimistic (the model configuration was chosen
on that data) and are not evidence.

**Linux or macOS.** The audit was produced on Windows, so the raw hash of
`data/processed/eligible_compounds.csv` differs by line endings only; `tcams/integrity.py`
accepts either. `python -m tcams.data` rewrites `reports/data_audit.json`, so
`git restore reports/data_audit.json` afterwards. If `python -m venv` fails for lack of
`ensurepip`, use `uv venv`. Install the CPU build of torch rather than the full lock file, which
pulls several gigabytes of CUDA libraries:

```bash
uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
```

Code covered by the frozen-implementation hashes in `tcams/experiment.py` (`data.py`,
`model.py`, `metrics.py`, `experiment.py`) and `PROTOCOL.md` must not be edited; new analysis
goes in new modules.

## Code map

- `tcams/data.py`: download, chemistry rules, duplicate audit, fingerprints, splits.
- `tcams/model.py`: joint network, partial-label likelihood, ensembles, calibration,
  baselines, checkpoint serialization and conditional probabilities.
- `tcams/experiment.py`: development selection, missing-label diagnostic, frozen
  evaluation across five seeds and three labelled training sizes.
- `tcams/predict.py`: inference from a CSV using saved models.
- `tcams/metrics.py`, `tcams/report.py`: probability metrics, scaffold bootstrap
  intervals, learning curves, reliability plots and model card.
- `tcams/verify.py`: recompute features, check checkpoint training/calibration
  provenance, and reproduce every held-out prediction through the inference API.
- `tcams/replay.py`, `tcams/routes.py`: the assay-reveal simulator and fixed-route baselines.
- `tcams/headroom.py`, `tcams/diagnose.py`: pre-build bounds on what scheduling can add.
- `tcams/ceilings.py`, `tcams/model_ceilings.py`: oracle upper bounds run through the simulator.
- `tcams/contrasts.py`: paired seed-level differences with t intervals.
- `tcams/scheduler.py`: the adaptive scheduler, its comparators, success criterion and freeze gate.
- `tcams/integrity.py`: line-ending-tolerant checksums.
- `tcams/b1_dependence.py`, `tcams/b4_calibration.py`, `tcams/pool_bootstrap.py`: joint-versus-independent test,
  calibration under selection, and pool-level intervals.
- `tcams/figures_headroom.py`, `tcams/figures_scheduler.py`: the two result figures.
- `MANUSCRIPT.md`: the paper draft; `SCHEDULER_RESULTS.md`: the frozen-run record.
- `tests/`: mathematical, leakage, data-partition, checkpoint, simulator and scheduler checks.

Large raw data, feature arrays, virtual environment and binary model artifacts are
ignored by Git but remain available locally. Reports, protocol, provenance, source
and dependency versions are kept as small reviewable artifacts.

## Interpretation

Dd2 >=80% and HepG2 <=20% are computational pass definitions. HepG2 is a cell-line
counterscreen, not human safety; Dd2 here is single-concentration inhibition, not a
matched potency ratio. This dataset is enriched for initial antimalarial hits.
Validation does not establish accuracy for arbitrary molecules, prospective
experiments or other datasets. Scaffold separation and calibration are measured
controls, not guarantees. Subsequent scheduler work must count the costs of all
training/calibration labels and compare matched budgets fairly.

Data source: [ChEMBL-NTD GSK TCAMS deposition](https://chembl.gitbook.io/chembl-ntd/downloads/deposited-set-1-gsk-tcams-dataset-20th-may-2010),
CC0; [Gamo et al., Nature (2010)](https://doi.org/10.1038/nature09107).
