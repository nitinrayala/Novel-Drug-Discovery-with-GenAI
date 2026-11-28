"""Fit release models on all available follow-up labels without a test split."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from .data import features, sha256, write_json
from .model import Config, Ensemble, IndependentBaseline, fit_member


def fit_full(root: Path):
    if not torch.cuda.is_available():
        raise RuntimeError("Full-data training requires a visible CUDA GPU")

    output = root / "artifacts/full_dataset"
    manifest = output / "model_manifest.json"
    if manifest.exists():
        raise FileExistsError(f"Move the completed run before refitting: {output}")

    source = root / "data/processed/cleaned_compounds.csv"
    table = pd.read_csv(source)
    assays = table[["PCT_INHB_DD2", "PCT_INHIB_HEPG2"]]
    observed = assays.notna().to_numpy()
    active = observed.any(axis=1)
    potency = table.loc[active, "pXC50_3D7"]
    median = float(potency.median())
    x = features(table.loc[active, "canonical_smiles"].tolist(), potency.fillna(median).to_numpy())
    labels = np.column_stack([assays.iloc[:, 0].ge(80), assays.iloc[:, 1].le(20)]).astype(np.int64)[active]
    mask = observed[active]
    development = json.loads((root / "reports/development_summary.json").read_text())
    config = Config(**development["config"])
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "data_sha256": sha256(source),
        "unique_structures": len(table),
        "training_count": int(active.sum()),
        "complete_labels": int(mask.all(axis=1).sum()),
        "partial_labels": int((mask.sum(axis=1) == 1).sum()),
        "dd2_labels": int(mask[:, 0].sum()),
        "hepg2_labels": int(mask[:, 1].sum()),
        "unlabelled_excluded": int((~active).sum()),
        "imputed_potency_count": int(potency.isna().sum()),
        "imputed_potency_median": median,
        "device": torch.cuda.get_device_name(0),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "calibration": "none",
        "evaluation": "none; previous holdout is in training",
    }
    print(metadata, flush=True)
    checkpoints = []
    for seed in (11, 23, 37, 53, 71):
        members = []
        for offset in (0, 1000, 2000):
            member, history = fit_member(x, labels, mask, config, seed + offset, device="cuda")
            members.append(member)
            print(f"CUDA member {seed + offset}: final training NLL {history[-1]['train_nll']:.4f}", flush=True)
        checkpoint = f"neural_seed{seed}.pt"
        Ensemble(members).save(output / checkpoint, metadata=metadata | {"seed": seed})
        checkpoints.append(checkpoint)

    baselines = {}
    with threadpool_limits(limits=2):
        for kind, strength in development["baseline_settings"].items():
            baseline = IndependentBaseline(kind, strength, seed=11).fit(x, labels, mask)
            name = f"{kind}.joblib"
            joblib.dump(baseline, output / name)
            baselines[kind] = name
            print(f"Saved CPU baseline {kind}", flush=True)
    write_json(manifest, {
        "format_version": 1,
        "checkpoints": checkpoints,
        "baselines": baselines,
        "training": metadata,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    fit_full(parser.parse_args().root)
