"""Regenerate v2 figures, markdown results and PDF strictly from the saved outputs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "tmp/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

V1, FINAL, RF1 = "v1 final model (reported earlier)", "L5 ensemble, CV-calibrated (final v2)", "v1 random forest (reported earlier)"
BLUE, GREEN, GREY, ORANGE = "#1463b4", "#21845c", "#777777", "#c4571d"


def fmt(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def build(root: Path):
    d = root / "reports/v2"
    fm = pd.read_csv(d / "final_metrics.csv").set_index("model")
    cv = pd.read_csv(d / "cv_ladder.csv")
    frozen = json.loads((root / "artifacts/v2/frozen_v2.json").read_text())
    z = np.load(d / "candidate_predictions.npz", allow_pickle=True)
    names = list(z["names"])
    preds = {n: z[f"p{i}"] for i, n in enumerate(names)}
    y = z["y"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})

    # ---- CV ladder (non-candidate data; mean over two repeats of 5 scaffold-grouped folds)
    order = list(dict.fromkeys(cv.rung))
    lad = cv.groupby("rung")[["dd2_auc", "hepg2_auc", "both_auc", "both_top20_enrichment", "joint_brier", "joint_log_loss"]].mean().loc[order]
    sd = cv.groupby("rung")[["dd2_auc", "hepg2_auc", "joint_log_loss"]].std().loc[order]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    for ax, col, title in zip(axes, ["dd2_auc", "hepg2_auc", "both_auc"], ["Dd2 AUC", "HepG2 AUC", "Both-pass AUC"]):
        ax.barh(range(len(order)), lad[col], color=[GREY if "L0" in r else BLUE if "ensemble" not in r else ORANGE for r in order])
        ax.set_xlim(lad[col].min() - .05, lad[col].max() + .02)
        for i, v in enumerate(lad[col]):
            ax.text(v + .002, i, f"{v:.3f}", va="center", fontsize=8)
        ax.set_title(title)
    axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels(order, fontsize=8); axes[0].invert_yaxis()
    fig.suptitle("Cross-validation ladder: each step adds one change (scaffold-grouped 5-fold x 2 repeats, non-candidate data)")
    fig.tight_layout(); fig.savefig(d / "cv_ladder.png"); plt.close(fig)

    # ---- held-out ROC
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, ep, cols, k in zip(axes, ["Dd2", "HepG2"], [[2, 3], [1, 3]], [0, 1]):
        for n, c, lab in [(V1, GREY, "v1 neural network"), (RF1, GREEN, "v1 random forest"), (FINAL, ORANGE, "v2 ensemble")]:
            p = preds[n][:, cols].sum(1)
            f, t, _ = roc_curve(y[:, k], p)
            auc = fm.loc[n, f"{ep.lower()}_auc"]
            ax.plot(f, t, color=c, lw=2, label=f"{lab} ({auc:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="#aaa"); ax.set_title(f"{ep} held-out scaffold families")
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(d / "heldout_roc_v2.png"); plt.close(fig)

    # ---- held-out reliability for final model
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, ep, target, p in [(axes[0], "Dd2", y[:, 0], preds[FINAL][:, [2, 3]].sum(1)), (axes[1], "HepG2", y[:, 1], preds[FINAL][:, [1, 3]].sum(1)), (axes[2], "Both pass", (2 * y[:, 0] + y[:, 1] == 3).astype(int), preds[FINAL][:, 3])]:
        fr, mp = calibration_curve(target, p, n_bins=8, strategy="quantile")
        ax.plot(mp, fr, "o-", color=ORANGE); ax.plot([0, 1], [0, 1], "--", color="#aaa")
        ax.set_title(ep); ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed frequency")
    fig.suptitle("v2 ensemble reliability on held-out families (descriptive)")
    fig.tight_layout(); fig.savefig(d / "reliability_v2.png"); plt.close(fig)

    # ---- before/after summary with paired bootstrap CIs
    keys = [("dd2_auc", "Dd2 AUC"), ("hepg2_auc", "HepG2 AUC"), ("both_auc", "Both-pass AUC"), ("both_top20_enrichment", "Top-20% enrichment")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, (k, t) in zip(axes, keys):
        vals = [fm.loc[V1, k], fm.loc[RF1, k], fm.loc[FINAL, k]]
        ax.bar(["v1 NN", "v1 RF", "v2"], vals, color=[GREY, GREEN, ORANGE])
        ax.set_ylim(min(vals) * .85, max(vals) * 1.06); ax.set_title(t)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}" if "auc" in k else f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("Held-out candidate families (695 compounds): before vs after")
    fig.tight_layout(); fig.savefig(d / "before_after.png"); plt.close(fig)

    # ---- markdown
    L = []
    L.append("# v2 results: improved joint Dd2 / HepG2 predictor\n")
    L.append("Everything below is generated from `reports/v2/*.csv|json` by `python -m tcams.v2_report`.\n")
    L.append("## Held-out evaluation (695 candidates, 400 scaffold families; scored once, after freezing)\n")
    L.append("| Model | Dd2 AUC | HepG2 AUC | Both-pass AUC | Joint Brier (lower) | Top-20% precision | Enrichment |\n|---|---:|---:|---:|---:|---:|---:|")
    for n in [i for i in fm.index if i != "Training class frequencies"]:
        r = fm.loc[n]
        L.append(f"| {n} | {fmt(r.dd2_auc)} | {fmt(r.hepg2_auc)} | {fmt(r.both_auc)} | {fmt(r.joint_brier)} | {r.both_top20_precision*100:.1f}% | {fmt(r.both_top20_enrichment, 2)}x |")
    L.append("\n## Paired scaffold-cluster bootstrap: v2 minus v1 (1,000 replicates, 95% interval)\n")
    L.append("Same resampled scaffold families for both models. Intervals excluding zero are marked *. Positive is better except for Brier.\n")
    from .metrics import metrics as _m
    rng = np.random.default_rng(8402)
    groups = z["groups"]; uniq = np.unique(groups); members = [np.flatnonzero(groups == g) for g in uniq]
    cmp_rows = []
    for ref in [V1, RF1]:
        draws = {k: [] for k, _ in keys + [("joint_brier", "")]}
        for _ in range(1000):
            idx = np.concatenate([members[i] for i in rng.integers(len(uniq), size=len(uniq))])
            a_, b_ = _m(y[idx], preds[FINAL][idx]), _m(y[idx], preds[ref][idx])
            for k in draws:
                draws[k].append(a_[k] - b_[k])
        for k, t in keys + [("joint_brier", "Joint Brier")]:
            lo, hi = np.quantile(draws[k], [.025, .975])
            cmp_rows.append({"reference": ref, "metric": k, "difference": fm.loc[FINAL, k] - fm.loc[ref, k], "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0)})
    cmpdf = pd.DataFrame(cmp_rows); cmpdf.to_csv(d / "paired_final_vs_v1.csv", index=False)
    L.append("| Reference | Metric | Difference | 95% interval |\n|---|---|---:|---|")
    for r in cmp_rows:
        L.append(f"| {r['reference']} | {r['metric']} | {r['difference']:+.3f}{'*' if r['excludes_zero'] else ''} | [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] |")
    L.append("\n## Cross-validation ladder (non-candidate data; mean of 2 repeats x 5 scaffold-grouped folds)\n")
    L.append("| Step | Dd2 AUC | HepG2 AUC | Both AUC | Joint log loss | Joint Brier | Enrichment |\n|---|---:|---:|---:|---:|---:|---:|")
    for n in order:
        r = lad.loc[n]
        L.append(f"| {n} | {fmt(r.dd2_auc)} | {fmt(r.hepg2_auc)} | {fmt(r.both_auc)} | {fmt(r.joint_log_loss)} | {fmt(r.joint_brier)} | {fmt(r.both_top20_enrichment,2)}x |")
    L.append("\n## Frozen choices\n```json\n" + json.dumps(frozen["specs"], indent=1) + "\n```\n")
    L.append(f"Ensemble: equal-weight mean of the tuned network, random forest and gradient boosting; temperature {frozen['ensemble_temperature_from_cv']:.3f} fitted on out-of-fold CV predictions only.\n")
    (d / "V2_RESULTS.md").write_text("\n".join(L), encoding="utf-8")

    # ---- PDF
    with PdfPages(d / "V2_RESULTS.pdf") as pdf:
        fig = plt.figure(figsize=(8.27, 11.69)); fig.patch.set_facecolor("white")
        fig.text(.07, .95, "Improved antimalarial hit predictor", fontsize=20, weight="bold", color="#0e2a40")
        fig.text(.07, .92, "Held-out evaluation: 695 compounds in unseen scaffold families, scored once after all choices were frozen.", fontsize=9)
        tiles = [("Dd2 AUC", "dd2_auc", 3), ("HepG2 AUC", "hepg2_auc", 3), ("Top-20% precision", "both_top20_precision", 1), ("Enrichment", "both_top20_enrichment", 2)]
        for i, (t, k, dd) in enumerate(tiles):
            a, b = fm.loc[V1, k], fm.loc[FINAL, k]
            s = (lambda v: f"{v*100:.1f}%") if k == "both_top20_precision" else (lambda v: f"{v:.{dd}f}" + ("x" if "enrich" in k else ""))
            fig.text(.07 + i * .225, .855, s(b), fontsize=22, weight="bold", color=ORANGE)
            fig.text(.07 + i * .225, .835, t, fontsize=9)
            fig.text(.07 + i * .225, .82, f"was {s(a)} (v1)", fontsize=8, color=GREY)
        ax = fig.add_axes([.07, .47, .86, .3]); ax.axis("off")
        rows = [[n.replace(" (reported earlier)", ""), fmt(fm.loc[n, "dd2_auc"]), fmt(fm.loc[n, "hepg2_auc"]), fmt(fm.loc[n, "joint_brier"]), f"{fm.loc[n,'both_top20_precision']*100:.1f}%"] for n in fm.index if (not n.startswith("L3") or "ensemble" in n) and n != "Training class frequencies"]
        tb = ax.table(cellText=rows, colLabels=["Model", "Dd2 AUC", "HepG2 AUC", "Joint Brier", "Top-20% prec."], loc="upper center", cellLoc="left", colWidths=[.46, .13, .13, .14, .14])
        tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.5)
        txt = ("What changed: (1) trained on ~12,000 compounds instead of 1,215 by using lower-potency screening compounds that were "
               "previously discarded, with scaffold-disjointness from the held-out set enforced; (2) richer inputs (count fingerprints + 207 physicochemical "
               "descriptors); (3) hyperparameters chosen by scaffold-grouped cross-validation, not one small split; (4) an ensemble of a neural network, random forest and gradient boosting. "
               "Labels, thresholds and metric code are unchanged. The held-out set was already used once to report v1, so it is not a pristine test; it was not used for any v2 decision. "
               "Caveats: the tuned random forest alone matches or beats the ensemble on HepG2 AUC and top-20% precision on this set (the ensemble was declared before seeing held-out results and is kept); "
               "top-20% enrichment gains are within noise; intervals cover test-set sampling only. Downstream scheduler results were not re-run with the v2 model.")
        fig.text(.07, .58, txt, fontsize=8.5, wrap=True, va="top")
        import textwrap
        fig.texts[-1].set_text("\n".join(textwrap.wrap(txt, 120)))
        pdf.savefig(fig); plt.close(fig)
        for f in ["before_after.png", "cv_ladder.png", "heldout_roc_v2.png", "reliability_v2.png"]:
            fig = plt.figure(figsize=(11.69, 6)); img = plt.imread(d / f)
            ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img); ax.axis("off"); pdf.savefig(fig); plt.close(fig)
    print("wrote", d / "V2_RESULTS.md", d / "V2_RESULTS.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", type=Path, default=Path("."))
    build(ap.parse_args().root)
