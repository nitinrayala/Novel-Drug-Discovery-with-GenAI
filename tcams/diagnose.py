"""Run the pre-build headroom diagnostic and write reports/headroom.json.

The design estimate uses only non-candidate partitions, so it is available before the
evaluation labels are read. The candidate pool is reported beside it as a held-out
confirmation of whether the bound transfers. See tcams/headroom.py for the definitions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .data import write_json
from .headroom import split_report
from .integrity import matches_recorded_hash


def diagnose(root: Path) -> dict:
    source = root / "data/processed/eligible_compounds.csv"
    audit = json.loads((root / "reports/data_audit.json").read_text())
    if not matches_recorded_hash(source, audit["eligible_sha256"]):
        raise ValueError("Eligible table differs from the verified split")
    table = pd.read_csv(source, keep_default_na=False)
    result = {"eligible_sha256": audit["eligible_sha256"], **split_report(table)}
    write_json(root / "reports/headroom.json", result)
    return result


def _line(label, report, name):
    s = report["scenarios"][name]
    dep, ci = s["dependence"], s["dependence"]["odds_ratio_ci95"]
    return (f"  {label:<9}{report['rows']:>6}  {s['best_fixed_route']:<12}"
            f"{s['order_headroom']:>8.1%}{s['ranking_headroom']:>9.2f}x"
            f"{dep['odds_ratio']:>8.2f}  [{ci[0]:.2f}, {ci[1]:.2f}]")


def summarize(result: dict) -> str:
    out = []
    for name in result["design"]["scenarios"]:
        out += [f"[costs {name}]",
                f"  {'pool':<9}{'rows':>6}  {'best fixed':<12}{'order':>8}{'ranking':>10}{'OR':>8}  95% CI",
                _line("design", result["design"], name),
                _line("candidate", result["candidate"], name),
                _line("all", result["all"], name), ""]
    out.append("Potency ranking, hit-rate enrichment over the pool base rate:")
    for label in ("design", "candidate"):
        e = result[label]["potency_enrichment"]
        cells = "  ".join(f"top {l['fraction']:.0%}: {l['enrichment']:.2f}x" for l in e["levels"])
        out.append(f"  {label:<9} base {e['base_rate']:.1%}   {cells}")
    out += ["", f"design partitions: {', '.join(result['design']['partitions'])}",
            "design = fitted without candidate labels; candidate = held-out confirmation."]
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--json", action="store_true", help="print the raw report")
    args = parser.parse_args()
    report = diagnose(args.root)
    print(json.dumps(report, indent=2) if args.json else summarize(report))
