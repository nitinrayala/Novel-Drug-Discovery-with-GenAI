"""Pre-build headroom diagnostics: what adaptive assay scheduling could deliver at best.

Everything here reads recorded pass/fail outcomes only and trains nothing. It lives
in its own module on purpose: metrics.py is covered by the frozen-implementation
hashes in experiment.py, so editing it would invalidate the frozen evaluation.

Three bounds, each computable before any scheduler is built:
  order_headroom    share of the best fixed route's spend that perfect test ordering
                    could save. Caps the gain from choosing which assay runs first.
  odds_ratio        association between the two outcomes. Near one, learning one
                    result tells you almost nothing about the other.
  ranking_headroom  cost per hit of a random ranking under the best fixed order,
                    divided by the cost per hit of testing only true hits. How much
                    is available to compound selection rather than to ordering.

Limit worth stating: the odds ratio here is *marginal*. Outcomes can look independent
overall yet be dependent given molecular structure, so a ratio near one is evidence
against a joint model, not proof. The joint-versus-independent model comparison is
the decisive test (RESEARCH_PLAN task B1).
"""
from __future__ import annotations

import numpy as np

DESIGN_PARTITIONS_EXCLUDE = ("candidate",)
# Prespecified sensitivity scenarios (protocol): assumed cost ratios, not laboratory prices.
COST_RATIOS = ((1.0, 1.0), (1.0, 3.0), (3.0, 1.0))


def _binary_pair(dd2_pass, hepg2_pass):
    d = np.asarray(dd2_pass, dtype=int)
    h = np.asarray(hepg2_pass, dtype=int)
    if d.shape != h.shape or d.ndim != 1:
        raise ValueError("Outcome arrays must be aligned and one-dimensional")
    if not (np.isin(d, (0, 1)).all() and np.isin(h, (0, 1)).all()):
        raise ValueError("Outcomes must be binary pass/fail indicators")
    return d, h


def route_costs(dd2_pass, hepg2_pass, cost_dd2=1.0, cost_hepg2=1.0):
    """Assay spend to resolve every compound under each fixed order and under an oracle.

    A compound is abandoned at its first failure, so a confirmed compound always costs
    both assays while a rejected one costs only the assays run before the failure.
    The oracle knows each outcome in advance and runs the failing assay first; when
    both fail it runs the cheaper one. No real policy can spend less.
    """
    d, h = _binary_pair(dd2_pass, hepg2_pass)
    confirmed = (d == 1) & (h == 1)
    per_compound = np.where(
        confirmed, cost_dd2 + cost_hepg2,
        np.where((d == 0) & (h == 1), cost_dd2,
                 np.where((d == 1) & (h == 0), cost_hepg2, min(cost_dd2, cost_hepg2))))
    return {
        "compounds": len(d),
        "confirmed": int(confirmed.sum()),
        "dd2_pass": int(d.sum()),
        "hepg2_pass": int(h.sum()),
        "cost_dd2": float(cost_dd2),
        "cost_hepg2": float(cost_hepg2),
        "buy_both_always": float(len(d) * (cost_dd2 + cost_hepg2)),
        "dd2_first": float(len(d) * cost_dd2 + int(d.sum()) * cost_hepg2),
        "hepg2_first": float(len(d) * cost_hepg2 + int(h.sum()) * cost_dd2),
        "oracle_order": float(per_compound.sum()),
    }


def outcome_dependence(dd2_pass, hepg2_pass):
    """Association between the two outcomes, with a Woolf 95% interval on the odds ratio."""
    d, h = _binary_pair(dd2_pass, hepg2_pass)
    a = int(np.sum((d == 1) & (h == 1)))
    b = int(np.sum((d == 1) & (h == 0)))
    c = int(np.sum((d == 0) & (h == 1)))
    e = int(np.sum((d == 0) & (h == 0)))
    cells = np.array([a, b, c, e], dtype=float)
    # Haldane-Anscombe correction keeps the estimate finite when a cell is empty.
    adjusted = cells + 0.5 if (cells == 0).any() else cells
    log_or = float(np.log(adjusted[0] * adjusted[3] / (adjusted[1] * adjusted[2])))
    se = float(np.sqrt(np.sum(1.0 / adjusted)))
    return {
        "table": {"dd2_pass_hepg2_pass": a, "dd2_pass_hepg2_fail": b,
                  "dd2_fail_hepg2_pass": c, "dd2_fail_hepg2_fail": e},
        "p_hepg2_given_dd2_pass": float(a / (a + b)) if a + b else None,
        "p_hepg2_given_dd2_fail": float(c / (c + e)) if c + e else None,
        "p_hepg2_marginal": float((a + c) / len(d)) if len(d) else None,
        "odds_ratio": float(np.exp(log_or)),
        "odds_ratio_ci95": [float(np.exp(log_or - 1.959964 * se)),
                            float(np.exp(log_or + 1.959964 * se))],
        "haldane_corrected": bool((cells == 0).any()),
    }


def headroom_report(dd2_pass, hepg2_pass, cost_dd2=1.0, cost_hepg2=1.0):
    """The three bounds for one pool at one cost ratio."""
    costs = route_costs(dd2_pass, hepg2_pass, cost_dd2, cost_hepg2)
    dependence = outcome_dependence(dd2_pass, hepg2_pass)
    best_fixed = min(costs["dd2_first"], costs["hepg2_first"])
    confirmed = costs["confirmed"]
    perfect_per_hit = cost_dd2 + cost_hepg2
    return {
        "costs": costs,
        "dependence": dependence,
        "best_fixed_route": "dd2_first" if costs["dd2_first"] <= costs["hepg2_first"] else "hepg2_first",
        "best_fixed_cost": best_fixed,
        "order_headroom": float((best_fixed - costs["oracle_order"]) / best_fixed) if best_fixed else None,
        "order_headroom_assays": float(best_fixed - costs["oracle_order"]),
        "cost_per_hit_best_fixed": float(best_fixed / confirmed) if confirmed else None,
        "cost_per_hit_oracle_order": float(costs["oracle_order"] / confirmed) if confirmed else None,
        "cost_per_hit_perfect_ranking": float(perfect_per_hit),
        "ranking_headroom": float(best_fixed / confirmed / perfect_per_hit) if confirmed else None,
    }


def potency_enrichment(potency, dd2_pass, hepg2_pass, fractions=(.1, .25, .5)):
    """Hit-rate enrichment from ranking on the already-paid 3D7 potency column.

    Enrichment below one means the free signal is worse than random, so a potency-ranked
    baseline is a straw man rather than a strong comparator.
    """
    d, h = _binary_pair(dd2_pass, hepg2_pass)
    potency = np.asarray(potency, dtype=float)
    if potency.shape != d.shape:
        raise ValueError("Potency must align with the outcomes")
    confirmed = (d == 1) & (h == 1)
    base = float(confirmed.mean()) if len(confirmed) else 0.0
    # A stable sort keeps ties in table order, which carries no outcome information.
    order = np.argsort(-potency, kind="stable")
    levels = []
    for fraction in fractions:
        k = max(1, int(np.ceil(len(potency) * fraction)))
        precision = float(confirmed[order[:k]].mean())
        levels.append({"fraction": float(fraction), "selected": k,
                       "hits": int(confirmed[order[:k]].sum()), "precision": precision,
                       "enrichment": float(precision / base) if base else None})
    return {"base_rate": base, "levels": levels}


def pool_report(frame, cost_ratios=COST_RATIOS):
    """Full diagnostic for one pool: every cost scenario plus the potency check."""
    d, h = frame.dd2_pass.to_numpy(), frame.hepg2_pass.to_numpy()
    return {
        "rows": int(len(frame)),
        "scenarios": {f"dd2_{cd:g}_hepg2_{ch:g}": headroom_report(d, h, cd, ch) for cd, ch in cost_ratios},
        "potency_enrichment": potency_enrichment(frame.pXC50_3D7.to_numpy(), d, h),
    }


def split_report(table, cost_ratios=COST_RATIOS):
    """Diagnostic fitted without candidate labels, then read on the candidate pool.

    `design` uses every partition except the candidate pool, so it can be computed
    before the evaluation labels are touched. `candidate` is the held-out confirmation:
    a diagnostic that is any use should land close to it. `all` is context only.
    """
    in_design = ~table.partition.isin(DESIGN_PARTITIONS_EXCLUDE)
    if not in_design.any() or in_design.all():
        raise ValueError("Table needs both candidate and non-candidate partitions")
    return {
        "design": {**pool_report(table[in_design], cost_ratios),
                   "partitions": sorted(table.loc[in_design, "partition"].unique().tolist())},
        "candidate": pool_report(table[~in_design], cost_ratios),
        "all": pool_report(table, cost_ratios),
    }
