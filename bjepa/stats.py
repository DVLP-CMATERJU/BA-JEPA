"""The statistical battery: paired tests, effect sizes and corrections.

Every comparison is paired per image, since the configurations are evaluated on
identical images.

    Wilcoxon signed-rank      paired, two-sided, the primary test
    Friedman                  omnibus across all configurations
    Holm-Bonferroni           correction across the family of comparisons
    bootstrap CI              1000 resamples of the per-image mean
    rank-biserial, Cohen's d  effect sizes
    McNemar                   binary success/failure above a threshold

At small n the effect size, not the p-value, is the primary evidence: with 14
images the smallest attainable Wilcoxon p is about 1.2e-4.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from .config import cfg


def wilcoxon(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Paired two-sided Wilcoxon signed-rank test with rank-biserial effect size."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) != len(b):
        raise ValueError("paired test needs equal-length samples")
    diff = a - b
    nonzero = diff[diff != 0]
    if len(nonzero) == 0:
        return {"stat": 0.0, "p": 1.0, "rank_biserial": 0.0, "n": len(a),
                "n_nonzero": 0}
    try:
        stat, p = stats.wilcoxon(a, b, zero_method="wilcox",
                                 alternative="two-sided")
    except ValueError:
        return {"stat": 0.0, "p": 1.0, "rank_biserial": 0.0, "n": len(a),
                "n_nonzero": len(nonzero)}

    # rank-biserial: the signed proportion of ranks favouring a over b
    ranks = stats.rankdata(np.abs(nonzero))
    pos = ranks[nonzero > 0].sum()
    neg = ranks[nonzero < 0].sum()
    total = pos + neg
    rb = float((pos - neg) / total) if total else 0.0
    return {"stat": float(stat), "p": float(p), "rank_biserial": rb,
            "n": len(a), "n_nonzero": len(nonzero)}


def cohens_d(a: Sequence[float], b: Sequence[float], paired: bool = True) -> float:
    """Standardised mean difference. Paired form uses the SD of the differences."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if paired:
        diff = a - b
        sd = diff.std(ddof=1)
        return float(diff.mean() / sd) if sd > 0 else 0.0
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1))
                     / max(1, na + nb - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0


def friedman(*groups: Sequence[float]) -> Dict[str, float]:
    """Omnibus test across three or more paired configurations."""
    arrays = [np.asarray(g, float) for g in groups]
    if len(arrays) < 3:
        raise ValueError("Friedman needs at least three groups")
    stat, p = stats.friedmanchisquare(*arrays)
    return {"chi2": float(stat), "p": float(p), "k": len(arrays),
            "n": len(arrays[0])}


def holm_correction(pvalues: Sequence[float], alpha: float = 0.05
                    ) -> Tuple[List[float], List[bool]]:
    """Holm-Bonferroni step-down correction.

    Controls the family-wise error rate without assuming independence, and is
    uniformly more powerful than plain Bonferroni.
    """
    p = np.asarray(pvalues, float)
    n = len(p)
    order = np.argsort(p)
    adjusted = np.empty(n, float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (n - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist(), (adjusted <= alpha).tolist()


def bootstrap_ci(values: Sequence[float], iters: Optional[int] = None,
                 alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    """Percentile bootstrap CI of the mean. Returns (mean, low, high)."""
    v = np.asarray(values, float)
    if len(v) == 0:
        return 0.0, 0.0, 0.0
    iters = cfg.bootstrap_iters if iters is None else iters
    rng = np.random.RandomState(seed)
    means = np.array([rng.choice(v, len(v), replace=True).mean()
                      for _ in range(iters)])
    return (float(v.mean()),
            float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))


def mcnemar(a: Sequence[float], b: Sequence[float], threshold: float,
            higher_is_better: bool = True) -> Dict[str, float]:
    """Exact McNemar test on per-image success above a threshold.

    This asks a different question from Wilcoxon: it counts images that *flip*
    across the threshold, not how far each moved. A graded improvement that
    never crosses the threshold shows up as significant under Wilcoxon and null
    here — which is informative, not contradictory.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    succ_a = a >= threshold if higher_is_better else a <= threshold
    succ_b = b >= threshold if higher_is_better else b <= threshold

    n01 = int(np.sum(~succ_b & succ_a))     # b fails, a succeeds
    n10 = int(np.sum(succ_b & ~succ_a))     # b succeeds, a fails
    n_disc = n01 + n10
    if n_disc == 0:
        return {"n01": 0, "n10": 0, "n_discordant": 0, "p": 1.0,
                "threshold": float(threshold)}
    p = float(stats.binomtest(n01, n_disc, 0.5).pvalue)
    return {"n01": n01, "n10": n10, "n_discordant": n_disc, "p": p,
            "threshold": float(threshold)}


# --------------------------------------------------------------------------- #
# convenience: a full comparison for one metric                                #
# --------------------------------------------------------------------------- #
def compare(per_image: Dict[str, Sequence[float]], metric: str = "",
            alpha: float = 0.05, seed: int = 0) -> Dict[str, object]:
    """Full battery over a dict of {configuration: per-image values}.

    Runs the omnibus first, then every pairwise Wilcoxon, then corrects the
    family of pairwise p-values together.
    """
    names = list(per_image)
    arrays = {k: np.asarray(v, float) for k, v in per_image.items()}
    n = len(next(iter(arrays.values())))

    summary = {k: dict(zip(("mean", "ci_low", "ci_high"),
                           bootstrap_ci(v, seed=seed)))
               for k, v in arrays.items()}

    omnibus = None
    if len(names) >= 3:
        try:
            omnibus = friedman(*[arrays[k] for k in names])
        except Exception:
            omnibus = None

    pairs, raw_p = [], []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            res = wilcoxon(arrays[a], arrays[b])
            res["d"] = cohens_d(arrays[a], arrays[b])
            pairs.append((a, b, res))
            raw_p.append(res["p"])

    adjusted, significant = holm_correction(raw_p, alpha) if raw_p else ([], [])
    comparisons = []
    for (a, b, res), p_adj, sig in zip(pairs, adjusted, significant):
        comparisons.append({"a": a, "b": b, "p_raw": res["p"], "p_holm": p_adj,
                            "significant": bool(sig),
                            "rank_biserial": res["rank_biserial"], "d": res["d"],
                            "n": res["n"]})

    return {"metric": metric, "n": n, "summary": summary,
            "omnibus": omnibus, "comparisons": comparisons,
            "p_floor": float(2.0 ** -(n - 1)) if n else 1.0}


def format_comparison(result: Dict[str, object]) -> str:
    """Human-readable rendering of ``compare`` output."""
    lines = [f"metric: {result['metric']}   n = {result['n']}"]
    for name, s in result["summary"].items():
        lines.append(f"  {name:<22} {s['mean']:.4f}  "
                     f"[{s['ci_low']:.4f}, {s['ci_high']:.4f}]")
    if result["omnibus"]:
        o = result["omnibus"]
        lines.append(f"  Friedman chi2={o['chi2']:.2f}  p={o['p']:.3g}")
    for c in result["comparisons"]:
        mark = "significant" if c["significant"] else "not significant"
        lines.append(f"  {c['a']} vs {c['b']}: p={c['p_holm']:.3g} ({mark}), "
                     f"rank-biserial={c['rank_biserial']:+.2f}, d={c['d']:+.2f}")
    if result["n"] and result["n"] <= 20:
        lines.append(f"  note: at n={result['n']} the smallest attainable p is "
                     f"~{result['p_floor']:.1e}; read the effect size first")
    return "\n".join(lines)
