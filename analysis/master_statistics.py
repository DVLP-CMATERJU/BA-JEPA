"""Master statistics table of the study (paired-statistics table and its extension).

Full labels and K = 16, GlaS / PanNuke / CoNSeP, AJI and bPQ, every contrast:
Friedman across the versions, Wilcoxon signed-rank (Holm over the three datasets of one contrast),
paired difference with a 95% bootstrap interval (1000 resamples, RandomState(0)), share of
images won, rank-biserial correlation, TOST (t based, delta 0.01 and 0.02) and McNemar (exact
binomial on per-object detection flags, majority over seeds, Holm over the datasets).

Inputs are the stored result rows (results/tiers/*/train_rows*.csv, results/engine_runs/*) and the
re-score arrays of tier 5 and tier 6 part 1 (per-image AJI / bPQ and per-object flags).
GlaS arrays of tier 5 are in the image order of tiers 4/5 and are moved into the order of tiers 1-3
with results/glas_perm_o1_from_o2.json; the tier 6 arrays are already in the reference order.

Usage:  python analysis/master_statistics.py            (writes results/master_stats.csv and
                                                         results/master_stats.md)
"""
import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, friedmanchisquare, rankdata, t as tdist, wilcoxon

RES = Path(__file__).resolve().parents[1] / "results"
TIERS = RES / "tiers"
SRC = {"T1": TIERS / "tier1/train_rows_j1_T1.csv", "T2": TIERS / "tier2/train_rows_j1_T2.csv",
       "T3": TIERS / "tier3/train_rows_j1_T3.csv", "R9": RES / "engine_runs/recheck/train_rows_r1.csv",
       "RA": RES / "engine_runs/jepa_A/train_rows_j1_A.csv", "RB": RES / "engine_runs/jepa_B/train_rows_j1_B.csv",
       "RC": RES / "engine_runs/jepa_C/train_rows_j1_C.csv", "T4A": TIERS / "tier4_partA/train_rows_j1_T4.csv"}
rows = pd.concat([pd.read_csv(f).assign(src=k) for k, f in SRC.items() if f.exists()], ignore_index=True)
RESC5 = TIERS / "tier5/t5/rescore"
RESC6 = TIERS / "tier6_part1/t6/rescore"
PERM = np.array(json.load(open(RES / "glas_perm_o1_from_o2.json"))["perm_o1_from_o2"])
S3 = (0, 1, 2)

SPEC = {
    ("full", "glas"): {"A": ["A_glas_s0_j1"], "B": [f"FM0_glas_s{s}_j1" for s in S3],
                       "C": [f"FM_glas_s{s}_j1" for s in S3], "D": [f"FMSSL_glas_s{s}_j1" for s in S3]},
    ("full", "pannuke"): {"A": ["A_pannuke_f0_j1"], "B": [f"T4_pannuke_b_fixed_f{k}_r1" for k in S3],
                          "C": [f"FM_pannuke_f{k}_j1" for k in S3], "D": [f"FMSSL_pannuke_f{k}_j1" for k in S3]},
    ("full", "consep"): {"A": ["A_consep_s0_j1"], "B": [f"T3_consep_b_fixed_s{s}_r1" for s in S3],
                         "C": [f"FM_consep_s{s}_j1" for s in S3], "D": [f"FMSSL_consep_s{s}_j1" for s in S3]},
    ("k16", "glas"): {"B": [f"T5_glas_bmatched_K16_s{s}_r1" for s in S3], "C": [f"FMK_glas_K16_s{s}_j1" for s in S3],
                      "D": [f"FMSSLK_glas_K16_s{s}_j1" for s in S3], "E": [f"T5_glas_dsemi_K16_s{s}_r1" for s in S3],
                      "F": [f"FMMIX_glas_K16_s{s}_j1" for s in S3]},
    ("k16", "pannuke"): {"B": [f"PNSUP_pannuke_K16_s{s}_j1" for s in S3], "C": [f"PNK_pannuke_K16_s{s}_j1" for s in S3],
                         "D": [f"PNSSL_pannuke_K16_s{s}_j1" for s in S3], "E": [f"PNMIX0_pannuke_K16_s{s}_j1" for s in S3],
                         "F": [f"PNMIX_pannuke_K16_s{s}_j1" for s in S3]},
    ("k16", "consep"): {"B": [f"T5_consep_bmatched_K16_s{s}_r1" for s in S3], "C": [f"FMK_consep_K16_s{s}_j1" for s in S3],
                        "D": [f"FMSSLK_consep_K16_s{s}_j1" for s in S3],
                        "E": ["T7_consep_dsemi_K16_s0_r1", "T5_consep_dsemi_K16_s1_r1", "T5_consep_dsemi_K16_s2_r1"],
                        "F": [f"FMMIX_consep_K16_s{s}_j1" for s in S3]},
}
CON = {"full": [("A", "B"), ("C", "B"), ("D", "B"), ("C", "D")],
       "k16": [("C", "B"), ("D", "B"), ("E", "B"), ("F", "B"), ("C", "D"), ("F", "E"), ("F", "C")]}
DSN = {"glas": "GlaS", "pannuke": "PanNuke", "consep": "CoNSeP"}


def npz(tag):
    """(arrays, in_reference_order): tier 6 arrays first, then tier 5."""
    if (RESC6 / f"{tag}.npz").exists():
        return np.load(RESC6 / f"{tag}.npz"), True
    return np.load(RESC5 / f"{tag}.npz"), False


def stored(tag, ds):
    """Per-image (aji, bpq) in the reference GlaS order; A has no stored per-image row (tier 5/6)."""
    r = rows[rows.tag == tag].drop_duplicates("tag", keep="last")
    if len(r):
        r = r.iloc[0]
        if ds == "glas" and r.src == "T4A":
            raise SystemExit("tier 4 GlaS rows are in the other image order: " + tag)
        return (np.array(ast.literal_eval(r.per_image_aji), float),
                np.array(ast.literal_eval(r.per_image_bpq), float), r.src)
    z, o1 = npz(tag)
    a, b = z["aji"], z["bpq"]
    if ds == "glas" and not o1:
        a, b = a[PERM], b[PERM]
    return a, b, "T6" if o1 else "T5"


def unit_mean(tags, ds):
    """Average per image over seeds; PanNuke full labels: concatenate the three folds."""
    got = [stored(t, ds) for t in tags]
    if re.search(r"_f\d_", tags[0]):
        return np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got]), [g[2] for g in got]
    return np.mean([g[0] for g in got], 0), np.mean([g[1] for g in got], 0), [g[2] for g in got]


def flags(tags):
    """Per-object detection flags, majority over seeds (folds concatenated); None if unavailable."""
    fl = []
    for t in tags:
        try:
            fl.append(npz(t)[0]["flags"].astype(int))
        except FileNotFoundError:
            return None
    if re.search(r"_f\d_", tags[0]):
        return np.concatenate(fl)
    return (np.sum(fl, 0) * 2 > len(fl)).astype(int)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m, out, run = len(p), np.empty(len(p)), 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j]))
        out[j] = run
    return out


def rrb(d):
    d = d[d != 0]
    if not len(d):
        return 0.0
    rk = rankdata(np.abs(d))
    wp, wm = rk[d > 0].sum(), rk[d < 0].sum()
    return (wp - wm) / (wp + wm)


def boot(d, n=1000, seed=0):
    rng = np.random.RandomState(seed)
    return np.percentile([d[rng.randint(0, len(d), len(d))].mean() for _ in range(n)], [2.5, 97.5])


def tost(d, delta):
    n, m = len(d), d.mean()
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0
    return max(1 - tdist.cdf((m + delta) / se, n - 1), tdist.cdf((m - delta) / se, n - 1))


def build():
    out = []
    for (st, ds), spec in SPEC.items():
        U = {L: unit_mean(tags, ds) for L, tags in spec.items() if L != "A"}
        arms = [L for L in "BCDEF" if L in U]
        fr = {m: friedmanchisquare(*[U[L][k] for L in arms]).pvalue for k, m in enumerate(("aji", "bpq"))}
        for X, Y in CON[st]:
            if X == "A":                    # A: seed 0 / fold 0 only, against B re-scored in the same run
                ux = stored(spec["A"][0], ds)
                btags = spec["B"][:1] if ds == "pannuke" else spec["B"]
                zb = [npz(t) for t in btags]
                uy = [np.mean([z[0][m] for z in zb], 0) for m in ("aji", "bpq")]
                if ds == "glas" and not zb[0][1]:
                    uy = [v[PERM] for v in uy]
                fx = flags(spec["A"][:1])
                fy = flags(spec["B"][:1] if ds == "pannuke" else spec["B"])
            else:
                ux, uy = U[X], U[Y]
                fx, fy = flags(spec[X]), flags(spec[Y])
            mc = None
            if fx is not None and fy is not None and len(fx) == len(fy):
                n10 = int(((fx == 1) & (fy == 0)).sum())
                n01 = int(((fx == 0) & (fy == 1)).sum())
                mc = dict(n=len(fx), n10=n10, n01=n01,
                          p=binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0)
            for k, m in enumerate(("aji", "bpq")):
                d = ux[k] - uy[k]
                lo, hi = boot(d)
                out.append(dict(st=st, ds=ds, n=len(d), metric=m, con=f"{X}-{Y}", fried=np.nan if X == "A" else fr[m],
                                mx=ux[k].mean(), my=uy[k].mean(), delta=d.mean(), lo=lo, hi=hi,
                                better=(d > 0).mean(), p=wilcoxon(d).pvalue if np.any(d) else 1.0, rrb=rrb(d),
                                t01=tost(d, .01), t02=tost(d, .02), mc=mc))
    T = pd.DataFrame(out)
    for (st, con, m), g in T.groupby(["st", "con", "metric"]):
        T.loc[g.index, "p_holm"] = holm(g.p)
        ok = [i for i in g.index if T.loc[i, "mc"]]
        if ok:
            T.loc[ok, "mc_holm"] = holm([T.loc[i, "mc"]["p"] for i in ok])
    return T


def f4(x):
    return f"{x:.4f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.4f}"


def sg(x):
    return ("+" if x >= 0 else "−") + f"{abs(x):.4f}".replace("0.", ".", 1)


def pv(p):
    return "<0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.01 else f"{p:.2f}")


def markdown(T):
    L = ["# Master statistics table (BA-JEPA; GlaS / PanNuke / CoNSeP)", "",
         "Generated by `analysis/master_statistics.py`. Letters: A Phikon (frozen), B BA-JEPA, C BA-JEPA-J, "
         "D BA-JEPA-PT, E BA-JEPA-MT, F BA-JEPA-MT-J.", ""]
    for st, title in (("full", "A. Full labels"), ("k16", "B. K = 16 labelled images")):
        L += [f"## {title}", "",
              "| Dataset (n) | Metric | Friedman p | Contrast | Mean X / Y | Δ [95% CI] | Better | Holm p | r_rb | "
              "TOST ±0.01 / ±0.02 | McNemar X-only / Y-only, Holm p |", "|" + "---|" * 11]
        for ds in ("glas", "pannuke", "consep"):
            first = True
            for con in [c for c in T[(T.st == st)].con.unique()]:
                for m in ("aji", "bpq"):
                    g = T[(T.st == st) & (T.ds == ds) & (T.con == con) & (T.metric == m)]
                    if not len(g):
                        continue
                    r = g.iloc[0]
                    X, Y = con.split("-")
                    lab = f"**{DSN[ds]} ({int(r.n):,})**" if first else ""
                    first = False
                    mc = (f"{r.mc['n10']} / {r.mc['n01']}, {pv(r.mc_holm)}" if m == "aji" else "″") if r.mc else "n/a"
                    td = " / ".join("✓" if r[k] < 0.05 else "✗" for k in ("t01", "t02"))
                    L.append(f"| {lab} | {'AJI' if m == 'aji' else 'bPQ'} | {'n/a' if X == 'A' else pv(r.fried)} | {X}−{Y} | "
                             f"{f4(r.mx)} / {f4(r.my)} | {sg(r.delta)} [{sg(r.lo)}, {sg(r.hi)}] | {r.better * 100:.0f}% | "
                             f"{pv(r.p_holm)} | {r.rrb:+.2f} | {td} | {mc} |".replace("-0.", "−0."))
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    T = build()
    T2 = T.copy()
    T2["mc_n10"] = [x["n10"] if x else np.nan for x in T2.mc]
    T2["mc_n01"] = [x["n01"] if x else np.nan for x in T2.mc]
    T2["mc_p"] = [x["p"] if x else np.nan for x in T2.mc]
    T2.drop(columns="mc").to_csv(RES / "master_stats.csv", index=False)
    (RES / "master_stats.md").write_text(markdown(T), encoding="utf-8")
    print(f"{len(T)} rows -> results/master_stats.csv, results/master_stats.md")
