"""Paired cells of low-label table / co-training table: mean AJI / bPQ per budget and arm, and the paired
difference to B (per image, seeds averaged), seeds won, Wilcoxon p, Holm over the budgets of one arm.

Arms: B BA-JEPA, C BA-JEPA-J, D BA-JEPA-PT, E BA-JEPA-MT, F BA-JEPA-MT-J.
GlaS rows of tier 6 part 1B are in the order of tiers 4/5 (column glas_order); budgets with all
arms from tiers 1-3 and 6 part 1 are in the reference order.
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = Path(__file__).resolve().parents[1] / "results"
T = RES / "tiers"
SRC = {"T1": T / "tier1/train_rows_j1_T1.csv", "T2": T / "tier2/train_rows_j1_T2.csv", "T3": T / "tier3/train_rows_j1_T3.csv",
       "R9": RES / "engine_runs/recheck/train_rows_r1.csv", "RA": RES / "engine_runs/jepa_A/train_rows_j1_A.csv",
       "RB": RES / "engine_runs/jepa_B/train_rows_j1_B.csv", "RC": RES / "engine_runs/jepa_C/train_rows_j1_C.csv",
       "T4A": T / "tier4_partA/train_rows_j1_T4.csv", "T4B": T / "tier4_partB/train_rows_j1_T4.csv",
       "T6": T / "tier6_part1/train_rows_j1_T6.csv"}
rows = pd.concat([pd.read_csv(f).assign(src=k) for k, f in SRC.items() if f.exists()], ignore_index=True)
O1 = ["T1", "T2", "T3", "R9", "RA", "RB", "RC", "T6"]           # GlaS rows in the reference image order


def pick(pattern, srcs=None):
    d = rows[rows.tag.str.fullmatch(pattern + r"_[jr]1")]
    if srcs:
        d = d[d.src.isin(srcs)]
    d = d.drop_duplicates("tag", keep="last").sort_values("seed")
    assert len(d) == 3, (pattern, len(d))
    return d


def per_image(d, col):
    return np.array([ast.literal_eval(v) for v in d[col]], float)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    out, run = np.empty(len(p)), 0
    for i, j in enumerate(o):
        run = max(run, min(1, (len(p) - i) * p[j]))
        out[j] = run
    return out


CELLS = {("glas", 4): {"B": (r"FM0K_glas_K4_s\d", O1), "C": (r"FMK_glas_K4_s\d", O1), "D": (r"FMSSLK_glas_K4_s\d", O1),
                       "E": (r"MIX0_glas_K4_s\d", ["T6"]), "F": (r"FMMIX_glas_K4_s\d", ["T6"])},
         ("glas", 8): {"B": (r"T5_glas_bmatched_K8_s\d", O1), "C": (r"FMK_glas_K8_s\d", O1), "D": (r"FMSSLK_glas_K8_s\d", O1),
                       "E": (r"T5_glas_dsemi_K8_s\d", O1), "F": (r"FMMIX_glas_K8_s\d", O1)},
         ("glas", 16): {"B": (r"T5_glas_bmatched_K16_s\d", O1), "C": (r"FMK_glas_K16_s\d", O1), "D": (r"FMSSLK_glas_K16_s\d", O1),
                        "E": (r"T5_glas_dsemi_K16_s\d", O1), "F": (r"FMMIX_glas_K16_s\d", O1)}}
for K in (4, 8, 16, 64):
    CELLS[("pannuke", K)] = {"B": (rf"PNSUP_pannuke_K{K}_s\d", None), "C": (rf"PNK_pannuke_K{K}_s\d", None),
                             "D": (rf"PNSSL_pannuke_K{K}_s\d", None), "E": (rf"PNMIX0_pannuke_K{K}_s\d", None),
                             "F": (rf"PNMIX_pannuke_K{K}_s\d", None)}
means, tests = [], []
for (ds, K), arms in CELLS.items():
    got = {L: pick(p, s) for L, (p, s) in arms.items()}
    for L, d in got.items():
        means.append(dict(ds=ds, K=K, L=L, aji=d.aji.mean(), sd=d.aji.std(ddof=1), bpq=d.bpq.mean()))
    b = got["B"]
    ba, bb = per_image(b, "per_image_aji").mean(0), per_image(b, "per_image_bpq").mean(0)
    for L, d in got.items():
        if L == "B":
            continue
        xa, xb = per_image(d, "per_image_aji").mean(0), per_image(d, "per_image_bpq").mean(0)
        tests.append(dict(ds=ds, K=K, L=L, dAJI=(xa - ba).mean(), dbPQ=(xb - bb).mean(),
                          seeds_won=int((d.aji.values > b.aji.values).sum()),
                          pAJI=wilcoxon(xa, ba).pvalue if np.any(xa != ba) else 1.0,
                          pbPQ=wilcoxon(xb, bb).pvalue if np.any(xb != bb) else 1.0))
M, Tt = pd.DataFrame(means), pd.DataFrame(tests)
for (ds, L), g in Tt.groupby(["ds", "L"]):
    Tt.loc[g.index, "holm_AJI"] = holm(g.pAJI)
    Tt.loc[g.index, "holm_bPQ"] = holm(g.pbPQ)
pd.set_option("display.width", 200)
print(M.pivot_table(index=["ds", "K"], columns="L", values="aji").round(4).to_string(), "\n")
print(M.pivot_table(index=["ds", "K"], columns="L", values="bpq").round(4).to_string(), "\n")
print(Tt.round(4).to_string(index=False))
M.to_csv(RES / "low_label_means.csv", index=False)
Tt.to_csv(RES / "low_label_paired_tests.csv", index=False)
