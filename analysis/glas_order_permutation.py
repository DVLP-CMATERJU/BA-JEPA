"""Image correspondence between the two GlaS file orders used by the runs.

The GlaS files are read in the order the file system lists them, so tiers 1-3 (the reference
order) and tiers 4/5 list the test images in different orders.  Every model re-scored in tier 5
also has a stored row in the reference order, so each test image has a 38-value fingerprint
(AJI and bPQ of 19 models) in both orders.  Hungarian matching on these fingerprints gives perm
with  o2_values[perm] == o1_values.

Output: results/glas_perm_o1_from_o2.json (included; this script recomputes and checks it).
"""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

RES = Path(__file__).resolve().parents[1] / "results"
T = RES / "tiers"
SRC = {"T1": T / "tier1/train_rows_j1_T1.csv", "T2": T / "tier2/train_rows_j1_T2.csv",
       "R9": RES / "engine_runs/recheck/train_rows_r1.csv", "RA": RES / "engine_runs/jepa_A/train_rows_j1_A.csv"}
rows = pd.concat([pd.read_csv(f).assign(src=k) for k, f in SRC.items()], ignore_index=True)
rs = pd.read_csv(T / "tier5/t5/rescore_rows.csv")
tags = [t for t in rs.tag if "_glas_" in t and not t.startswith("A_")]
o1, o2 = [], []
for t in tags:
    r = rows[rows.tag == t].drop_duplicates("tag", keep="last")
    assert len(r) == 1, t
    r = r.iloc[0]
    z = np.load(T / f"tier5/t5/rescore/{t}.npz")
    for m in ("aji", "bpq"):
        o1.append(np.array(ast.literal_eval(getattr(r, f"per_image_{m}")), float))
        o2.append(z[m])
o1, o2 = np.array(o1).T, np.array(o2).T                       # (80, 2 x models)
C = np.abs(o1[:, None, :] - o2[None, :, :]).mean(-1)
_, perm = linear_sum_assignment(C)
best, second = C[np.arange(80), perm], np.sort(C, 1)[:, 1]
print(f"{len(tags)} models, matched cost median {np.median(best):.4f} max {best.max():.4f}; "
      f"2nd best median {np.median(second):.4f}; margin min {(second - best).min():.4f}")
cor = [spearmanr(o1[:, k], o2[perm, k])[0] for k in range(o1.shape[1])]
print("per-model rho after permutation: min %.3f median %.3f" % (min(cor), np.median(cor)))
stored = np.array(json.load(open(RES / "glas_perm_o1_from_o2.json"))["perm_o1_from_o2"])
print("identical to the stored permutation:", bool((stored == perm).all()))
