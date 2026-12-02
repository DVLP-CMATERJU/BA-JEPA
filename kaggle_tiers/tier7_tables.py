"""Turn the tier 7 outputs into the reference cells.

usage:  python tier7_tables.py <folder> [<folder> ...]
        (the downloaded outputs of kaggle_tier7_A/B/C; any layout, searched
        recursively for train_rows_*_T7.csv and efficiency_t7.json; add the tier 5
        output too so (A) PanNuke fold 0 = A_pannuke_f0 is found)

prints  ablation table GlaS column, scale-study table, the (A) column of full-label table and
        efficiency table.  GlaS pairs are only formed inside ONE folder order.
"""
import json, sys
from pathlib import Path
import pandas as pd

roots = [Path(a) for a in sys.argv[1:]] or [Path(".")]
csvs = sorted({p for r in roots for p in r.rglob("train_rows_*.csv")})
effs = sorted({p for r in roots for p in r.rglob("efficiency_t7.json")})
if not csvs:
    sys.exit("no train_rows_*.csv found")
rows = pd.concat([pd.read_csv(p) for p in csvs], ignore_index=True)
rows["tag"] = rows["tag"].str.replace(r"_j1$", "", regex=True)
rows = rows.drop_duplicates("tag", keep="last").set_index("tag")
print(f"{len(rows)} rows from {len(csvs)} file(s)\n")

def get(tag):
    return rows.loc[tag] if tag in rows.index else None

def f3(x):
    return f"{x:+.3f}".replace("+-", "-") if x == x else "n/a"

# ---------------------------------------------------------------- ablation table, GlaS
print("== ablation table, GlaS column (delta AJI / bPQ vs the matched (B), seed 0) ==")
orders = sorted({t.split("_")[3] for t in rows.index if t.startswith("T7ABL_glas_base_")})
for oc in orders:
    b = get(f"T7ABL_glas_base_{oc}_s0")
    print(f"order {oc}: baseline (B) AJI {b.aji:.4f} bPQ {b.bpq:.4f}")
    for kind, label in (("r4", "Rank r=4"), ("r16", "Rank r=16"), ("nostain", "Stain jitter off"),
                        ("enhoff", "Enhanced loss off")):
        r = get(f"T7ABL_glas_{kind}_{oc}_s0")
        cell = f"${f3(r.aji - b.aji)}$ / ${f3(r.bpq - b.bpq)}$" if r is not None else "not run yet"
        print(f"   {label:20s} {cell}")
print("\n== ablation table, GlaS mu = 0 in (C) (mean of per-seed paired deltas) ==")
da, db = [], []
for t in rows.index:
    if t.startswith("T7MU0_glas_"):
        c = get(t.replace("T7MU0_", "T7C_"))
        if c is not None:
            m = rows.loc[t]
            da.append(m.aji - c.aji); db.append(m.bpq - c.bpq)
            print(f"   {t}: dAJI {m.aji - c.aji:+.4f}  dbPQ {m.bpq - c.bpq:+.4f}")
if da:
    print(f"   cell ({len(da)} seeds): ${f3(sum(da) / len(da))}$ / ${f3(sum(db) / len(db))}$")

# ---------------------------------------------------------------- scale-study table
print("\n== scale-study table (Sem-Dice / AJI / bPQ, seed 0 / fold 0, 60 epochs each) ==")
def cell(r):
    return f".{round(r.dice * 1000):03d} / .{round(r.aji * 1000):03d} / .{round(r.bpq * 1000):03d}" \
        if r is not None else "not run yet"
for ds, u, a in (("glas", "s0", "T7A_glas_s0"), ("pannuke", "f0", "A_pannuke_f0"),
                 ("consep", "s0", "T7A_consep_s0")):
    print(f"   {ds:8s} scratch {cell(get(f'T7SWF_scratch_{ds}_{u}'))} | "
          f"student {cell(get(f'T7SWF_student_{ds}_{u}'))} | probe {cell(get(a))}")

# ---------------------------------------------------------------- (A) column
print("\n== full-label table, (A) column (mean +- sd) ==")
for ds, tags in (("glas", [f"T7A_glas_s{s}" for s in range(3)]),
                 ("consep", [f"T7A_consep_s{s}" for s in range(3)]),
                 ("pannuke", ["A_pannuke_f0", "T7A_pannuke_f1", "T7A_pannuke_f2"])):
    g = rows.loc[[t for t in tags if t in rows.index]]
    if len(g):
        print(f"   {ds:8s} n={len(g)}  " + "  ".join(
            f"{k} {g[k].mean():.4f}+-{g[k].std(ddof=1) if len(g) > 1 else 0:.4f}"
            for k in ("dice", "object_dice", "aji", "bpq", "hd95") if k in g))
    missing = [t for t in tags if t not in rows.index]
    if missing:
        print(f"            missing: {missing}")

# ---------------------------------------------------------------- efficiency table
for p in effs:
    print(f"\n== efficiency table ({p}) ==")
    e = json.loads(p.read_text())
    print(f"   {'row':22s} {'total M':>8s} {'train M':>8s} {'train %':>8s} {'GMACs':>7s} "
          f"{'lat ms':>7s} {'train GB':>9s} {'infer GB':>9s}")
    for k, r in e.items():
        if "error" in r:
            print(f"   {k:22s} ERROR {r['error'][:60]}"); continue
        print(f"   {k:22s} {r['total_M_deployed']:8.1f} {r['trainable_M_deployed']:8.2f} "
              f"{r['trainable_pct_deployed']:8.2f} {r.get('GMACs_fwd', float('nan')):7.1f} "
              f"{r.get('latency_ms_bs1', float('nan')):7.0f} {r.get('peak_gb_training_bs8', float('nan')):9.2f} "
              f"{r.get('peak_gb_inference_bs1', float('nan')):9.2f}")

# ================================================================ Nov 8 jobs
SEED_SD = {"glas": 0.0227, "pannuke": 0.0058, "consep": 0.0052}   # pooled full-label AJI sd
STORED_C = {"consep": (0.529982, 0.490401), "pannuke": (0.677633, 0.655768)}  # FM_*_s0 / f0
DORA_GLAS = [(0.731631, 0.680396), (0.699012, 0.651890), (0.685331, 0.641324)]  # FM0_glas

def sens(d, ds):
    return f".{round(abs(d) * 1000):03d} ({abs(d) / SEED_SD[ds]:.1f})"

print("\n== tuning table H1 (two-fold cross-fitting on the test images) ==")
for p in sorted({p for r in roots for p in r.rglob("h1x_*.json")}):
    h = json.loads(p.read_text())
    r = h["mean"]
    print(f"   {h['dataset']:8s} AJI {r['before']['aji']:.4f} -> {r['after']['aji']:.4f} "
          f"({r['after']['aji'] - r['before']['aji']:+.3f}); bPQ {r['before']['bpq']:.4f} -> "
          f"{r['after']['bpq']:.4f} ({r['after']['bpq'] - r['before']['bpq']:+.3f}); "
          f"settings {r['setting_half0']} / {r['setting_half1']} (default {h['default']})")
    for t, (a, b) in h["default_per_slim"].items():
        sa, sb = h["stored"][t] or (float("nan"), float("nan"))
        flag = "ok" if abs(a - sa) < 5e-3 and abs(b - sb) < 5e-3 else "DOES NOT REPRODUCE"
        print(f"            {t}: default {a:.4f}/{b:.4f} stored {sa:.4f}/{sb:.4f} {flag}")

print("\n== adaptation-strategy table, GlaS row (mean over seeds 0-2) ==")
da = sum(a for a, _ in DORA_GLAS) / 3; db = sum(b for _, b in DORA_GLAS) / 3
print(f"   DoRA (the full-label table runs)  {da:.4f} / {db:.4f}")
for oc in sorted({t.split("_")[3] for t in rows.index if t.startswith("T7PEFT_glas_")}) or ["o1"]:
    ref = [get(f"T7PEFT_glas_dora_{oc}_s{s}") for s in range(3)]
    if oc != "o1" and all(x is not None for x in ref):     # same-order DoRA reference
        da = sum(x.aji for x in ref) / 3; db = sum(x.bpq for x in ref) / 3
        print(f"   order {oc}: DoRA reference trained in this order {da:.4f} / {db:.4f}")
    elif oc != "o1":
        print(f"   order {oc}: DoRA reference incomplete, ratios below use the o1 the full-label table DoRA")
    for g, label in (("lora", "Low-rank adaptation"), ("full", "Full fine-tuning")):
        g_ = [get(f"T7PEFT_glas_{g}_{oc}_s{s}") for s in range(3)]
        if all(x is not None for x in g_):
            a = sum(x.aji for x in g_) / 3; b = sum(x.bpq for x in g_) / 3
            print(f"   {label:20s} ({oc}) {a:.4f} / {b:.4f}   DoRA/{g}: AJI {100 * da / a:.1f}%, bPQ {100 * db / b:.1f}%")
        else:
            print(f"   {label:20s} ({oc}) not complete ({sum(x is not None for x in g_)}/3 seeds)")

print("\n== sensitivity table, new rows: max |dAJI| over the two values (ratio to seed sd) ==")
for ds in ("glas", "consep", "pannuke"):
    unit = "f0" if ds == "pannuke" else "s0"
    ocs = sorted({t.split("_")[3] for t in rows.index if t.startswith(f"T7SNS_{ds}_")})
    for oc in ocs:
        if ds == "glas":
            b = get(f"T7C_glas_{oc}_s0")
            base = (b.aji, b.bpq) if b is not None else None
        else:
            base = STORED_C[ds]
        print(f"   {ds} (order {oc}) base AJI/bPQ {base}")
        for label, ks in (("Positive rate rho+ (10, 40%)", ("rp10", "rp40")),
                          ("Occupancy tau_o (0.05, 0.20)", ("occ05", "occ20")),
                          ("Final masking ratio (0.6, 0.9)", ("mh60", "mh90"))):
            rs = [get(f"T7SNS_{ds}_{k}_{oc}_{unit}") for k in ks]
            if base is None or any(r is None for r in rs):
                print(f"      {label:32s} not complete"); continue
            ds_ = [r.aji - base[0] for r in rs]
            print(f"      {label:32s} cell {sens(max(ds_, key=abs), ds)}   "
                  + "  ".join(f"{k}: dAJI {d:+.4f}" for k, d in zip(ks, ds_)))
print("   teacher decay eta (0.95, 0.999), (E) at K=16 seed 0:")
for ds in ("glas", "consep", "pannuke"):
    for oc in sorted({t.split("_")[3] for t in rows.index if t.startswith(f"T7ETA_{ds}_")}):
        b, *rs = [get(f"T7ETA_{ds}_{k}_{oc}_s0") for k in ("base", "e95", "e999")]
        if b is None or any(r is None for r in rs):
            print(f"      {ds} ({oc}) not complete"); continue
        d = [r.aji - b.aji for r in rs]
        print(f"      {ds:8s} ({oc}) cell {sens(max(d, key=abs), ds)}   e95 {d[0]:+.4f}  e999 {d[1]:+.4f}")
print("   GlaS rank / stain / enhanced loss (GABL) and mu (GMU0), same rule:")
for oc in orders:
    b = get(f"T7ABL_glas_base_{oc}_s0")
    for label, ks in (("Rank (4, 16)", ("r4", "r16")), ("Stain jitter off", ("nostain",)),
                      ("Enhanced loss off", ("enhoff",))):
        rs = [get(f"T7ABL_glas_{k}_{oc}_s0") for k in ks]
        if any(r is None for r in rs):
            continue
        d = [r.aji - b.aji for r in rs]
        print(f"      {label:20s} ({oc}) cell {sens(max(d, key=abs), 'glas')}")
if da_mu := [rows.loc[t].aji - get(t.replace('T7MU0_', 'T7C_')).aji for t in rows.index
             if t.startswith("T7MU0_glas_") and get(t.replace('T7MU0_', 'T7C_')) is not None]:
    print(f"      mu = 0               cell {sens(sum(da_mu) / len(da_mu), 'glas')}")
