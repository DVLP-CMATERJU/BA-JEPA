"""Dry-run test of kaggle_tier6.py: the real job code, lifted out with ast, runs against
stubs (no GPU, no data).  Checks every PLAN['6'] job's exact runs, the folder-order gate,
the tier-6 statistics spec and the fingerprints."""
import ast, json, os, re, sys, tempfile, types
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]      # the repository root
SRC = (ROOT / "kaggle_tiers" / os.environ.get("T6FILE", "kaggle_tier6.py")).read_text(encoding="utf-8")
TREE = ast.parse(SRC)
assert 'TIER = "6"' in SRC

def node_src(name):
    for n in TREE.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name:
            return ast.get_source_segment(SRC, n)
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == name for t in n.targets):
            return ast.get_source_segment(SRC, n)
    raise KeyError(name)

fails = []
def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)

# ---------------------------------------------------------------- namespace + stubs
tmp = Path(tempfile.mkdtemp())
CALLS = []
class Cfg: pass
cfg, scfg = Cfg(), Cfg()
cfg.lora_rank, cfg.lora_alpha = 8, 16.0
scfg.stain_aug_mode, scfg.tta_mode = "randstainna", "full"
def reset_defaults():
    cfg.lora_rank, cfg.lora_alpha = 8, 16.0
def train_job(tag, dataset, arm, seed, epochs, select, enh, fixed, split, trainer="phase2",
              lam_cons=0.0, est_h=2.0, jepa_mu=None, jepa_lambda=None, decoder="unet",
              hv=None, tta=None, regime="dora"):
    CALLS.append(dict(tag=tag, ds=dataset, arm=arm, seed=seed, epochs=epochs, select=select,
                      enh=enh, fixed=fixed, split=tuple(split), trainer=trainer, lam_cons=lam_cons,
                      mu=jepa_mu, lam=jepa_lambda, decoder=decoder, rank=cfg.lora_rank,
                      stain=scfg.stain_aug_mode))
    return None
ns = dict(np=np, json=json, os=os, re=re, Path=Path, traceback=__import__("traceback"), hashlib=__import__("hashlib"),
          cfg=cfg, scfg=scfg, reset_defaults=reset_defaults, train_job=train_job,
          TIER="6", PART=__import__("re").search(r'^PART = "(.*?)"', SRC, __import__("re").M).group(1), SEEDS=(0, 1, 2), PANNUKE_FOLDS=(0, 1, 2), GLAS_EPOCHS=50,
          CONSEP_EPOCHS=50, PANNUKE_EPOCHS=15, MT_LAMBDA_CONS=1.0, JEPA_TARGET_POS=0.25,
          HAVE_GLAS=True, HAVE_CONSEP=True, HAVE_PANNUKE=True, RUN_VERSION="j1",
          GLAS="/kaggle/input/glas", CONSEP="/kaggle/input/consep", OUT=tmp,
          SLIMS=tmp / "slims", TAU_JSON=tmp / "jepa_tau.json", torch=None,
          T5_DELTAS=(0.01, 0.02), T5_IOU=0.5)
for name in ("PLAN", "EST_PLAIN", "JEPA_COST_RATIO", "ARCH", "_MIX_ARMS", "_LL_TAG",
             "_DEC_ARMS", "_ABL_KINDS", "ORDER_REF", "_ORDER", "ORDER_BLOCKED"):
    exec(node_src(name), ns)
for name in ("est", "_subset", "_need", "_supervised", "_lowlabel", "_pn_lowlabel", "_dec",
             "order_check", "order_ok", "job_GORD", "_abl", "job_ABL", "t5_unit_rep",
             "t5_holm", "t5_mcnemar", "_t5_wilcoxon", "t5_tost", "t5_collect",
             "t5_contrast", "t5_stats"):
    exec(node_src(name), ns)
ns["T5_DELTAS"] = (0.01, 0.02)
# the tier-5/6 spec block (text slice, like test_t5.py)
blk = SRC[SRC.index("_S3 = (0, 1, 2)"):SRC.index("PROBE_EPOCHS = int(")]
exec(blk, ns)

# JOBS dict: undefined job_* functions become no-op stubs
jsrc = node_src("JOBS")
for nm in set(re.findall(r"\b(job_\w+)\b", jsrc)) - set(ns):
    ns[nm] = lambda sub=None, _n=nm: CALLS.append({"stub": _n, "sub": sub})
exec(jsrc, ns)
JOBS, PLAN = ns["JOBS"], ns["PLAN"]

# ---------------------------------------------------------------- 1. plan / registry
print("1. plan and registry")
plan6 = PLAN["6"]
check(all(j.partition(":")[0] in JOBS for j in plan6), "every PLAN['6'] job is registered")
check(len(plan6) == len(set(plan6)), "no duplicate job in PLAN['6']")
for t in "12345":
    check(t in PLAN, f"PLAN still has tier {t}")

# ---------------------------------------------------------------- 2. fingerprints
print("2. order fingerprints")
P = np.array(json.load(open(ROOT / "results/glas_perm_o1_from_o2.json"))["perm_o1_from_o2"])
o2 = np.load(ROOT / "results/tiers/tier5/t5/rescore/FM0_glas_s0_j1.npz")["n_gt"]
R = ns["ORDER_REF"]
check(R["glas"]["n_gt"] == o2[P].tolist(), "GlaS study order == tier-5 counts permuted back")
check(R["glas"]["n_gt_tier45"] == o2.tolist(), "GlaS tier-4/5 order == tier-5 counts")
check(sum(R["glas"]["n_gt"]) == 761 and R["glas"]["n_gt"][72] == 32, "761 glands, figure image #72 has 32")
c = np.load(ROOT / "results/tiers/tier5/t5/rescore/T3_consep_b_fixed_s0_r1.npz")["n_gt"]
check(R["consep"]["n_gt"] == c.tolist() and sum(c) == 8777, "CoNSeP order == tier-5 counts (8777 nuclei)")
tau1 = json.load(open(ROOT / "results/tiers/tier1/jepa_tau.json"))
check(R["glas"]["tau"] == tau1["glas_f0"] and R["consep"]["tau"] == tau1["consep_f0"], "tau_e refs == tier 1")

# ---------------------------------------------------------------- 3. order gate
print("3. folder-order gate")
class S:
    def __init__(self, n, name): self.n, self.img_path = n, f"/x/{name}.bmp"
    def load(self):
        inst = np.zeros((40, 40), np.int32); inst.flat[:self.n] = np.arange(1, self.n + 1)
        return None, inst
def setup(order_counts, tau, any_=False):
    ns["_ORDER"].clear()
    os.environ.pop("JEPA_ORDER_ANY", None)
    if any_:
        os.environ["JEPA_ORDER_ANY"] = "1"
    for f in (tmp / "order_check.json", tmp / "jepa_tau.json"):
        f.exists() and f.unlink()
    te = {"glas": [S(n, f"testA_{i}") for i, n in enumerate(order_counts)],
          "consep": [S(n, f"test_{i}") for i, n in enumerate(R["consep"]["n_gt"])]}
    ns["data"] = lambda ds: ([S(1, "train_1")], None, te[ds])
    ns["prime_stain"] = lambda ds, fold=0: None
    ns["seg_data"] = types.SimpleNamespace(calibrate_h_edge_tau=lambda tr, target_pos=None: tau)
setup(R["glas"]["n_gt"], 1.2)
check(ns["order_ok"]("glas") is True, "study order + tau 1.2 -> GlaS jobs run")
check(json.loads((tmp / "jepa_tau.json").read_text())["glas_f0"] == 1.2, "  tau cached for training")
check(ns["order_ok"]("pannuke") is True, "PanNuke is never gated")
setup(R["glas"]["n_gt_tier45"], 1.35)
_p1b = ns["PART"] == "1b"
check(ns["order_ok"]("glas") is _p1b, "tier-4/5 copy -> GlaS jobs " + ("RUN (part 1B)" if _p1b else "skipped"))
check(not (tmp / "jepa_tau.json").exists(), "  other order never writes tau_e")
check(json.loads((tmp / "order_check.json").read_text())["glas"]["order"] == "tier 4/5 copy", "  recorded as tier 4/5 copy")
setup(R["glas"]["n_gt"], 1.35)
check(ns["order_ok"]("glas") is False, "right test order but tau differs -> skipped")
setup(list(reversed(R["glas"]["n_gt"])), 1.2)
check(ns["order_ok"]("glas") is False and ns["_ORDER"]["glas"]["order"] == "unknown", "unknown order -> skipped")
setup(R["glas"]["n_gt_tier45"], 1.35, any_=True)
check(ns["order_ok"]("glas") is True, "JEPA_ORDER_ANY=1 overrides")
os.environ.pop("JEPA_ORDER_ANY", None)
setup(R["glas"]["n_gt"], 1.2)
check(ns["order_ok"]("consep") is False, "CoNSeP checked too (tau 1.2 != 1.275 here)")
ns["seg_data"].calibrate_h_edge_tau = lambda tr, target_pos=None: 1.275
ns["_ORDER"].clear()
check(ns["order_ok"]("consep") is True, "CoNSeP study order + tau 1.275 -> runs")

# ---------------------------------------------------------------- 4. dry run of every job
print("4. dry run of PLAN['6'] (training jobs)")
ns["order_ok"] = lambda ds: True
CALLS.clear()
per_job = {}
for j in plan6:
    name, _, sub = j.partition(":")
    n0 = len(CALLS)
    JOBS[name](sub or None)
    per_job[j] = CALLS[n0:]
    check(cfg.lora_rank == 8 and scfg.stain_aug_mode == "randstainna",
          f"{j}: rank / stain restored afterwards")
tr = [c for c in CALLS if "tag" in c]
tags = [c["tag"] for c in tr]
check(len(tags) == len(set(tags)), f"{len(tags)} training runs, all tags unique")
def got(j): return sorted(c["tag"] for c in per_job[j] if "tag" in c)
exp = {
    "EG:4": [f"MIX0_glas_K4_s{s}" for s in range(3)],
    "MG:4": [f"FMMIX_glas_K4_s{s}" for s in range(3)],
    "DG": ["DEC_glas_c_cellvta_s0", "DEC_glas_c_segformer_s0"],
    "DJG": ["DEC_glas_j_cellvta_s0", "DEC_glas_j_segformer_s0"],
    "DCB": ["DEC_consep_b_segformer_s0"],
    "BKA": sorted([f"FM0K_{d}_Kall_s{s}" for d in ("glas", "consep") for s in range(3)]),
    "CKA": sorted([f"FMSSLK_{d}_Kall_s{s}" for d in ("glas", "consep") for s in range(3)]),
    "PB:0": [f"PNSUP_pannuke_Kall_s{s}" for s in range(3)],
    "PC:0": [f"PNSSL_pannuke_Kall_s{s}" for s in range(3)],
    "ABL": sorted([f"ABL_{d}_{k}_{'f0' if d == 'pannuke' else 's0'}" for d in ("glas", "consep", "pannuke")
                   for k in ("r4", "r16", "nostain", "enhoff")]),
    "MU0": sorted([f"FMmu0_glas_s{s}" for s in range(3)] + [f"FMmu0_pannuke_f{k}" for k in range(3)]),
    "LP1": ["FMlam1_pannuke_f0", "FMlam1_pannuke_f1"],
    "LP2": ["FMlam2_pannuke_f0", "FMlam2_pannuke_f1"],
    "PB:4+8": sorted(f"PNSUP_pannuke_K{K}_s{s}" for K in (4, 8) for s in range(3)),
    "PK:4+8": sorted(f"PNK_pannuke_K{K}_s{s}" for K in (4, 8) for s in range(3)),
    "PC:4+8": sorted(f"PNSSL_pannuke_K{K}_s{s}" for K in (4, 8) for s in range(3)),
    "PD:4+8": sorted(f"PNMIX0_pannuke_K{K}_s{s}" for K in (4, 8) for s in range(3)),
    "PM:4+8": sorted(f"PNMIX_pannuke_K{K}_s{s}" for K in (4, 8) for s in range(3)),
}
for j, e in exp.items():
    check(got(j) == sorted(e), f"{j}: {len(e)} runs {e[0]} ...")
by = {c["tag"]: c for c in tr}
# recipes must equal the rows they sit next to in the main results
r = by["MIX0_glas_K4_s0"]; check((r["arm"], r["enh"], r["fixed"], r["split"], r["trainer"], r["lam_cons"]) ==
                                 ("mix0", False, False, ("semi", 4), "semi", 1.0), "E K=4 = tier-4 recipe (co-training)")
r = by["FMMIX_glas_K4_s0"]; check(r["arm"] == "fm_mix" and r["lam_cons"] == 1.0, "F K=4 = co-training + J")
r = by["FM0K_glas_Kall_s0"]; f = by["FMSSLK_consep_Kall_s1"]
check((r["arm"], r["enh"], r["fixed"], r["split"], r["select"]) == ("fm0", False, False, ("semi", 0), "object_dice")
      and (f["arm"], f["select"]) == ("fm_ssl", "dice"), "'All' rows = budget recipe of FMMIX_*_Kall (enh off, original pipeline)")
r = by["PNSUP_pannuke_Kall_s0"]; check((r["enh"], r["fixed"], r["split"], r["select"]) == (True, True, ("psemi", 0), "aji_full"),
                                       "PanNuke 'All' = recipe of PNMIX_pannuke_Kall")
r = by["DEC_consep_b_segformer_s0"]; check((r["arm"], r["decoder"], r["fixed"], r["enh"], r["select"]) ==
                                           ("fm0", "segformer", True, True, "aji_full"), "CoNSeP (B) SegFormer on the refined pipeline")
r = by["DEC_glas_c_segformer_s0"]; check(r["arm"] == "fm_ssl", "DG = (D)")
r = by["DEC_glas_j_cellvta_s0"]; check(r["arm"] == "fm", "DJG = (C)")
for d in ("glas", "consep", "pannuke"):
    u = "f0" if d == "pannuke" else "s0"
    a = {k: by[f"ABL_{d}_{k}_{u}"] for k in ("r4", "r16", "nostain", "enhoff")}
    check(a["r4"]["rank"] == 4 and a["r16"]["rank"] == 16 and a["nostain"]["rank"] == 8
          and a["enhoff"]["rank"] == 8, f"ABL {d}: rank 4 / 16 only in the rank runs")
    check(a["nostain"]["stain"] == "none" and a["r4"]["stain"] == "randstainna", f"ABL {d}: stain off only in nostain")
    check(not a["enhoff"]["enh"] and a["r4"]["enh"] and all(x["fixed"] for x in a.values())
          and all(x["arm"] == "fm0" for x in a.values()), f"ABL {d}: (B), refined pipeline, enh off only in enhoff")
    check(all(x["select"] == ("object_dice" if d == "glas" else "aji_full") for x in a.values())
          and all(x["split"] == (("fold", 0) if d == "pannuke" else ("carve",)) for x in a.values()),
          f"ABL {d}: selection + split of the the full-label table baseline")
r = by["FMmu0_glas_s1"]; check(r["mu"] == 0.0 and r["arm"] == "fm" and r["enh"] and r["fixed"], "mu=0 = (C), the full-label table recipe")
r = by["FMlam2_pannuke_f1"]; check(r["lam"] == 2.0 and r["split"] == ("fold", 1), "lambda=2 on PanNuke fold 1")
r = by["PNMIX_pannuke_K4_s2"]; check((r["arm"], r["split"], r["trainer"], r["lam_cons"]) == ("fm_mix", ("psemi", 4), "semi", 1.0),
                                     "PanNuke K=4 F = split, co-training")
r = by["PNK_pannuke_K8_s0"]; check((r["arm"], r["lam_cons"]) == ("fm_k", 0.0), "PanNuke K=8 C = no co-training")

# ---------------------------------------------------------------- 5. tier-6 statistics spec
print("5. tier-6 McNemar / TOST spec")
SP, CO, REF = ns["T5_SPEC"], ns["T5_CONTRASTS"], ns["T5_REF"]
for d in ("glas", "consep", "pannuke"):
    check(list(SP[(d, "k16")]) == list("BCDEF"), f"{d} K=16 cell has B, C, D, E, F")
check(CO["k16"] == [("C", "B"), ("D", "B"), ("E", "B"), ("F", "B"), ("C", "D"), ("F", "E"), ("F", "C")],
      "K=16 contrasts = the master table's")
miss = [t for s in SP.values() for L in s.values() for t in L if not t.startswith("A_") and t not in REF]
check(not miss, f"every re-scored tag has a stored reference {miss[:3]}")
for s in SP.values():
    for L in s.values():
        for t in L:
            u, rep = ns["t5_unit_rep"](t)
            assert (u.startswith("f") and rep == 0) or (u == "all" and rep in (0, 1, 2)), t
check(True, "every tag parses to its seed / fold")
up = {p.name.replace(".slim.pt", "") for p in (ROOT / "kaggle_tiers").rglob("*.slim.pt")}
need = {t for k, s in SP.items() for L in s.values() for t in L if k[1] == "k16" or k[0] == "glas"}
if up:      # the 59 + 18 trained checkpoints are not in the release (1 GB); check only when present
    check(need <= up, f"all {len(need)} slims tier 6 re-scores are in tier5_upload / tier6_upload "
          f"(missing {sorted(need - up)[:4]})")
else:
    print(f"  skip the slim-file check ({len(need)} checkpoints are listed in kaggle_tiers/*_upload/sources.json)")
rng = np.random.RandomState(0)
recs = {}
for L, ts in SP[("consep", "k16")].items():
    for t in ts:
        recs[t] = {"aji": rng.rand(14), "bpq": rng.rand(14), "flags": (rng.rand(100) > .4).astype(np.uint8),
                   "n_gt": np.full(14, 0)}
st = ns["t5_stats"](SP[("consep", "k16")], CO["k16"], recs)
check(sorted(st["contrasts"]) == sorted(f"{a}-{b}" for a, b in CO["k16"]), "t5_stats runs all 7 K=16 contrasts")

print("\nRESULT:", "ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
