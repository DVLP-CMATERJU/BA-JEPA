"""Dry-run test of kaggle_tier7_A.py, _B.py, _C.py: the real job code, lifted out with ast,
runs against stubs (no GPU, no data).  Checks the exact runs of every tier 7 job, the
order-tagged pairing of the GlaS jobs and the tau_e refresh per folder order."""
import ast, json, os, re, tempfile, traceback, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
fails = []
def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)

def load(fname):
    src = (HERE / fname).read_text(encoding="utf-8")
    return src, ast.parse(src)

def node_src(src, tree, name):
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name:
            return ast.get_source_segment(src, n)
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == name for t in n.targets):
            return ast.get_source_segment(src, n)
    raise KeyError(name)

class Cfg: pass

def make_ns(src, tree, order_name):
    tmp = Path(tempfile.mkdtemp())
    calls = []
    cfg, scfg = Cfg(), Cfg()
    cfg.lora_rank, cfg.lora_alpha = 8, 16.0
    scfg.stain_aug_mode, scfg.tta_mode = "randstainna", "full"
    scfg.full_enc_lr = 2e-5
    scfg.jepa_target_pos, scfg.jepa_occupancy, scfg.jepa_mask_hi = 0.25, 0.10, 0.80
    scfg.hv_marker_thr, scfg.hv_min_size = 0.4, 10
    def reset_defaults():                 # like the real one: every default back
        cfg.lora_rank, cfg.lora_alpha = 8, 16.0
        scfg.stain_aug_mode, scfg.full_enc_lr = "randstainna", 2e-5
        scfg.jepa_target_pos, scfg.jepa_occupancy, scfg.jepa_mask_hi = 0.25, 0.10, 0.80
    def train_job(tag, dataset, arm, seed, epochs, select, enh, fixed, split, trainer="phase2",
                  lam_cons=0.0, est_h=2.0, jepa_mu=None, jepa_lambda=None, decoder="unet",
                  hv=None, tta=None, regime="dora", ema_decay=0.99, target_pos=None,
                  tau_key=None, **extra):
        assert not extra, extra
        tau = json.loads((tmp / "jepa_tau.json").read_text()).get(f"{dataset}_f0") \
            if (tmp / "jepa_tau.json").exists() else None
        calls.append(dict(tag=tag, ds=dataset, arm=arm, seed=seed, epochs=epochs,
                          select=select, enh=enh, fixed=fixed, split=tuple(split),
                          mu=jepa_mu, lam=jepa_lambda, decoder=decoder, hv=hv,
                          regime=regime, rank=cfg.lora_rank, stain=scfg.stain_aug_mode,
                          tau=tau, enc_lr=scfg.full_enc_lr, eta=ema_decay, tp=target_pos,
                          tau_key=tau_key, occ=scfg.jepa_occupancy, mask_hi=scfg.jepa_mask_hi,
                          trainer=trainer, lam_cons=lam_cons))
        reset_defaults()                  # the real train_job ends with reset_defaults()
        return None
    ns = dict(np=np, json=json, os=os, re=re, Path=Path, traceback=traceback,
              hashlib=hashlib, cfg=cfg, scfg=scfg, reset_defaults=reset_defaults,
              train_job=train_job, TIER="7", SEEDS=(0, 1, 2), PANNUKE_FOLDS=(0, 1, 2),
              GLAS_EPOCHS=50, CONSEP_EPOCHS=50, PANNUKE_EPOCHS=15, PROBE_EPOCHS=60,
              MT_LAMBDA_CONS=1.0, JEPA_TARGET_POS=0.25, HAVE_GLAS=True, HAVE_CONSEP=True,
              HAVE_PANNUKE=True, RUN_VERSION="j1", SWF_ENC_LR=1e-4, OUT=tmp, SLIMS=tmp / "slims",
              TAU_JSON=tmp / "jepa_tau.json", torch=None,
              _DEFAULTS={"scfg": {"hv_marker_thr": 0.4, "hv_min_size": 10,
                                  "jepa_occupancy": 0.10}})
    for name in ("PLAN", "PLAN_PARTS_7", "EST_PLAIN", "JEPA_COST_RATIO", "ARCH", "_MIX_ARMS",
                 "_ABL_KINDS", "ORDER_REF", "_ORDER", "ORDER_BLOCKED", "_SWF_EST", "_EFF7_ROWS",
                 "H1X_GRID", "H1X_SLIMS", "_SNS_C", "SNS_BASE_STORED"):
        exec(node_src(src, tree, name), ns)
    for name in ("est", "_subset", "_need", "_abl", "_ocode", "job_GORD7", "job_GABL",
                 "job_GMU0", "job_SWF", "job_AX", "h1x_combos", "h1x_default", "h1x_crossfit",
                 "job_PEFTG", "_sns_c_run", "job_SNS", "job_ETA"):
        exec(node_src(src, tree, name), ns)
    ref = ns["ORDER_REF"]
    def order_check(ds):            # stub: the order of this "session"
        o = order_name[ds]
        n_gt = ref[ds]["n_gt"] if o == "reference" else ref[ds].get("n_gt_tier45", [0])
        return {"dataset": ds, "order": {"reference": "reference (tiers 1-3)",
                                         "t45": "tier 4/5 copy", "other": "unknown"}[o],
                "tau_e": {"reference": ref[ds]["tau"], "t45": 1.35, "other": 1.1}[o],
                "ok": o == "reference",
                "n_gt_sha1": hashlib.sha1(json.dumps(n_gt).encode()).hexdigest()[:8]}
    ns["order_check"] = order_check
    jsrc = node_src(src, tree, "JOBS")
    for nm in set(re.findall(r"\b(job_\w+)\b", jsrc)) - set(ns):
        ns[nm] = lambda sub=None, _n=nm: calls.append({"stub": _n, "sub": sub})
    for nm in ("_supervised", "_lowlabel", "_pn_lowlabel", "_dec"):
        ns.setdefault(nm, lambda *a, **k: None)
    exec(jsrc, ns)
    return ns, calls

def run_plan(ns, calls, order):
    calls.clear()
    for j in order:
        name, _, sub = j.partition(":")
        ns["JOBS"][name](sub or None)
    return [c for c in calls if "tag" in c]

print("0. generated files")
PARTS = ["A", "B", "C"]
for part in PARTS:
    src, _ = load(f"kaggle_tier7_{part}.py")
    check('TIER = "7"' in src and f'PART = "{part}"' in src, f"part {part}: TIER 7 / PART {part}")
tpl, _ = load("_tier_template.py")
for t in "123456":
    s, _ = load(f"kaggle_tier{t}.py")
    check(s == tpl.replace("__TIER__", t).replace("__PART__", ""), f"kaggle_tier{t}.py = template")

all_runs = {}
for part in PARTS:
    src, tree = load(f"kaggle_tier7_{part}.py")
    ns, calls = make_ns(src, tree, {"glas": "t45", "consep": "reference"})
    order = ns["PLAN_PARTS_7"][part]
    print(f"\n{part}. part {part}: {order}")
    check(all(j.partition(":")[0] in ns["JOBS"] for j in order), "every job registered")
    runs = run_plan(ns, calls, order)
    all_runs[part] = runs
    for r in runs:
        print(f"     {r['tag']:34s} {r['arm']:8s} s{r['seed']} ep{r['epochs']} {r['select']:11s} "
              f"enh={r['enh']} reg={r['regime']} dec={r['decoder']} r={r['rank']} "
              f"stain={r['stain']} mu={r['mu']} tau={r['tau']} eta={r['eta']} "
              f"rho+={r['tp']} occ={r['occ']} mh={r['mask_hi']} key={r['tau_key']}")
    tags = [r["tag"] for r in runs]
    check(len(tags) == len(set(tags)), "no duplicate tag")
    est = sum(ns["est"]("glas", r["arm"] in ("fm",)) if r["ds"] == "glas" and r["arm"] in ("fm", "fm0")
              else 0 for r in runs)
    print(f"     (GlaS B / C training estimate {est:.1f} h)")

print("\nA. GABL (file A)")
g = {r["tag"]: r for r in all_runs["A"] if r["tag"].startswith("T7ABL")}
check(set(g) == {f"T7ABL_glas_{k}_o2_s0" for k in ("base", "r4", "r16", "nostain", "enhoff")},
      "baseline + 4 ablations, all tagged with the session order o2")
check(all(r["arm"] == "fm0" and r["seed"] == 0 and r["epochs"] == 50 and
          r["select"] == "object_dice" and r["fixed"] and r["split"] == ("carve",)
          for r in g.values()), "all (B), seed 0, 50 ep, object-Dice selection, carve split")
b = g["T7ABL_glas_base_o2_s0"]
check(b["rank"] == 8 and b["stain"] == "randstainna" and b["enh"], "baseline = rank 8, stain on, enh on")
check(g["T7ABL_glas_r4_o2_s0"]["rank"] == 4 and g["T7ABL_glas_r16_o2_s0"]["rank"] == 16, "rank 4 / 16")
check(g["T7ABL_glas_nostain_o2_s0"]["stain"] == "none" and g["T7ABL_glas_nostain_o2_s0"]["rank"] == 8,
      "stain off only changes the stain")
check(g["T7ABL_glas_enhoff_o2_s0"]["enh"] is False and g["T7ABL_glas_enhoff_o2_s0"]["rank"] == 8,
      "enhanced loss off only changes the loss")

print("\nB. GMU0 (files B + C)")
mu = [r for p in "BC" for r in all_runs[p] if r["tag"].startswith(("T7C_", "T7MU0_"))]
check(sorted(r["tag"] for r in mu) == sorted(
    [f"T7C_glas_o2_s{s}" for s in range(3)] + [f"T7MU0_glas_o2_s{s}" for s in range(3)]),
    "(C) and (C, mu=0) for seeds 0, 1, 2 across files B + C")
check(all(r["arm"] == "fm" and r["epochs"] == 50 and r["select"] == "object_dice" and r["enh"]
          for r in mu), "all (C), 50 ep, object-Dice, enh on (the the full-label table recipe)")
check(all((r["mu"] is None) == r["tag"].startswith("T7C_") for r in mu) and
      all(r["mu"] == 0.0 for r in mu if r["tag"].startswith("T7MU0")), "mu: default vs 0")
check(all(r["tau"] == 1.35 for r in mu), "tau_e = the calibrated value of THIS order (o2: 1.35)")

print("\nC. SWF")
sw = [r for p in "AC" for r in all_runs[p] if r["tag"].startswith("T7SWF")]
check(len(sw) == 6 and {r["arm"] for r in sw} == {"scratch", "student"}, "2 arms x 3 datasets")
check(all(r["regime"] == "full" and r["epochs"] == 60 and r["select"] == "dice" and
          r["hv"] is False and r["seed"] == 0 for r in sw),
      "encoder unfrozen ('full'), 60 ep, Dice selection, no distance head, seed 0 (= (A) recipe)")
check([r["split"] for r in sw if r["ds"] == "pannuke"] == [("fold", 0)] * 2, "PanNuke fold 0")
check(all(r["enc_lr"] == 1e-4 for r in sw), "encoder lr 1e-4 for BOTH arms (not reset after the first)")
check(all(r["enc_lr"] == 2e-5 for p in PARTS for r in all_runs[p] if not r["tag"].startswith(("T7SWF", "T7PEFT"))),
      "every other run keeps the default 2e-5")

print("\nD. AX")
ax = [r for p in "BC" for r in all_runs[p] if r["tag"].startswith("T7A_")]
check(sorted(r["tag"] for r in ax) == sorted(
    [f"T7A_glas_s{s}" for s in range(3)] + [f"T7A_consep_s{s}" for s in range(3)] +
    ["T7A_pannuke_f1", "T7A_pannuke_f2"]), "GlaS / CoNSeP seeds 0-2, PanNuke folds 1-2")
check(all(r["arm"] == "probe" and r["regime"] == "probe" and r["epochs"] == 60 and
          r["select"] == "dice" for r in ax), "(A) recipe: probe, 60 ep, Dice selection")

print("\nE. order switch between sessions")
src, tree = load("kaggle_tier7_A.py")
ns, calls = make_ns(src, tree, {"glas": "reference", "consep": "reference"})
runs = run_plan(ns, calls, ["GORD7", "GABL"])
check(all(r["tag"].endswith("_o1_s0") for r in runs), "study order -> tags _o1_ (new baseline too)")
ns, calls = make_ns(src, tree, {"glas": "other", "consep": "reference"})
runs = run_plan(ns, calls, ["GORD7", "GMU0:0"])
check(all(re.search(r"_x[0-9a-f]{8}_s0$", r["tag"]) for r in runs) and len(runs) == 2,
      "unknown order -> tags _x<sha>_, both partners")

print("\nF. efficiency rows")
rows = [r[0] for r in ns["_EFF7_ROWS"]]
check(rows == ["A", "B", "B + distance head", "C, in training", "E, in training",
               "F, in training", "LoRA", "Full fine-tuning"], "every row of efficiency table except (D) (= network of B)")

print("\nG. PEFTG (file A): GlaS LoRA + full fine-tuning, reference order only")
src, tree = load("kaggle_tier7_A.py")
ns, calls = make_ns(src, tree, {"glas": "reference", "consep": "reference"})
runs = run_plan(ns, calls, ns["PLAN_PARTS_7"]["A"])
pe = [r for r in runs if r["tag"].startswith("T7PEFT")]
check(sorted(r["tag"] for r in pe) == sorted(f"T7PEFT_glas_{g}_o1_s{s}" for g in ("lora", "full")
                                             for s in range(3)), "LoRA + full, seeds 0-2, tag _o1_")
check(all(r["arm"] == "fm0" and r["epochs"] == 50 and r["select"] == "object_dice" and r["enh"]
          and r["fixed"] and r["split"] == ("carve",) and r["seed"] == int(r["tag"][-1])
          for r in pe), "the recipe of the stored FM0_glas runs (B): 50 ep, object Dice, enh, carve")
check({r["regime"] for r in pe} == {"lora", "full"} and all(r["enc_lr"] == 2e-5 for r in pe),
      "regimes lora / full, encoder rate 2e-5")
check(any(c.get("stub") == "job_H1X" and c["sub"] == "glas" for c in calls),
      "file A also runs H1X:glas (GPU job, its maths is checked in J)")
ns, calls = make_ns(src, tree, {"glas": "t45", "consep": "reference"})
b0 = ns["ORDER_BLOCKED"][0]
runs = run_plan(ns, calls, ["PEFTG"])
check(sorted(r["tag"] for r in runs) == sorted(f"T7PEFT_glas_{g}_o2_s{s}" for g in ("lora", "full", "dora")
                                               for s in range(3)) and ns["ORDER_BLOCKED"][0] == b0,
      "o2 session: PEFTG runs LoRA + full + same-order DoRA reference, tags _o2_, not blocked")

print("\nH. SNS: (C) with rho+, tau_o, final masking ratio")
sn = ([r for p in PARTS for r in all_runs[p] if r["tag"].startswith("T7SNS_")]
      + [r for r in all_runs["A"] if r["tag"].startswith("T7C_glas_")])
ks = ("rp10", "rp40", "occ05", "occ20", "mh60", "mh90")
exp = ({"T7C_glas_o2_s0"} | {f"T7SNS_glas_{k}_o2_s0" for k in ks} |
       {f"T7SNS_consep_{k}_o1_s0" for k in ks} | {f"T7SNS_pannuke_{k}_o0_f0" for k in ks})
check({r["tag"] for r in sn} == exp, "GlaS base + 6, CoNSeP 6, PanNuke 6 (stored bases)")
check(sum(r["tag"] == "T7C_glas_o2_s0" for r in sn) == 1, "GlaS base trained once (file A)")
check(all(r["arm"] == "fm" and r["seed"] == 0 and r["enh"] and r["fixed"] for r in sn),
      "all (C), seed 0, enh, image-level recipe")
check(all(r["epochs"] == {"glas": 50, "consep": 50, "pannuke": 15}[r["ds"]] and
          r["select"] == {"glas": "object_dice", "consep": "aji_full", "pannuke": "aji_full"}[r["ds"]]
          and r["split"] == (("fold", 0) if r["ds"] == "pannuke" else ("carve",)) for r in sn),
      "epochs / selection / split of the full-label runs")
for r in sn:
    k = r["tag"].split("_")[2] if r["tag"].startswith("T7SNS") else "base"
    ok = (r["tp"] == {"rp10": 0.10, "rp40": 0.40}.get(k) and
          abs(r["occ"] - {"occ05": 0.05, "occ20": 0.20}.get(k, 0.10)) < 1e-12 and
          abs(r["mask_hi"] - {"mh60": 0.60, "mh90": 0.90}.get(k, 0.80)) < 1e-12 and
          (r["tau_key"] is None) == (k in ("base", "mh60", "mh90")))
    check(ok, f"{r['tag']}: only its factor changed (rho+={r['tp']} occ={r['occ']} "
              f"mh={r['mask_hi']} key={r['tau_key']})")
keys = [r["tau_key"] for r in sn if r["tau_key"]]
check(len(keys) == len(set(keys)) == 12, "a separate tau_e cache key per rate / occupancy")
check(all(r["tau"] == 1.35 for r in sn if r["ds"] == "glas" and r["tau_key"] is None),
      "GlaS default tau_e = this session's order (o2 here)")

print("\nI. ETA: (E) at K=16 with eta 0.95 / 0.999 against 0.99")
et = [r for p in PARTS for r in all_runs[p] if r["tag"].startswith("T7ETA")]
check({r["tag"] for r in et} == {f"T7ETA_{d}_{k}_{o}_s0" for d, o in
                                 (("glas", "o2"), ("consep", "o1"), ("pannuke", "o0"))
                                 for k in ("base", "e95", "e999")}, "3 datasets x 3 decays")
check(all(r["eta"] == {"base": 0.99, "e95": 0.95, "e999": 0.999}[r["tag"].split("_")[2]]
          for r in et), "decay per tag")
check(all(r["arm"] == "mix0" and r["trainer"] == "semi" and r["lam_cons"] == 1.0 and
          r["seed"] == 0 for r in et), "(E) = mix0, Mean-Teacher trainer, lambda_max 1")
check(all((r["split"], r["enh"], r["fixed"], r["select"]) ==
          ((("psemi", 16), True, True, "aji_full") if r["ds"] == "pannuke" else
           (("semi", 16), False, False, "object_dice" if r["ds"] == "glas" else "dice"))
          for r in et), "the low-label recipes of _lowlabel / _pn_lowlabel at K=16")
check(all(r["eta"] == 0.99 for p in PARTS for r in all_runs[p] if not r["tag"].startswith("T7ETA")),
      "every other run keeps eta 0.99")

print("\nJ. H1X cross-fitting (numeric)")
cmb = ns["h1x_combos"]("nuclei")
check(len(cmb) == 30 and (0.4, 10) in cmb and len(ns["h1x_combos"]("gland")) == 40 and
      (0.6, 200) in ns["h1x_combos"]("gland"), "grids hold the defaults (0.4, 10) and (0.6, 200)")
check(ns["h1x_default"]("nuclei", {}) == (0.4, 10) and
      ns["h1x_default"]("gland", {"bnd_thr": 0.6, "min_size": 200}) == (0.6, 200), "defaults")
rng = np.random.RandomState(3)
d = cmb.index((0.4, 10))
units = []
for _ in range(3):
    a = rng.rand(80, 30) * 0.1 + 0.6
    a[:, 7] += 0.2                       # one setting is truly better everywhere
    units.append({"aji": a, "bpq": a - 0.05})
r = ns["h1x_crossfit"](units, cmb, d, crit="aji")
check(abs(r["before"]["aji"] - np.mean([u["aji"][:, d].mean() for u in units])) < 1e-12,
      "before = the default setting = the stored the full-label table mean")
check(r["setting_half0"] == r["setting_half1"] == cmb[7], "the truly better setting is found on both halves")
check(abs(r["after"]["aji"] - np.mean([u["aji"][:, 7].mean() for u in units])) < 1e-12,
      "after = that setting scored on held-out halves")
noise = [{"aji": rng.rand(80, 30), "bpq": rng.rand(80, 30)} for _ in range(3)]
rn = ns["h1x_crossfit"](noise, cmb, d, crit="mean")
check(rn["after"]["aji"] + rn["after"]["bpq"] <= rn["oracle"]["aji"] + rn["oracle"]["bpq"] + 1e-12,
      "cross-fitted gain never above the test optimum")
pn = [{"aji": rng.rand(n, 30), "bpq": rng.rand(n, 30)} for n in (2656, 2523, 2722)]
rp = ns["h1x_crossfit"](pn, cmb, d)
check(rp["before"]["aji"] == float(np.mean([u["aji"][:, d].mean() for u in pn])),
      "PanNuke: folds of different size, mean of per-fold means (as the full-label table)")

print("\nK. every open job is planned in some part")
allj = {j.partition(":")[0] for p in PARTS for j in ns["PLAN_PARTS_7"][p]}
check({"GABL", "GMU0", "EFF7", "SWF", "AX", "H1X", "PEFTG", "SNS", "ETA"} <= allj, str(sorted(allj)))
subs = {j for p in PARTS for j in ns["PLAN_PARTS_7"][p]}
check({"H1X:glas", "H1X:consep", "H1X:pannuke", "ETA:glas", "ETA:consep", "ETA:pannuke"} <= subs,
      "H1X and ETA cover all three datasets")

print("\n" + ("ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}"))
