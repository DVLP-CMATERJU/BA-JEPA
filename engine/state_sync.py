"""Cross-session resume — the fix for "Kaggle stopped at 6 h and restarted at 0%".

The problem
-----------
Kaggle writes only to ``/kaggle/working`` (the committed *output*), but mounts
previous work read-only under ``/kaggle/input/<your-state-dataset>``.  The stage
scripts checkpoint to ``/kaggle/working/bjepa_state/...`` and resume from that
SAME path — so a FRESH session (new kernel after the cutoff) starts empty and
recomputes everything.

The fix
-------
``restore_state()`` runs at the top of every phase: if the working state dir is
missing a stage's output but a committed input Dataset has it, it COPIES it into
working first.  Then the normal checkpoint-resume logic finds it and continues.

Workflow on Kaggle (documented in README):
  1. Run Phase 0(+1) with "Save & Run All (Commit)"  -> 9 h headless, survives a
     closed laptop.  Output is saved.
  2. "Create Dataset from output" (or update the existing ``bjepa-v31-state``).
  3. Next session: attach that Dataset; restore_state() copies it into working
     and the run resumes exactly where it stopped.

Everything here is best-effort and idempotent; if there is nothing to restore it
is a no-op.
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import List

# stage subdirectories under state_root that are worth restoring/committing.
_STAGE_DIRS = ["stage0_cache", "stage1_ssl", "stage2_bench"]


def _truthy(key: str, default: str = "1") -> bool:
    return os.environ.get(key, default).strip().lower() in ("1", "true", "yes", "on")


def find_committed_state(code_dir: str = None,
                         search_roots=("/kaggle/input",)):
    """Locate a committed state dir by CONTENT, not by name.

    Works for ANY folder name — ``bjepa_state``, ``bjepa_state copy`` (note the
    space), a Kaggle dataset slug, etc. — because it looks for a directory that
    directly contains a ``stage1_ssl`` or ``stage0_cache`` subdir.

    Preference: a state dir OUTSIDE ``code_dir`` (a dedicated committed-output
    dataset, e.g. your freshly-pretrained encoder) over one bundled inside the
    code dataset (the seed state); ties broken by most-recently-modified.
    Returns an absolute path (str) or ``None``.
    """
    import glob
    code_dir = os.path.abspath(code_dir) if code_dir else None
    roots = list(search_roots) + ([code_dir] if code_dir else []) + ["."]
    found = []
    for base in roots:
        if not base or not os.path.isdir(base):
            continue
        for marker in ("stage1_ssl", "stage0_cache"):
            for p in glob.glob(os.path.join(base, "**", marker), recursive=True):
                if os.path.isdir(p):
                    found.append(os.path.abspath(os.path.dirname(p)))
    state_dirs = sorted(set(found))
    if not state_dirs:
        return None
    outside = [d for d in state_dirs
               if not (code_dir and d.startswith(code_dir + os.sep))]
    pool = outside or state_dirs
    return max(pool, key=lambda d: os.path.getmtime(d))


def _copytree(src: Path, dst: Path) -> int:
    """Copy src -> dst (merge), skipping files that already exist in dst.
    Returns number of files copied."""
    n = 0
    for root, _dirs, files in os.walk(src):
        rel = Path(root).relative_to(src)
        out = dst / rel
        out.mkdir(parents=True, exist_ok=True)
        for f in files:
            d = out / f
            if d.exists():
                continue
            shutil.copy2(Path(root) / f, d)
            n += 1
    return n


def restore_state(cfg, verbose: bool = True) -> dict:
    """If ``cfg.input_state`` holds committed stage outputs that are absent from
    ``cfg.state_root``, copy them into working so the run resumes.

    Returns a dict of {stage_dir: files_copied}.
    """
    cfg.ensure_dirs()
    root = Path(cfg.state_root)
    inp = getattr(cfg, "input_state", None)
    report: dict = {}
    if inp is None:
        if verbose:
            print("[resume] no input state Dataset mounted -> fresh working dir "
                  f"({root})")
        return report
    inp = Path(inp)
    if verbose:
        print(f"[resume] checking committed state at: {inp}")
    # The 25k Phikon cache is ~10 GB.  By default we copy it into working (proven,
    # safe).  Set BJEPA_RESTORE_CACHE=0 (e.g. in the benchmark-only notebook) to
    # SKIP that copy — Phase 0/1 then read the cache read-only from the input
    # dataset via cfg.resolve_read, keeping working lean and start-up fast.
    restore_cache = _truthy("BJEPA_RESTORE_CACHE", "1")
    stages = list(_STAGE_DIRS)
    if not restore_cache:
        stages = [s for s in stages if s != "stage0_cache"]
        if verbose:
            print("[resume]   BJEPA_RESTORE_CACHE=0 -> not copying stage0_cache "
                  "(read read-only from the input dataset).")
    for sd in stages:
        src = inp / sd
        if not src.exists():
            continue
        dst = root / sd
        # only restore if working is missing this stage's key marker
        copied = _copytree(src, dst)
        report[sd] = copied
        if verbose and copied:
            print(f"[resume]   restored {sd}: copied {copied} file(s) input -> working")
    if verbose and not any(report.values()):
        print("[resume]   nothing to restore (working already has the latest, "
              "or the Dataset is empty)")
    return report


def commit_hint(cfg) -> None:
    """Print the exact next-step so the user can persist progress across sessions."""
    root = Path(cfg.state_root)
    size_gb = _dir_size_gb(root)
    print("\n" + "=" * 70)
    print("[commit] To survive the Kaggle session cutoff and RESUME next time:")
    print("[commit]   1. Let this finish, or hit the 'Save Version (Commit)' so")
    print("[commit]      /kaggle/working is persisted (use 'Save & Run All').")
    print(f"[commit]   2. Working state dir is {root}  (~{size_gb:.1f} GB).")
    print("[commit]   3. Output -> 'New Dataset' (or update 'bjepa-v31-state').")
    print("[commit]   4. Next run: attach that Dataset; resume is automatic.")
    print("=" * 70 + "\n")


def _dir_size_gb(path: Path) -> float:
    total = 0
    for root, _d, files in os.walk(path):
        for f in files:
            try:
                total += (Path(root) / f).stat().st_size
            except OSError:
                pass
    return total / 1e9


class Periodic:
    """Tiny timer to gate periodic side-effects (e.g. extra checkpoints)."""

    def __init__(self, period_sec: float):
        self.period = period_sec
        self.last = time.time()

    def due(self) -> bool:
        if time.time() - self.last >= self.period:
            self.last = time.time()
            return True
        return False
