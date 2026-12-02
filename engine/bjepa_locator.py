"""Locate and import the proven ``bjepa`` package (single source of truth).

The engine deliberately does NOT fork the library (encoder, SSL step, losses,
watershed, metrics).  It imports them from the existing ``B-JEPA/bjepa`` package
and only adds the GlaS+PanNuke data path, native-resolution eval, the no-encoder
guard, cross-session resume, and progress prints.

A copy of the library is BUNDLED at ``engine/B-JEPA/`` so the folder is
self-contained — attach only this one dataset on Kaggle, nothing else.

Resolution order for the repo that contains ``bjepa/config.py``:
    1. $BJEPA_REPO
    2. sibling  ../B-JEPA          (the dev layout on this machine)
    3. bundled  ./B-JEPA           (self-contained Kaggle layout)
    4. any parent dir's  B-JEPA
    5. /kaggle/input/**/bjepa/config.py  (any attached code Dataset)

If the package is somehow missing this raises a clear, actionable error instead
of failing deep inside an import.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_CACHED: Path | None = None


def find_bjepa_repo() -> Path:
    global _CACHED
    if _CACHED is not None:
        return _CACHED
    cands = []
    env = os.environ.get("BJEPA_REPO", "")
    if env:
        cands.append(Path(env))
    cands.append(_HERE.parent / "B-JEPA")     # sibling (this machine's layout)
    cands.append(_HERE / "B-JEPA")            # bundled inside
    for up in _HERE.parents:                  # search upward
        cands.append(up / "B-JEPA")
    ki = Path("/kaggle/input")
    if ki.exists():
        for d in ki.rglob("bjepa/config.py"):
            cands.append(d.parent.parent)
    seen = set()
    for c in cands:
        c = Path(c)
        if c in seen:
            continue
        seen.add(c)
        if (c / "bjepa" / "config.py").exists():
            _CACHED = c
            return c
    raise RuntimeError(
        "Could not find the B-JEPA package (need <repo>/bjepa/config.py).\n"
        "  -> Set $BJEPA_REPO to the B-JEPA folder, OR attach the B-JEPA code\n"
        "     dataset next to the engine on Kaggle.\n"
        f"  searched from: {_HERE}")


def ensure_importable() -> Path:
    """Put the B-JEPA repo (and this folder) on sys.path; return the repo path."""
    repo = find_bjepa_repo()
    for p in (str(repo), str(_HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return repo
