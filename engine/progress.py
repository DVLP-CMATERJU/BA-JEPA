"""Human-readable progress + ETA prints for the long phases.

These helpers show what is running and how much is left:
  * a clear banner per phase,
  * per-epoch lines with loss, throughput, % done, elapsed, and ETA,
  * a periodic heartbeat inside long inner loops (so a silent terminal never
    looks like a hang).

Pure stdlib, no deps.  Every print is flushed so Kaggle's log streams live.
"""
from __future__ import annotations

import time


def fmt_dur(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def banner(title: str, **kv) -> None:
    line = "=" * 72
    print("\n" + line, flush=True)
    print(f"  {title}", flush=True)
    for k, v in kv.items():
        print(f"    - {k}: {v}", flush=True)
    print(line, flush=True)


class EpochMeter:
    """Tracks wall-clock across a fixed number of epochs and prints ETA lines."""

    def __init__(self, total_epochs: int, start_epoch: int = 0, label: str = ""):
        self.total = max(1, total_epochs)
        self.start_epoch = start_epoch
        self.label = label
        self.t0 = time.time()
        self._done_since_start = 0

    def end_epoch(self, epoch: int, **metrics) -> None:
        """Call after finishing ``epoch`` (0-based).  Prints a progress line with
        ETA based on the average time per epoch THIS session."""
        self._done_since_start += 1
        elapsed = time.time() - self.t0
        per = elapsed / max(1, self._done_since_start)
        remaining = self.total - (epoch + 1)
        eta = per * remaining
        pct = 100.0 * (epoch + 1) / self.total
        mtxt = "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in metrics.items())
        lab = f"[{self.label}] " if self.label else ""
        print(f"{lab}epoch {epoch + 1}/{self.total} ({pct:5.1f}%)  {mtxt}  "
              f"| {fmt_dur(per)}/ep  elapsed {fmt_dur(elapsed)}  "
              f"ETA {fmt_dur(eta)}", flush=True)


class Heartbeat:
    """Prints a one-line pulse at most every ``period`` seconds inside a loop."""

    def __init__(self, period_sec: float = 60.0, label: str = ""):
        self.period = period_sec
        self.label = label
        self.last = time.time()
        self.t0 = time.time()

    def beat(self, done: int, total: int, **kv) -> None:
        now = time.time()
        if now - self.last < self.period:
            return
        self.last = now
        elapsed = now - self.t0
        rate = done / max(1e-6, elapsed)
        eta = (total - done) / max(1e-6, rate)
        pct = 100.0 * done / max(1, total)
        extra = "  ".join(f"{k}={v}" for k, v in kv.items())
        lab = f"[{self.label}] " if self.label else ""
        print(f"{lab}  {done}/{total} ({pct:5.1f}%)  {rate:.1f}/s  "
              f"elapsed {fmt_dur(elapsed)}  ETA {fmt_dur(eta)}  {extra}", flush=True)
