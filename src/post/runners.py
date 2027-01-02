"""Supplementary wrappers around the frozen runners (subclasses only; frozen files are never edited).

  C5Post   : C5Runner (A3 seed 1, A3-direct) under the approved C5 protocol (reduced, 4-epoch cap, patience 2, refit).
  C3Post   : C3 Runner (B09 seed 1) under the original C3 protocol (8-epoch cap, patience 2, refit).
  C3BPost  : C3B STGCN runner (diagnostic protocol: 3-epoch cap, no refit) with the POST-05 diagonal support model 'B13S'.
All three charge the UM-POST wall-clock ledger: the frozen per-epoch budget checks see the UM-POST spend and cap, and every check
also heartbeats the ledger and mirrors resumable checkpoints (tick)."""

import numpy as np

from ..architectures.runner import C5Runner
from ..baselines.runner import Runner
from ..stgnn import config as SC
from ..stgnn import models as SM
from ..stgnn import runner as SR
from ..stgnn.runner import C3B
from . import config as C


def diag_support(n):
    """POST-05 support: the scaled Laplacian of the self-loop-only graph. With A = I, D = I and L = I - D^-1/2 A D^-1/2 = 0, so
    L~ = 2 L / lambda_max - I = -I for every lambda_max > 0. Chebyshev terms: T0 x = x, T1 x = -x, T2 x = 2 L~ T1 x - T0 x = x.
    No information moves between stations; K = 3 and every parameter tensor are unchanged. (The frozen scaled_laplacian() removes
    self-loops and rejects isolated nodes, so it is deliberately not used.)"""
    return (-np.eye(n, dtype=np.float32))


class _PostMixin:
    post = None          # PostLedger
    tick = None          # callable(job_dir) -> None (heartbeat + checkpoint mirror), rate-limited by the caller

    def spent_hours(s):
        return s.post.spent_cu() / s.post.rate

    def arm(s):
        """Sets the frozen per-job GPU-hour cap so that the C3 run_job check stops at the UM-POST effective cap minus reserve."""
        s.S["budget_gpu_hours"] = max(1e-6, (s.post.effective_cap() - s.post.reserve_cu()) / s.post.rate)

    def _wrap(s, check, jd):
        def c():
            if check is not None:
                check()
            s.post.check()
            if s.tick is not None:
                s.tick(jd)
        return c

    def _neural(s, mid, task, E, val, cfg, seed, jd, check):
        return super()._neural(mid, task, E, val, cfg, seed, jd, s._wrap(check, jd))


class C5Post(_PostMixin, C5Runner):
    def __init__(s, out, cache=None, post=None, tick=None, **kw):
        st = {**dict(models=["A3", "A3-direct"], approved_full=False, robustness=False, tasks=C.Q_TASKS), **C.C5_PROTOCOL,
              **kw.pop("settings", {})}
        super().__init__(out, cache, settings=st, **kw)
        s.post, s.tick = post, tick


class C3Post(_PostMixin, Runner):
    def __init__(s, out, cache=None, post=None, tick=None, **kw):
        st = {"models": ["B09"], **C.C3_PROTOCOL, **kw.pop("settings", {})}
        super().__init__(out, cache, settings=st, **kw)
        s.post, s.tick = post, tick


B13S_NAME = "STGCN, diagonal self-only Chebyshev support (L~ = -I, K = 3; no propagation between stations)"


class C3BPost(C3B):
    def __init__(s, out, cache=None, post=None, tick=None, **kw):
        st = {**SR.SETTINGS, "models": ("B13", "B13S"), **C.STGCN_PROTOCOL, **kw.pop("settings", {})}
        super().__init__(out, cache, settings=st, **kw)
        s.post, s.tick = post, tick
        SC.REFERENCES.setdefault("B13S", SC.REFERENCES["B13"])                # runtime registry only (job config.json text)
        SC.DEVIATIONS.setdefault("B13S", list(SC.DEVIATIONS["B13"]) + [
            "UM-POST POST-05: the Chebyshev support is the diagonal L~ = -I (scaled Laplacian of the self-loop-only graph), so the "
            "spatial layer mixes channels within each station only. K = 3, every parameter tensor and NodeLayerNorm are unchanged."])

    def cfg(s, mid):
        if mid == "B13S":
            c = SC.model_config("B13", s.S)
            c.update(id="B13S", name=B13S_NAME, graph="self_diagonal", support="L~ = -I (scaled Laplacian of A = I)",
                     experiment="POST-05", label=C.LABEL)
            return c
        return super().cfg(mid)

    def make(s, cfg, task):
        if cfg.get("id") == "B13S":
            sup = dict(s.sup, cheb=diag_support(s.N))
            return lambda: SM.build(cfg, task, sup, s.N)
        return super().make(cfg, task)

    def gate(s, mid, task, fold):                     # experiment-level gate in the driver; in-training check below
        return None

    def units_spent(s):
        return s.post.spent_cu()

    def run_job(s, mid, task, fold, seed=0):
        s.S.update(units_budget=s.post.effective_cap() - s.post.reserve_cu(), units_per_hour=s.post.rate, gpu_hours_budget=None)
        jd = s.jobdir(mid, task, fold, seed)
        orig = SR.train_phase

        def tp(*a, check=None, **k):                  # in-memory wrapper for this call only (frozen module file untouched)
            return orig(*a, check=_PostMixin._wrap(s, check, jd), **k)
        SR.train_phase = tp
        try:
            return super().run_job(mid, task, fold, seed)
        finally:
            SR.train_phase = orig
