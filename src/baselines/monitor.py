"""Resource sampling (peak host RSS, peak device memory incl. non-PyTorch allocations such as XGBoost) and numerical guards
(NaN / Inf / invalid rates / invalid probabilities) for UM-C3. Guards fail closed inside the evaluation population and record
everything else as numerical warnings.
"""

import os
import threading
import time

import numpy as np


def _host_rss():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss
    except Exception:
        try:
            with open("/proc/self/statm") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except Exception:
            return None


def _host_available():
    try:
        import psutil
        return psutil.virtual_memory().available
    except Exception:
        return None


class Sampler:
    """Background thread sampling host RSS, host available memory and device-wide used memory (cudaMemGetInfo) every `dt` s.
    `window()` returns peaks since the previous `reset()`; `session()` the peaks since start."""

    def __init__(self, cuda=False, dt=0.25):
        self.cuda, self.dt = cuda, dt
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.base_dev = self._dev()
        self.sess = dict(host_rss_peak_gb=0.0, device_used_peak_gb=0.0, host_available_min_gb=None)
        self.win = dict(self.sess)
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _dev(self):
        if not self.cuda:
            return None
        try:
            import torch
            f, t = torch.cuda.mem_get_info()
            return (t - f) / 2 ** 30
        except Exception:
            return None

    def sample(self):
        r, a, d = _host_rss(), _host_available(), self._dev()
        with self._lock:
            for st in (self.sess, self.win):
                if r is not None:
                    st["host_rss_peak_gb"] = max(st["host_rss_peak_gb"], r / 2 ** 30)
                if d is not None:
                    st["device_used_peak_gb"] = max(st["device_used_peak_gb"], d)
                if a is not None:
                    st["host_available_min_gb"] = a / 2 ** 30 if st["host_available_min_gb"] is None else min(st["host_available_min_gb"], a / 2 ** 30)

    def _run(self):
        while not self._stop.is_set():
            try:
                self.sample()
            except Exception:
                pass
            time.sleep(self.dt)

    def reset(self):
        self.sample()
        with self._lock:
            out = dict(self.win)
            self.win = dict(host_rss_peak_gb=0.0, device_used_peak_gb=0.0, host_available_min_gb=None)
        return out

    def window(self):
        self.sample()
        with self._lock:
            return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.win.items()}

    def session(self):
        self.sample()
        with self._lock:
            return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.sess.items()}

    def stop(self):
        self._stop.set()


class NumericalError(ValueError):
    pass


def check_predictions(pred, m, task, tol_sum=1e-3, rate_model=True):
    """Validate float32 predictions. Inside the evaluation mask any NaN/Inf, a negative count forecast, a non-positive Poisson rate
    (rate_model=True: GLM, XGBoost, neural heads; naive point forecasts may legitimately be 0), a probability
    outside [0, 1] or a probability row not summing to 1 (|sum-1| > tol_sum) raises NumericalError (fail closed). Outside the mask the
    same conditions are only counted (warnings). Returns a summary dict."""
    p = np.asarray(pred)
    if task == "status":
        mk = np.asarray(m, bool)
        fin = np.isfinite(p).all(-1)
        rng = ((p >= 0) & (p <= 1)).all(-1)
        ssum = np.abs(p.sum(-1) - 1)
        bad = ~fin | ~rng | ~(ssum <= tol_sum)
        out = dict(cells=int(mk.size), nan=int(np.isnan(p).any(-1).sum()), inf=int(np.isinf(p).any(-1).sum()),
                   prob_out_of_range=int((~rng & fin).sum()), max_row_sum_dev=float(np.nanmax(ssum)) if ssum.size else 0.0,
                   min_prob=float(np.nanmin(p)) if p.size else None, invalid_in_mask=int((bad & mk).sum()),
                   invalid_outside_mask=int((bad & ~mk).sum()))
    else:
        mk = np.asarray(m, bool)
        fin = np.isfinite(p)
        bad = ~fin | ~((p > 0) if rate_model else (p >= 0))
        out = dict(cells=int(mk.size), nan=int(np.isnan(p).sum()), inf=int(np.isinf(p).sum()), nonpositive=int((fin & (p <= 0)).sum()),
                   negative=int((fin & (p < 0)).sum()), zero_forecasts_in_mask=int(((p == 0) & mk).sum()), rate_model=rate_model,
                   min_rate=float(np.nanmin(p)) if p.size else None, max_rate=float(np.nanmax(p)) if p.size else None,
                   invalid_in_mask=int((bad & mk).sum()), invalid_outside_mask=int((bad & ~mk).sum()))
    if out["invalid_in_mask"]:
        raise NumericalError(f"{out['invalid_in_mask']} invalid predictions inside the evaluation population: {out}")
    return out


def warnings_from(summary, train_hist=None):
    """Human-readable numerical warnings (never silently dropped): invalid values outside the mask, AMP-skipped steps, non-finite
    gradient norms, clipped updates share."""
    w = []
    if summary.get("invalid_outside_mask"):
        w.append(f"{summary['invalid_outside_mask']} invalid predictions outside the evaluation mask (not scored)")
    for r in train_hist or []:
        if r.get("amp_skipped_steps"):
            w.append(f"{r['phase']} epoch {r['epoch']}: {r['amp_skipped_steps']} optimizer steps skipped by the fp16 GradScaler (overflow)")
        if r.get("nonfinite_grad_steps"):
            w.append(f"{r['phase']} epoch {r['epoch']}: {r['nonfinite_grad_steps']} steps with non-finite gradient norm")
        if r.get("holdout_loss") is not None and not np.isfinite(r["holdout_loss"]):
            w.append(f"{r['phase']} epoch {r['epoch']}: non-finite holdout loss")
    return w
