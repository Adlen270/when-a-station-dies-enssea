"""UM-C1 resumable runner: pre-registration written before each experiment, results checkpointed to Drive after each
experiment, failures isolated, wall-clock ceiling enforced (checkpoint and stop rather than reduce scope)."""

import importlib
import json
import time
import traceback
from pathlib import Path

import torch

from .common import C1Data, Ctx, jdump, require_l4

EXPERIMENTS = [("UM-C1-A", "temporal", "Temporal intelligence"), ("UM-C1-B", "spatial", "Spatial intelligence"),
               ("UM-C1-E", "disruption", "Disruption intelligence"), ("UM-C1-C", "multitask", "Multi-task intelligence"),
               ("UM-C1-D", "regime", "Regime intelligence"), ("UM-C1-F", "representation", "Representation intelligence"),
               ("UM-C1-G", "predictability", "Predictability intelligence")]


class Logger:
    def __init__(self, path):
        self.path = Path(path); self.t0 = time.time()

    def __call__(self, msg):
        line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - self.t0) / 60:5.1f} min] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def load_status(out):
    p = Path(out) / "status.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def run_all(out, cache, root, select="all", force=False, max_minutes=150, stations=None, data=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "run_log.txt")
    device, gpu = require_l4()
    log(f"device: {gpu}")
    t_start = time.time()
    status = load_status(out)
    pending_c1 = [e for e in EXPERIMENTS if (select == "all" or e[0] in select) and (force or status.get(e[0], {}).get("state") != "done"
                                                                                    or not (out / e[0] / "result.json").exists())]
    if data is None and pending_c1:
        log("loading training rows to the device ...")
        data = C1Data(cache, root, device, stations=stations)
        log(f"loaded {data.N} stations x {data.T} steps ({(time.time() - t_start):.0f} s); "
            f"GPU memory {torch.cuda.memory_allocated() / 2 ** 30:.2f} GB" if device == "cuda" else f"loaded {data.N} stations")
    ctx = Ctx(data, out, device, gpu, log=log)
    status = load_status(out)
    todo = [e for e in EXPERIMENTS if select == "all" or e[0] in select]
    for eid, mod, title in todo:
        st = status.get(eid, {})
        if st.get("state") == "done" and (out / eid / "result.json").exists() and not force:
            log(f"{eid} {title}: already done ({st.get('elapsed_s')} s) - skipped (force=True to rerun)")
            continue
        used = (time.time() - t_start) / 60
        if used > max_minutes:
            log(f"STOP: wall-clock ceiling {max_minutes} min reached ({used:.1f}); remaining experiments left for resume")
            break
        m = importlib.import_module(f"src.research.{mod}")
        (out / eid).mkdir(parents=True, exist_ok=True)
        jdump(dict(m.PREREG, registered_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), out / eid / "prereg.json")
        status[eid] = dict(state="running", started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        jdump(status, out / "status.json")
        log(f"{eid} {title}: running ...")
        t0 = time.time()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            r = m.run(ctx)
            figs = m.figures(out, ctx.figdir)
            status[eid] = dict(state="done", elapsed_s=round(time.time() - t0, 1), figures=figs,
                               peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if device == "cuda" else None,
                               findings={f["fid"]: f["status"] for f in r.get("findings", [])})
            log(f"{eid} done in {time.time() - t0:.0f} s; findings " + ", ".join(f"{k}={v}" for k, v in status[eid]["findings"].items()))
        except Exception as e:
            status[eid] = dict(state="failed", elapsed_s=round(time.time() - t0, 1), error=repr(e), traceback=traceback.format_exc())
            log(f"{eid} FAILED: {e!r} (traceback in status.json); continuing with the next experiment")
        jdump(status, out / "status.json")
        if device == "cuda":
            torch.cuda.empty_cache()
    # UM-C2 validation-strategy checks (same notebook; separate Drive folder MyDrive/UM-C2)
    sel2 = "all" if select == "all" else [e for e in select if str(e).startswith("UM-C2")]
    if sel2:
        try:
            from ..validation import run_c2
            c2out = out.parent.parent / "UM-C2" / "results"
            run_c2.run_all(c2out, cache, root, device, log=log, select=sel2, force=force,
                           archive_to=c2out.parent / "UM-C2_review.zip")
        except Exception as e:
            log(f"UM-C2 FAILED: {e!r}\n{traceback.format_exc()}")
    log(f"session total {(time.time() - t_start) / 60:.1f} min")
    return status, data
