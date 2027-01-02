"""UM-POST compute ledger: wall-clock charging of every session (setup, idle and reporting included) at the measured CU rate,
a hard cap (12 CU) that also protects a minimum balance (3 CU), experiment-level gates on conservative upper estimates and an
in-training check that stops at the cap. Persisted in the output root and included in every resume snapshot."""

import json
import time
from pathlib import Path

from ..baselines.train import BudgetStop
from . import config as C


class BudgetSkip(Exception):
    pass


def _utc(ts=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


class PostLedger:
    def __init__(s, path, rate=C.RATE_CU_PER_H, balance_now=None, cap_cu=C.BUDGET["cap_cu"], protect_cu=C.BUDGET["protect_cu"],
                 reserve_h=C.BUDGET["report_reserve_h"], pre_cell_minutes=C.BUDGET["pre_cell_minutes"], clock=time.time, start=True,
                 t_start=None):
        s.p, s.clock = Path(path), clock
        s.d = json.loads(s.p.read_text(encoding="utf-8")) if s.p.exists() else dict(version=C.VERSION, label=C.LABEL, sessions=[],
                                                                                     experiments={}, events=[])
        s.rate, s.cap, s.protect, s.reserve_h = float(rate), float(cap_cu), float(protect_cu), float(reserve_h)
        if start:
            now = s.clock()
            t0 = min(now, t_start) if t_start else now                     # notebook start (setup before execute() is charged)
            s.d["sessions"].append(dict(start_utc=_utc(t0), start=t0 - 60 * pre_cell_minutes, last=now, rate=s.rate,
                                        balance_at_start=balance_now, pre_cell_minutes=pre_cell_minutes))
            if s.d.get("first_balance") is None and balance_now is not None:
                s.d["first_balance"] = float(balance_now)
            s.save()

    # ------------------------------------------------------------------ accounting
    def save(s):
        if s.d["sessions"]:
            s.d["sessions"][-1]["last"] = s.clock()
        s.p.parent.mkdir(parents=True, exist_ok=True)
        tmp = s.p.with_suffix(".tmp")
        tmp.write_text(json.dumps(s.d, indent=1, default=str), encoding="utf-8")
        tmp.replace(s.p)

    def spent_cu(s):
        """Wall-clock CU of all sessions (the current one up to now). If a balance was reported at a later session start,
        the measured drop since the first balance is used when it is larger (time lost after the last heartbeat)."""
        led = 0.0
        for i, x in enumerate(s.d["sessions"]):
            end = s.clock() if i == len(s.d["sessions"]) - 1 else x["last"]
            led += max(0.0, end - x["start"]) / 3600 * x["rate"]
        fb = s.d.get("first_balance")
        meas = [fb - x["balance_at_start"] for x in s.d["sessions"][1:] if fb is not None and x.get("balance_at_start") is not None]
        prior = max(meas) if meas else 0.0
        cur = s.d["sessions"][-1] if s.d["sessions"] else None
        cur_cu = (s.clock() - cur["start"]) / 3600 * cur["rate"] if cur and len(s.d["sessions"]) > 1 else 0.0
        return max(led, prior + cur_cu)

    def effective_cap(s):
        fb = s.d.get("first_balance")
        return min(s.cap, fb - s.protect) if fb is not None else s.cap

    def reserve_cu(s):
        return s.reserve_h * s.rate

    def remaining_job_hours(s):
        return max(0.0, (s.effective_cap() - s.reserve_cu() - s.spent_cu()) / s.rate)

    # ------------------------------------------------------------------ planning and gates
    def plan(s, selected, upper_h, setup_h=0.0):
        """Experiments that fit on upper estimates, in order; POST-06 is dropped first. Returns dict(included, dropped, ...)."""
        sel = [e for e in C.ORDER if e in selected]
        dropped = []
        def total(xs):
            return s.spent_cu() + (setup_h + sum(upper_h[e] for e in xs)) * s.rate + s.reserve_cu()
        for e in C.OMIT_FIRST:
            if e in sel and total(sel) > s.effective_cap():
                sel.remove(e); dropped.append(e)
        return dict(included=sel, dropped_to_fit=dropped, projected_upper_cu=round(total(sel), 3), effective_cap_cu=s.effective_cap(),
                    fits_on_upper=total(sel) <= s.effective_cap(), spent_cu=round(s.spent_cu(), 3), rate=s.rate)

    def gate(s, exp_id, upper_h):
        need = s.spent_cu() + upper_h * s.rate + s.reserve_cu()
        if need > s.effective_cap():
            s.event(exp_id, "skipped_budget", f"spent {s.spent_cu():.2f} + upper {upper_h * s.rate:.2f} + reserve {s.reserve_cu():.2f} CU "
                                              f"> cap {s.effective_cap():.2f} CU")
            raise BudgetSkip(f"{exp_id}: needs {need:.2f} CU on the upper estimate > effective cap {s.effective_cap():.2f} CU")

    def check(s):
        if s.spent_cu() + s.reserve_cu() > s.effective_cap():
            raise BudgetStop(f"UM-POST cap reached: spent {s.spent_cu():.2f} CU + reserve {s.reserve_cu():.2f} > {s.effective_cap():.2f} CU")

    def event(s, exp_id, state, note=""):
        s.d["events"].append(dict(utc=_utc(), experiment=exp_id, state=state, note=note, spent_cu=round(s.spent_cu(), 3)))
        s.d["experiments"].setdefault(exp_id, {})["state"] = state
        s.save()
