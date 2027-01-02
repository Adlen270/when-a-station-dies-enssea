"""Cumulative persistent compute ledger with stage caps and the protected reserve.

Every second of runtime wall clock (setup, data loading, checks, profiling, training, evaluation, figures, reporting) is
attributed to the active stage and upserted to ledger.json immediately, so a disconnection never loses spent time. Setup
before the first stage of a session is attributed to that stage. A unit starts only if

    stage spent + MARGIN x profiled estimate + stage report reserve <= stage cap        (stage gate)
    units_before - (session spent + MARGIN x estimate) x rate >= protected reserve      (reserve gate, when the balance is known)

There is no rollover between stages and no automatic increase. Unit outcomes: done | failed | skipped_budget |
partial_budget_stop | skipped_design (pre-registered trigger not met) | blocked (missing prerequisite, reported).
"""

import json
import os
import time
from pathlib import Path

from . import config as C

REPORT_RESERVE_H = 0.08                                       # per stage: final tables/figures of that stage
OUTCOMES = ("done", "failed", "skipped_budget", "partial_budget_stop", "skipped_design", "blocked", "skipped_storage", "not_declared")


class BudgetSkip(Exception):
    """A unit (or the rest of a stage) cannot start within its stage cap or would touch the protected reserve."""


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def jdump(o, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(o, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, p)


def jload(p, default=None):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


class Ledger:
    def __init__(s, path, S, session=None, t0=None, clock=time.time):
        s.p, s.S, s.clock = Path(path), S, clock
        s.d = jload(s.p, dict(entries=[], units=[], stage_status={}))
        for k in ("entries", "units", "stage_status"):
            s.d.setdefault(k, [] if k != "stage_status" else {})
        s.session = session or utc()
        s.mark = t0 if t0 is not None else clock()
        s.stage = None
        s.pending_setup = 0.0                                  # wall clock before the first stage of this session

    # ---------------------------------------------------------------- wall-clock attribution
    def _entry(s, stage):
        for e in s.d["entries"]:
            if e["session"] == s.session and e["stage"] == stage:
                return e
        e = dict(session=s.session, stage=stage, seconds=0.0, utc=utc())
        s.d["entries"].append(e)
        return e

    def tick(s):
        now = s.clock()
        dt = max(0.0, now - s.mark); s.mark = now
        if s.stage is None:
            s.pending_setup += dt
        else:
            e = s._entry(s.stage)
            e["seconds"] = round(e["seconds"] + dt + s.pending_setup, 2); e["utc"] = utc()
            s.pending_setup = 0.0
        jdump(s.d, s.p)

    def begin(s, stage):
        assert stage in C.STAGES, stage
        s.tick()
        s.stage = stage
        s.tick()

    # ---------------------------------------------------------------- queries
    def spent_h(s, stage=None):
        tot = sum(e["seconds"] for e in s.d["entries"] if stage is None or e["stage"] == stage)
        if stage is None or stage == s.stage:
            tot += s.pending_setup + (max(0.0, s.clock() - s.mark) if (stage is None or s.stage == stage) else 0.0)
        return tot / 3600

    def session_h(s):
        return (sum(e["seconds"] for e in s.d["entries"] if e["session"] == s.session) + s.pending_setup + max(0.0, s.clock() - s.mark)) / 3600

    def cap_h(s, stage):
        return C.stage_hours(stage, s.S)

    def remaining_h(s, stage):
        return s.cap_h(stage) - s.spent_h(stage) - REPORT_RESERVE_H

    def cu(s, hours):
        return hours * s.S["units_per_hour"]

    # ---------------------------------------------------------------- gates
    def gate(s, stage, est_seconds, what=""):
        s.tick()
        need = s.S["margin"] * float(est_seconds) / 3600
        if not (need == need) or need < 0:
            raise BudgetSkip(f"{what}: no valid cost estimate")
        rem = s.remaining_h(stage)
        if need > rem:
            raise BudgetSkip(f"{stage} {what}: estimate {need:.3f} h (x{s.S['margin']}) > remaining {rem:.3f} h of the "
                             f"{s.cap_h(stage):.2f} h stage cap ({s.S['stage_cu'][stage]} CU)")
        ub = s.S.get("units_before")
        if ub is not None:
            after = float(ub) - s.cu(s.session_h() + need)
            if after < s.S["reserve_cu"]:
                raise BudgetSkip(f"{stage} {what}: projected balance {after:.2f} CU would enter the protected reserve "
                                 f"({s.S['reserve_cu']} CU); explicit approval required")
            # reconciliation with the measured balance: campaign spend = balance at approval - measured balance (+ this session)
            b0 = s.S.get("balance_at_approval")
            measured = max(0.0, float(b0) - float(ub)) + s.cu(s.session_h()) if b0 is not None else 0.0
            total = sum(s.S["stage_cu"].values())
            if b0 is not None and measured + s.cu(need) > total:
                raise BudgetSkip(f"{stage} {what}: measured campaign spend {measured:.2f} CU + {s.cu(need):.2f} CU exceeds the "
                                 f"{total:.1f} CU campaign budget")
        return need

    def check(s, stage, what=""):
        """In-loop guard (called every epoch / chunk): persists elapsed time and stops a running unit at the stage cap
        (report reserve kept) or before the protected reserve / campaign total would be crossed."""
        s.tick()
        if stage is not None and s.cap_h(stage) - s.spent_h(stage) < REPORT_RESERVE_H:
            raise BudgetSkip(f"{stage} {what}: stage cap reached while running (report reserve kept)")
        ub = s.S.get("units_before")
        if ub is not None:
            if float(ub) - s.cu(s.session_h()) < s.S["reserve_cu"]:
                raise BudgetSkip(f"{stage} {what}: protected reserve reached while running")
            b0 = s.S.get("balance_at_approval")
            if b0 is not None and max(0.0, float(b0) - float(ub)) + s.cu(s.session_h()) > sum(s.S["stage_cu"].values()):
                raise BudgetSkip(f"{stage} {what}: campaign budget reached while running")

    def reconcile(s, units_before):
        """Record measured vs ledger spend at session start (the measured balance governs the reserve and total gates)."""
        if units_before is None:
            return None
        rec = dict(session=s.session, utc=utc(), units_before=float(units_before),
                   measured_campaign_cu=round(max(0.0, float(s.S.get("balance_at_approval") or units_before) - float(units_before)), 3),
                   ledger_campaign_cu=round(s.cu(sum(e["seconds"] for e in s.d["entries"]) / 3600), 3))
        s.d.setdefault("reconciliation", []).append(rec)
        s.tick()
        return rec

    # ---------------------------------------------------------------- unit and stage records
    def unit(s, stage, uid, outcome, seconds=None, **kw):
        assert outcome in OUTCOMES, outcome
        s.d["units"] = [u for u in s.d["units"] if u["uid"] != uid or u["outcome"] == "done"]
        if any(u["uid"] == uid and u["outcome"] == "done" for u in s.d["units"]) and outcome != "done":
            return
        s.d["units"].append(dict(stage=stage, uid=uid, outcome=outcome, seconds=None if seconds is None else round(seconds, 2),
                                 session=s.session, utc=utc(), **kw))
        s.tick()

    def set_stage_status(s, stage, status, note=""):
        s.d["stage_status"][stage] = dict(status=status, note=note, utc=utc(), spent_h=round(s.spent_h(stage), 4),
                                          spent_cu=round(s.cu(s.spent_h(stage)), 3), cap_cu=s.S["stage_cu"][stage])
        s.tick()

    def summary(s):
        rows = []
        for st in C.STAGES:
            h = s.spent_h(st)
            rows.append(dict(stage=st, reserve_cu=s.S["reserve_cu"], spent_hours=round(h, 4), spent_cu=round(s.cu(h), 3), cap_cu=s.S["stage_cu"][st],
                             status=s.d["stage_status"].get(st, {}).get("status", "not_started"),
                             units_done=sum(u["stage"] == st and u["outcome"] == "done" for u in s.d["units"]),
                             units_other=sum(u["stage"] == st and u["outcome"] != "done" for u in s.d["units"])))
        return rows
