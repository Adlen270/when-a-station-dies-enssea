"""UM-C4.6 report: finding register, consolidated evidence-to-architecture matrix (C1, C3, C3B, C4, C4.5, C4.6), figure index,
report and review zip. Rebuilt from saved results only (no recomputation)."""

import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..diagnostics import artifacts as AR
from ..diagnostics.report import md_table, record_units  # noqa: F401  (record_units re-exported for the notebook)
from . import config as C

FIELDS = ["finding_id", "experiment", "mechanism", "evidence", "effect_size", "support", "uncertainty_protocol", "replication",
          "confounders", "candidate_module", "control", "compute_cost", "decision", "status", "evidence_class", "confirmatory", "note"]
STATUS_W = {"supported_candidate": 4, "requires_C5_confirmation": 3, "inconclusive": 2, "descriptive": 1, "rejected": 0}


def register(prog):
    rows = []
    for inv in C.ORDER:
        for f in (prog.get(inv, {}) or {}).get("findings", []) or []:
            if isinstance(f, dict) and "finding_id" in f:
                rows.append({k: f.get(k, "") for k in FIELDS})
    R = pd.DataFrame(rows, columns=FIELDS)
    if len(R):
        R["rank_score"] = R.status.map(STATUS_W).fillna(0)
        R = R.sort_values(["rank_score", "experiment"], ascending=[False, True]).reset_index(drop=True)
        R.insert(0, "rank", np.arange(1, len(R) + 1))
    return R


def update_decision(prior, c46_best, c46_state):
    """Deterministic, pre-registered update of the prior (C1-C4.5) decision by the C4.6 outcome."""
    if c46_state != "evaluated":
        return prior, f"C4.6 {c46_state}: prior decision kept"
    if c46_best in ("supported_candidate", "requires_C5_confirmation"):
        if prior in ("defer", "reject for now"):
            return "optional challenger", "C4.6 registered pass: promoted to a C5 challenger against its simpler control"
        return prior, "C4.6 registered pass: prior decision kept (still requires C5/C6 confirmation)"
    if c46_best == "rejected":
        return ("optional challenger" if prior == "prioritise" else "reject for now"), "C4.6 registered loss"
    return prior, "C4.6 inconclusive (no registered pass): prior decision kept"


def decision_matrix(R, prog):
    rows = []
    for comp in C.COMPONENTS:
        pref = comp["c46"]
        x = R[R.finding_id.astype(str).isin(pref)] if (len(R) and pref) else R.iloc[0:0]          # exact finding ids
        exps = sorted({p.split("-")[1][0] for p in pref})
        sts = [(prog.get(e, {}) or {}).get("status", "not started") for e in exps]
        if not pref:
            state = "not targeted"
        elif not len(x):
            state = "not evaluated (" + ", ".join(f"{e}: {s}" for e, s in zip(exps, sts)) + ")"
        else:
            state = "evaluated"
        best = x.sort_values("rank_score", ascending=False).status.iloc[0] if len(x) else "none"
        dec, why = update_decision(comp["prior_decision"], best, state)
        if any(s == "partial_budget_stop" for s in sts) and state == "evaluated":
            why = "PARTIAL (budget stop): " + why
        rows.append(dict(component=comp["component"], motivation=comp["motivation"], supporting_evidence=comp["supporting"],
                         contradictory_evidence=comp["contradictory"], effect_size=comp["effect"], replication_uncertainty=comp["replication"],
                         compute_cost=comp["cost"], confounders=comp["confounders"], required_C5_control=comp["control"],
                         c46_findings=", ".join(x.finding_id) if len(x) else "", c46_effect="; ".join(x.effect_size.astype(str)) if len(x) else "",
                         c46_status=best, c46_state=state, prior_decision=comp["prior_decision"], decision=dec, rationale=why))
    return pd.DataFrame(rows)


def matrix_figure(M, path):
    from ..diagnostics import common as DU
    import matplotlib.patches as mp
    plt = DU.plt()
    col = {"prioritise": "#1a7f37", "optional challenger": "#9ccc9c", "defer": "#d9d9d9", "reject for now": "#d6336c"}
    fig, ax = plt.subplots(figsize=(8.8, 0.55 * len(M) + 1.1))
    for i, r in enumerate(M.itertuples()):
        ax.add_patch(mp.Rectangle((0, -i - 0.4), 1, 0.8, color=col.get(r.decision, "#fff"), ec="#999"))
        ax.text(1.1, -i + 0.05, r.component, va="center", fontsize=7.5)
        ax.text(1.1, -i - 0.3, f"{r.decision} (prior {r.prior_decision}; C4.6 {r.c46_status})", va="center", fontsize=6, color="#444")
    for j, (k, v) in enumerate(col.items()):
        ax.add_patch(mp.Rectangle((6.6, -j * 0.5 - 0.15), 0.3, 0.3, color=v, ec="#999")); ax.text(7.0, -j * 0.5, k, fontsize=6.5, va="center")
    ax.set_xlim(0, 10); ax.set_ylim(-len(M) + 0.4, 0.6); ax.axis("off")
    ax.set_title("Evidence-to-architecture matrix C1-C4.6 (development evidence; C5/C6 confirmation required)", fontsize=8)
    from ..viz import style
    style.save(fig, path)


def build(out, log=print):
    out = Path(out)
    prog = AR.jload(out / "progress.json", {}) or {}
    rep = out / "report"; rep.mkdir(parents=True, exist_ok=True)
    R = register(prog)
    R.to_csv(rep / "finding_register.csv", index=False)
    (rep / "finding_register.json").write_text(R.to_json(orient="records", indent=1), encoding="utf-8")
    M = decision_matrix(R, prog)
    M.to_csv(rep / "evidence_to_architecture_matrix.csv", index=False)
    figs = sorted(str(p.relative_to(out)).replace("\\", "/") for p in (out / "investigations").glob("*/figures/*.png"))
    pd.DataFrame(dict(figure=figs)).to_csv(rep / "figure_index.csv", index=False)
    try:
        matrix_figure(M, rep / "C46_evidence_to_architecture")
    except Exception as e:                                             # noqa: BLE001
        log(f"matrix figure failed: {e!r}")
    led = AR.jload(out / "ledger.json", dict(sessions=[])) or dict(sessions=[])
    hours = sum(s.get("seconds", 0) for s in led.get("sessions", [])) / 3600
    pre = AR.jload(out / "preflight" / "preflight.json", {}) or {}
    st = pd.DataFrame([dict(experiment=k, title=C.TITLES[k], status=(prog.get(k) or {}).get("status", "not started"),
                            seconds=(prog.get(k) or {}).get("seconds"), findings=len((prog.get(k) or {}).get("findings", []) or []),
                            profile=json.dumps((prog.get(k) or {}).get("profile") or {}),
                            note=((prog.get(k) or {}).get("message") or (prog.get(k) or {}).get("error") or "")[:200]) for k in C.ORDER])
    cost = []
    for inv, name in (("A", "inference_cost.csv"), ("B", "cost.csv"), ("C", "cost.csv")):
        p = out / "investigations" / inv / name
        if p.exists():
            d = pd.read_csv(p)
            num = [c for c in d.columns if c.endswith("seconds")]
            cost.append(dict(experiment=inv, rows=len(d), **{c: round(float(d[c].sum()), 1) for c in num}))
    txt = [f"# UM-C4.6 — Final targeted architecture discovery\n",
           f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} from saved results (no recomputation). Code version {C.VERSION}.\n",
           "**All findings are development evidence on F1-F4 (rows < 29,184), exploratory and non-confirmatory; a favourable result is "
           "a C5 candidate, not established generalization.** A: weights/gates fitted on earlier folds' OOF only, evaluated on the "
           "entire eligible F2-F4 outer months (F1 has no earlier fold). B: frozen B09, matured residuals only (bins <= t-1 of the same "
           "month), fit on earlier months, evaluated F2-F4 on a common population. C: chronological probes, 4 folds. Inference: C2 "
           "registered rule (paired day-block bootstrap, L=7 flows / 3 status, B=1000, >= 1% gain, MAE AND RMSE for flows, macro-F1 + "
           "no log-loss/Brier deterioration for status, Holm within declared families, fold consistency, >= 5 informative blocks). "
           "The oracle is non-deployable. No official validation or test outcome was loaded.\n",
           f"\n## Budget\nC4.6 sessions wall-clock {hours:.2f} h ~ {hours * C.SETTINGS['units_per_hour']:.2f} CU at "
           f"{C.SETTINGS['units_per_hour']} CU/h (hard cap {C.SETTINGS['units_budget']} CU incl. setup and report). Owner-recorded "
           f"balances: {led.get('units', [])}\n",
           "\n## Experiment status\n", md_table(st),
           "\n## Measured cost (seconds)\n", md_table(pd.DataFrame(cost)) if cost else "(none)\n",
           "\n## Preflight (measured)\n```\n" + json.dumps({k: pre.get(k) for k in ("checks_ok", "checks", "coverage_verified", "coverage_rows",
                                                                                      "missing", "prediction_load_seconds", "budget_minutes_left")},
                                                          indent=1) + "\n```\n",
           "\n## Consolidated evidence-to-architecture matrix (C1, C3, C3B, C4, C4.5, C4.6)\n",
           md_table(M, ["component", "supporting_evidence", "contradictory_evidence", "effect_size", "c46_findings", "c46_status",
                        "prior_decision", "decision", "rationale"]),
           "\nFull columns (motivation, replication, cost, confounders, required C5 control): `report/evidence_to_architecture_matrix.csv`.\n",
           "\n## Finding register (ranked)\n", md_table(R, ["rank", "finding_id", "experiment", "mechanism", "effect_size", "replication",
                                                           "evidence_class", "status"]) if len(R) else "(no findings)\n",
           "\n## Figures\n" + "\n".join(f"- `{f}`" for f in figs) + "\n"]
    (rep / "UM-C46_REPORT.md").write_text("\n".join(txt), encoding="utf-8")
    z = out / "UM-C46_review.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            rel = p.relative_to(out).as_posix()
            if p.is_dir() or p == z or rel.startswith(("_c3_runtime", "_local", "code/")) or p.suffix in (".npz", ".npy", ".pt", ".zip"):
                continue
            if p.stat().st_size > 20e6:
                continue
            zf.write(p, rel)
    log(f"report: {len(R)} register entries, {len(figs)} figures -> {rep / 'UM-C46_REPORT.md'}; review archive {z} ({z.stat().st_size / 1e6:.1f} MB)")
    return dict(register=len(R), figures=len(figs), review_zip=str(z))
