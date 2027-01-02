"""UM-C4.5 report: finding register, evidence-to-architecture decision matrix, paper map, figure index, report and review zip.
Rebuilt from saved results only (no recomputation)."""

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

# component -> (C4 evidence summary, C4.5 finding-id prefixes)
COMPONENTS = [
    ("Horizon-specific seasonal/recurrent fusion", "C4-A2 +2.52% vs B09 (previous-fold weights, 3/3 folds); C4-A3 B05 >= B09 at 180 min",
     ("C45-A-hconvex",)),
    ("Conditional expert fusion (observable-state gate)", "C4-F gating +2.0-2.2% but retrospective; increment over calendar ~0.14 pp",
     ("C45-A-departures", "C45-A-arrivals", "C45-A-status", "C45-A-GW")),
    ("Spatial propagation (graph information vs own-only and every matched control)",
     "C4-C graph-specific +0.10-0.23% vs random (retrospective)", ("C45-B1", "C45-B2")),
    ("Reliability gate on the spatial branch (gated vs same graph ungated; exploratory)", "C4-H3 missing-input degradation", ("C45-B3",)),
    ("Structured flow targets (Q, p) / (Q, N)", "C4-D1 residual correlation 0.21 after common factors", ("C45-C-q_p", "C45-C-q_n", "C45-C-pilot")),
    ("Persistence-anchored / reliability-aware status head", "C4-E1 transition recall 0.267; C4-G4 B09 not better than persistence (Brier)",
     ("C45-D-transition", "C45-D-reliability_transition", "C45-D-direct")),
    ("Task grouping (flow-shared encoder, separate status)", "C4-D3 full sharing worse (+3.1/+3.0/+5.6% loss, 150 steps)", ("C45-E1", "C45-E2")),
]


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


def decision_matrix(R, prog):
    rows = []
    for comp, c4, pref in COMPONENTS:
        x = R[R.finding_id.astype(str).str.startswith(pref)] if len(R) else R
        exps = {p.split("-")[1][0] for p in pref}
        sts = [(prog.get(e, {}) or {}).get("status") for e in exps]
        ran = all(s_ in ("done", "partial_budget_stop") for s_ in sts)
        partial = any(s_ == "partial_budget_stop" for s_ in sts)
        if not len(x):
            rec, best = ("not evaluated (experiment not run)" if not ran else "no evidence"), "none"
        else:
            best = x.sort_values("rank_score", ascending=False).status.iloc[0]
            rec = {"supported_candidate": "include in the C5 candidate set (matched confirmation)",
                   "requires_C5_confirmation": "include as a C5 candidate with its simpler control",
                   "inconclusive": "optional C5 control only", "descriptive": "context only",
                   "rejected": "exclude from C5"}[best]
            if partial:
                rec = "PARTIAL (budget stop): " + rec
        rows.append(dict(component=comp, c4_evidence=c4, c45_findings=", ".join(x.finding_id) if len(x) else "",
                         c45_best_status=best, c45_evidence_classes=", ".join(sorted(set(x.evidence_class))) if len(x) else "",
                         experiment_status=",".join(str(x_) for x_ in sts), recommendation=rec))
    return pd.DataFrame(rows)


def matrix_figure(M, path):
    from ..diagnostics import common as DU
    plt = DU.plt()
    order = ["supported_candidate", "requires_C5_confirmation", "inconclusive", "descriptive", "rejected", "none"]
    col = {"supported_candidate": "#1a7f37", "requires_C5_confirmation": "#7fbf7f", "inconclusive": "#d9d9d9", "descriptive": "#bdbdbd",
           "rejected": "#d6336c", "none": "#ffffff"}
    fig, ax = plt.subplots(figsize=(8.6, 0.55 * len(M) + 1.0))
    for i, r in enumerate(M.itertuples()):
        ax.add_patch(__import__("matplotlib").patches.Rectangle((0, -i - 0.4), 1, 0.8, color=col.get(r.c45_best_status, "#fff"), ec="#999"))
        ax.text(1.1, -i, f"{r.component}", va="center", fontsize=7.5)
        ax.text(1.1, -i - 0.3, f"{r.c45_best_status} -> {r.recommendation}", va="center", fontsize=6, color="#444")
    ax.set_xlim(0, 10); ax.set_ylim(-len(M) + 0.4, 0.6); ax.axis("off")
    ax.set_title("UM-C4.5 evidence-to-architecture matrix (development evidence; C5/C6 confirmation required)", fontsize=8)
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
    pd.DataFrame(C.PAPERS).to_csv(rep / "paper_to_experiment_map.csv", index=False)
    figs = sorted(str(p.relative_to(out)).replace("\\", "/") for p in (out / "investigations").glob("*/figures/*.png"))
    pd.DataFrame(dict(figure=figs)).to_csv(rep / "figure_index.csv", index=False)
    try:
        matrix_figure(M, rep / "C45_evidence_to_architecture")
    except Exception as e:                                             # noqa: BLE001
        log(f"matrix figure failed: {e!r}")
    led = AR.jload(out / "ledger.json", dict(sessions=[])) or dict(sessions=[])
    hours = sum(s.get("seconds", 0) for s in led.get("sessions", [])) / 3600
    pre = AR.jload(out / "preflight" / "preflight.json", {}) or {}
    st = pd.DataFrame([dict(experiment=k, title=C.TITLES[k], status=(prog.get(k) or {}).get("status", "not started"),
                            seconds=(prog.get(k) or {}).get("seconds"), findings=len((prog.get(k) or {}).get("findings", []) or []),
                            note=((prog.get(k) or {}).get("message") or (prog.get(k) or {}).get("error") or "")[:160]) for k in C.ORDER])
    txt = [f"# UM-C4.5 — Conditional predictive intelligence and architecture discovery\n",
           f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} from saved results (no recomputation). Code version {C.VERSION}.\n",
           "**All C4.5 findings are development evidence on F1-F4 (rows < 29,184) and require C5/C6 confirmation; none is confirmatory.** "
           "Evidence classes: `chronological_probe` (fitted strictly on each fold's training window, evaluated on its outer month, 4 folds), "
           "`chronological_stacking_limited` (weights from earlier-fold OOF, evaluated F2-F4; F1 missing; capped at requires_C5_confirmation), "
           "`neural_pilot_exploratory` (short F1 inner-window pilot), `single_fold_exploratory` (C3B), `descriptive`. "
           "Inference: C2 registered rule where stated (paired day-block bootstrap, L=7 flows / 3 status, B=1000, 1% minimum, MAE+RMSE agreement, "
           "Holm within declared families, >= 3/4 folds); "
           "no alternating-week fitting is used. Oracle selection is non-deployable. Closure results are associations, not displacement. "
           "No official validation or test outcome was loaded.\n",
           f"\n## Budget\nC4.5 sessions wall-clock {hours:.2f} h ~ {hours * C.SETTINGS['units_per_hour']:.2f} CU at {C.SETTINGS['units_per_hour']} CU/h "
           f"(hard cap {C.SETTINGS['units_budget']} CU incl. setup and report). Owner-recorded balances: {led.get('units', [])}\n",
           "\n## Experiment status\n", md_table(st),
           "\n## Preflight (measured)\n```\n" + json.dumps({k: pre.get(k) for k in ("checks_ok", "checks", "coverage_verified", "coverage_rows",
                                                                                      "prediction_load_seconds", "unit_seconds", "estimates_minutes",
                                                                                      "budget_minutes_left")}, indent=1) + "\n```\n",
           "\n## Evidence-to-architecture decision matrix\n", md_table(M),
           "\n## Finding register (ranked)\n", md_table(R, ["rank", "finding_id", "experiment", "mechanism", "effect_size", "replication",
                                                           "evidence_class", "candidate_module", "status"]) if len(R) else "(no findings)\n",
           "\n## Paper-to-experiment mapping\n", md_table(pd.DataFrame(C.PAPERS), ["key", "insight", "experiments", "limitation"]),
           "\n## Figures\n" + "\n".join(f"- `{f}`" for f in figs) + "\n"]
    (rep / "UM-C45_REPORT.md").write_text("\n".join(txt), encoding="utf-8")
    z = out / "UM-C45_review.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            rel = p.relative_to(out).as_posix()
            if p.is_dir() or p == z or rel.startswith(("_c3_runtime", "_local", "code/")) or p.suffix in (".npz", ".npy", ".pt", ".zip"):
                continue
            if p.stat().st_size > 20e6:
                continue
            zf.write(p, rel)
    log(f"report: {len(R)} register entries, {len(figs)} figures -> {rep / 'UM-C45_REPORT.md'}; review archive {z} ({z.stat().st_size / 1e6:.1f} MB)")
    return dict(register=len(R), figures=len(figs), review_zip=str(z))
