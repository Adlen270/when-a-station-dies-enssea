"""UM-C4 report mode: rebuild the Architecture Discovery Register, component prioritisation, evidence-to-architecture diagram,
figure index, paper mapping, markdown report and the compact review archive from saved results only (no recomputation)."""

import json
import re
import time
import zipfile
from pathlib import Path

import pandas as pd

from . import artifacts as AR
from . import config as C

STATUS_W = {"supported_candidate": 4, "requires_C5_confirmation": 3, "inconclusive": 2, "descriptive": 1, "rejected": 0}
FIELDS = ["finding_id", "investigation", "mechanism", "evidence", "effect_size", "support", "uncertainty", "replication", "confounders",
          "candidate_module", "control", "compute_cost", "decision", "status", "status_before_cap", "evidence_class",
          "uncertainty_protocol", "confirmatory"]
EVIDENCE_W = {"chronological_exploratory": 0.3, "frozen_intervention_exploratory": 0.1, "descriptive_exploratory": 0.0,
              "retrospective_exploratory": -0.3}


def _effect(s):
    m = re.search(r"(-?\d+\.\d+)", str(s))
    return float(m.group(1)) if m else 0.0


def register(prog):
    rows = []
    for inv, p in prog.items():
        for f in p.get("findings", []) or []:
            f = dict(f)
            f.setdefault("evidence_class", C.evidence_class(f["finding_id"]))      # results saved before the review fields existed
            f["status_before_cap"] = f.get("status_before_cap", f["status"])
            f["status"] = C.cap_status(f["finding_id"], f["status"])
            f.setdefault("uncertainty_protocol", C.UNCERTAINTY_EXPLORATORY if "bootstrap" in str(f.get("uncertainty")) else "none (descriptive / deterministic)")
            f["confirmatory"] = False
            rows.append({k: f.get(k, "") for k in FIELDS})
    R = pd.DataFrame(rows, columns=FIELDS)
    if len(R):
        R["priority_score"] = (R.status.map(STATUS_W).fillna(0) + R.effect_size.map(_effect).clip(-0.5, 0.5)
                               + R.evidence_class.map(EVIDENCE_W).fillna(0))
        R = R.sort_values(["priority_score"], ascending=False).reset_index(drop=True)
        R.insert(0, "rank", range(1, len(R) + 1))
    return R


def md_table(df, cols=None, maxw=90):
    if df is None or not len(df):
        return "_none_\n"
    cols = cols or list(df.columns)
    cut = lambda x: (str(x)[:maxw] + "...") if len(str(x)) > maxw else str(x)
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        out += "| " + " | ".join(cut(r[c]).replace("|", "/").replace("\n", " ") for c in cols) + " |\n"
    return out


def components(R):
    """Final prioritisation: candidate modules ranked by their best supporting finding."""
    if not len(R):
        return pd.DataFrame(columns=["module", "best_status", "findings", "priority"])
    g = R[R.status.isin(["supported_candidate", "requires_C5_confirmation", "inconclusive"])]
    rows = []
    for mod, x in g.groupby("candidate_module"):
        rows.append(dict(module=mod, best_status=x.sort_values("priority_score").status.iloc[-1], findings=", ".join(x.finding_id),
                         evidence_classes=", ".join(sorted(set(x.evidence_class))), priority=float(x.priority_score.max())))
    rej = R[R.status == "rejected"]
    for mod, x in rej.groupby("candidate_module"):
        if mod not in {r["module"] for r in rows}:
            rows.append(dict(module=mod, best_status="rejected", findings=", ".join(x.finding_id), priority=0.0))
    return pd.DataFrame(rows).sort_values("priority", ascending=False).reset_index(drop=True)


def decision_diagram(R, path):
    from .common import plt as P
    from ..viz import style
    plt = P()
    R = R[R.status != "descriptive"].head(18)
    if not len(R):
        return None
    col = {"supported_candidate": "#257de0", "requires_C5_confirmation": "#00b894", "inconclusive": "#c9a227", "rejected": "#bdbdbd"}
    n = len(R)
    mods = list(dict.fromkeys(R.candidate_module))
    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.32 * n + 1)))
    ax.axis("off")
    yf = {fid: 1 - (i + 0.5) / n for i, fid in enumerate(R.finding_id)}
    ym = {m: 1 - (i + 0.5) / len(mods) for i, m in enumerate(mods)}
    for _, r in R.iterrows():
        y = yf[r.finding_id]
        ax.text(0.0, y, r.investigation.replace("_", " "), fontsize=5.8, va="center")
        lab = f"{r.finding_id}: {r.mechanism}"
        ax.text(0.1, y, lab if len(lab) <= 70 else lab[:67] + "...", fontsize=6.0, va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc=col.get(r.status, "#eee"), ec="none", alpha=0.35))
        ax.annotate("", xy=(0.665, ym[r.candidate_module]), xytext=(0.625, y),
                    arrowprops=dict(arrowstyle="->", color=col.get(r.status, "#999"), lw=0.8))
    for m, y in ym.items():
        ax.text(0.67, y, str(m) if len(str(m)) <= 52 else str(m)[:49] + "...", fontsize=6.0, va="center", bbox=dict(boxstyle="round,pad=0.2", fc="#f3f3f3", ec="#999"))
    for i, (k, c) in enumerate(col.items()):
        ax.text(0.1 + 0.2 * i, 1.04, k.replace("_", " "), fontsize=6.5, color="black", bbox=dict(fc=c, alpha=0.35, ec="none"))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.08)
    fig.text(0.0, -0.01, "Evidence-to-architecture map: C4 findings (left, coloured by registered status) to candidate C5 modules (right). "
             "Not a design decision: every candidate requires matched C5 confirmation.", fontsize=6.5, color=style.INK2)
    style.save(fig, path)
    return str(path)


def build(out, log=print):
    out = Path(out)
    prog = AR.jload(out / "progress.json", {})
    rep = out / "report"; rep.mkdir(parents=True, exist_ok=True)
    R = register(prog)
    R.to_csv(rep / "architecture_discovery_register.csv", index=False)
    (rep / "architecture_discovery_register.json").write_text(json.dumps(R.to_dict("records"), indent=1, default=str), encoding="utf-8")
    CP = components(R); CP.to_csv(rep / "component_prioritisation.csv", index=False)
    pd.DataFrame(C.PAPERS).to_csv(rep / "paper_to_experiment_map.csv", index=False)
    dg = decision_diagram(R, rep / "C4_evidence_to_architecture") if len(R) else None
    figs = []
    for inv, p in prog.items():
        for f in p.get("figures", []) or []:
            figs.append(dict(investigation=inv, figure=f, png=f"investigations/{f}.png", pdf=f"investigations/{f}.pdf"))
    pd.DataFrame(figs).to_csv(rep / "figure_index.csv", index=False)
    st = pd.DataFrame([dict(investigation=k, title=C.TITLES.get(k, k), status=v.get("status"), seconds=v.get("seconds"),
                            n_findings=len(v.get("findings", []) or []), error=v.get("error", v.get("message", ""))) for k, v in prog.items()])
    led = AR.jload(out / "ledger.json", dict(sessions=[]))
    hours = sum(x.get("seconds", 0) for x in led["sessions"]) / 3600
    pre = AR.jload(out / "preflight" / "preflight.json", {})
    md = [f"# UM-C4 — Residual Intelligence and Evidence-Based Architecture Discovery\n",
          f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} from saved results (report mode, no recomputation). "
          f"Code version {C.VERSION}.\n",
          "**All C4 evidence is exploratory; no finding is confirmatory or selects an architecture.** Status vocabulary: supported_candidate / "
          "rejected / inconclusive / requires_C5_confirmation (1% threshold, >= 3 of 4 folds); `descriptive` marks non-inferential summaries. "
          "Uncertainty: paired day-block bootstrap per fold/horizon only (no Holm, no C2 station-community/event sensitivity) -> exploratory, "
          "not the registered C2 protocol. Evidence classes: `retrospective_exploratory` = alternating-week cross-fitted corrections and "
          "regime gating inside the outer month (later weeks correct earlier ones; NOT chronological forecasting gains; status capped at "
          "requires_C5_confirmation); `chronological_exploratory` = fitted strictly before the evaluated period (training window or previous "
          "fold); `frozen_intervention_exploratory` = out-of-distribution interventions on frozen checkpoints. Any deployable gain must be "
          "shown with strictly chronological training and evaluation in C5. C3B results are single-fold. Oracle selection is "
          "non-deployable. No test outcomes or official validation rows were used.\n",
          f"\n## Budget\nC4 sessions wall-clock {hours:.2f} h ≈ {hours * C.SETTINGS['units_per_hour']:.2f} CU at {C.SETTINGS['units_per_hour']} CU/h "
          f"(cap {C.SETTINGS['units_budget']} CU). Actual Colab balances must be recorded from `colab usage` before/after (record_units).\n",
          "\n## Investigation status\n", md_table(st),
          "\n## Preflight\n", f"```\n{json.dumps({k: pre.get(k) for k in ('inputs_identical', 'b09_infer_origins_per_s', 'probe_seconds', 'estimates_minutes', 'budget_minutes_left')}, indent=1, default=str)}\n```\n",
          "\n## Architecture Discovery Register (ranked)\n",
          md_table(R, ["rank", "finding_id", "investigation", "mechanism", "effect_size", "replication", "evidence_class", "candidate_module", "status"]) if len(R) else "_no findings yet_\n",
          "\n## Component prioritisation for C5 (pending Amine / ChatGPT review)\n", md_table(CP),
          "\n## Paper-to-experiment mapping\n", md_table(pd.DataFrame(C.PAPERS), ["key", "insight", "experiments", "limitation"], 120),
          "\n## Figures\n", md_table(pd.DataFrame(figs)),
          "\n## Limitations\n- Linear (GLM) probes give lower bounds on available information; nonlinear interactions are not tested.\n"
          "- Frozen-checkpoint interventions (occlusion, corruption, graph replacement) are out of distribution.\n"
          "- C3B models: F1 only, seed 0, 3-epoch cap, no refit: architecture rankings are exploratory.\n"
          "- Disruption analyses are associations; no causal displacement claims.\n"
          "- Gradient pilot: short training on F1 inner window; describes early-training compatibility only.\n"]
    (rep / "UM-C4_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    z = out / "UM-C4_review.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            rel = p.relative_to(out).as_posix()
            if p.is_dir() or rel.startswith(("_c3_runtime", "code/")) or rel == "UM-C4_review.zip" or p.suffix in (".npz", ".pt", ".npy"):
                continue
            if p.stat().st_size > 20e6:
                continue
            zf.write(p, rel)
    log(f"report: {len(R)} register entries, {len(figs)} figures -> {rep / 'UM-C4_REPORT.md'}; review archive {z} "
        f"({z.stat().st_size / 1e6:.1f} MB)")
    return dict(register=len(R), figures=len(figs), review_zip=str(z), diagram=dg)


def record_units(out, units_before=None, units_after=None, units_per_hour=None, note=""):
    """Append the owner-observed Colab balances (from `colab usage`) to the C4 ledger."""
    p = Path(out) / "ledger.json"
    led = AR.jload(p, dict(sessions=[]))
    led.setdefault("units", []).append(dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), units_before=units_before,
                                            units_after=units_after, units_per_hour=units_per_hour, note=note,
                                            spent=None if units_before is None or units_after is None else round(units_before - units_after, 3)))
    p.write_text(json.dumps(led, indent=1), encoding="utf-8")
    return led["units"][-1]
