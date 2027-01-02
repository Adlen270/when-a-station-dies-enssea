"""UM-POST report: comparison tables, figures and POST_REPORT.md generated from stored results only (no training)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

COLS = ["experiment", "comparison", "horizon", "n_folds", "confirmation", "mae_rel", "mae_ci95_lo", "mae_ci95_hi", "rmse_rel",
        "rmse_ci95_lo", "rmse_ci95_hi", "poisson_deviance_rel", "poisson_deviance_ci95_lo", "poisson_deviance_ci95_hi",
        "mae_class", "rmse_class", "class", "mae_A", "mae_B", "informative_blocks", "m_family"]


def _fmt(x, pct=True):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    return f"{100 * x:+.2f}%" if pct else f"{x:.4f}"


def figure(df, path):
    """Forest plot: pooled-horizon relative MAE difference (B - A) / B with 95% day-block CI, one row per comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df[(df.horizon == "pooled") & df.mae_rel.notna()].copy() if len(df) and "mae_rel" in df else pd.DataFrame()
    if not len(d):
        return None
    d = d.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(d) + 1.4))
    y = np.arange(len(d))
    four = d.n_folds >= 4
    for m, col, lab in ((four, "#0072B2", "four folds"), (~four, "#D55E00", "fewer folds (descriptive)")):
        if m.any():
            ax.errorbar(100 * d.mae_rel[m], y[m.values], xerr=[100 * (d.mae_rel[m] - d.mae_ci95_lo[m]), 100 * (d.mae_ci95_hi[m] - d.mae_rel[m])],
                        fmt="o", color=col, ms=6, lw=2, capsize=0, label=lab)
    ax.axvline(0, color="#555555", lw=1)
    for v in (-1, 1):
        ax.axvline(v, color="#999999", lw=0.8, ls=":")
    ax.set_yticks(y, [f"{e}: {c}" for e, c in zip(d.experiment, d.comparison)], fontsize=8)
    ax.set_xlabel("Relative MAE difference (B − A) / B, % (> 0: A better); 95% day-block CI; dotted: ±1% margin")
    ax.set_title(f"UM-POST ({C.LABEL}) — all horizons pooled, development folds", fontsize=10)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.grid(axis="x", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    fig.savefig(Path(path).with_suffix(".pdf"))
    plt.close(fig)
    return path


def q_figure(q_rows, path):
    """POST-01: MAE of the normal and forced-q arms per scenario and task (all folds pooled)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not q_rows:
        return None
    d = pd.DataFrame(q_rows)
    g = d.groupby(["task", "scenario", "arm"]).mae.mean().unstack("arm")
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = np.arange(len(g))
    w = 0.38
    ax.bar(x - w / 2 - 0.01, g["normal"], w, color="#0072B2", label="normal q (as trained)")
    ax.bar(x + w / 2 + 0.01, g["forced_q1"], w, color="#D55E00", label="forced q = 1")
    ax.set_xticks(x, [f"{t}\n{s}" for t, s in g.index], fontsize=8)
    ax.set_ylabel("MAE (trips per 15 min), mean of folds")
    ax.set_title(f"POST-01 reliability ablation ({C.LABEL}); gaps are simulated", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    fig.savefig(Path(path).with_suffix(".pdf"))
    plt.close(fig)
    return path


def write(run_dir, rows, status, ledger, checks, plan, q_rows=None):
    run_dir = Path(run_dir)
    rep = run_dir / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(rep / "comparisons.csv", index=False)
    if q_rows:
        pd.DataFrame(q_rows).to_csv(rep / "post01_metrics.csv", index=False)
    figure(df, rep / "figures" / "post_forest_mae.png")
    q_figure(q_rows, rep / "figures" / "post01_q_ablation.png")
    L = [f"# UM-POST — {C.LABEL}", "",
         "**Status:** generated from stored results only. The C0–C7 campaign is closed; A3 RASP-Net remains the selected "
         "architecture. Nothing here reopens model selection. Development folds only (rows < 29184); no official validation or "
         "test rows were loaded by any GPU experiment. Simulated gaps are labelled as such.", "",
         "## Compute ledger", "",
         f"- Spent (wall-clock, all sessions): **{ledger['spent_cu']:.2f} CU** at {ledger['rate']} CU/h; effective cap "
         f"{ledger['effective_cap_cu']:.2f} CU (12 CU hard maximum, ≥ 3 CU protected).",
         f"- Plan: included {', '.join(plan.get('included', []))}; dropped to fit: {', '.join(plan.get('dropped_to_fit', [])) or 'none'}.",
         "", "## Experiments", "", "| ID | experiment | state | note |", "|---|---|---|---|"]
    for e in C.ORDER:
        st = status.get(e, {})
        L.append(f"| {e} | {C.EXPERIMENTS[e]['title']} | {st.get('state', 'not run')} | {st.get('note', '')} |")
    L += ["", "## Checks", "", "```json", json.dumps(checks, indent=1, default=str)[:6000], "```", ""]
    for e in C.ORDER:
        sub = df[df.experiment == e] if len(df) else df
        if not len(sub):
            continue
        L += [f"## {e} — {C.EXPERIMENTS[e]['title']}", "", f"Protocol: {C.PROTOCOL_NOTES[e]}", "",
              "| comparison (A vs B) | horizon | folds | MAE rel (95% CI) | RMSE rel (95% CI) | deviance rel (95% CI) | class |",
              "|---|---|---|---|---|---|---|"]
        for _, r in sub.iterrows():
            def ci(m):
                return f"{_fmt(r.get(m + '_rel'))} [{_fmt(r.get(m + '_ci95_lo'))}, {_fmt(r.get(m + '_ci95_hi'))}]" if pd.notna(r.get(m + "_rel")) else ""
            L.append(f"| {r['comparison']} | {r['horizon']} | {r.get('n_folds', '')} | {ci('mae')} | {ci('rmse')} | "
                     f"{ci('poisson_deviance')} | {r.get('class', '')} — {r['confirmation']} |")
        per = [c for c in sub.columns if c.startswith("mae_rel_F")]
        if per:
            L += ["", "Per-fold relative MAE (pooled horizons): " + "; ".join(
                f"{r['comparison']}: " + ", ".join(f"{c[-2:]} {_fmt(r[c])}" for c in per if pd.notna(r.get(c)))
                for _, r in sub[sub.horizon == "pooled"].iterrows())]
        L.append("")
    L += ["## Reading rules", "",
          "- Relative difference (B − A)/B: positive means A is better. Classes follow the frozen campaign rule (day-block "
          "bootstrap L = 7, B = 1000; ±1% margin; Bonferroni m = 1 pooled, m = 4 per horizon within each comparison).",
          "- Fewer than four folds: descriptive only, never four-fold confirmation. Negative, equivalent and inconclusive "
          "results are reported as found.",
          "- POST-05 measures the benefit of explicit graph propagation in this STGCN configuration; it is not proof that capacity "
          "alone explains the STGCN F1 result (the diagonal support leaves the parameter count unchanged but makes the three "
          "Chebyshev weight blocks act as one per-station channel mixing).", ""]
    (rep / "POST_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    return rep / "POST_REPORT.md"
