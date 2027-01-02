"""UM-FINAL reporting: rebuilds every analysis table, figure (PNG + PDF), the synthesis report and the compact review archive
from saved results only (no training, no data access). Works on partial runs: every section states what exists; missing
units are reported as such, never filled in.
"""

import json
import traceback
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..diagnostics.report import md_table  # noqa: E402
from ..viz import style as S  # noqa: E402
from . import analysis as AN  # noqa: E402
from . import artifacts as AR  # noqa: E402
from . import config as C  # noqa: E402
from .ledger import jdump, jload, utc  # noqa: E402

SRC = "Source: UM-FINAL campaign outputs (development folds F1-F4 unless stated); simulated corruption scenarios are labelled."
CLS_COL = {"meaningfully_beneficial": S.AQUA, "practically_equivalent": S.BLUE, "meaningfully_harmful": S.ORANGE, "inconclusive": S.GRAY}


class Saved:
    """Read-only view of a campaign directory with the attributes the analyses use."""

    def __init__(s, out, settings):
        s.out = Path(out)
        s.CS = {**C.SETTINGS, **(settings or {})}
        s.roots = {"C3": AR.locate("C3", s.CS.get("c3_dir")), "C5": AR.locate("C5", s.CS.get("c5_dir"))}

    def unit_dir(s, stage, uid):
        return s.out / "units" / stage / uid.replace("/", "_")

    def load_unit_stats(s, st, uid, name="stats.npz"):
        p = s.unit_dir(st, uid) / name
        if not p.exists():
            return None
        z = np.load(p)
        return {k.replace("__", "/"): z[k] for k in z.files}


def _safe(name, fn, notes):
    try:
        return fn()
    except Exception as e:                                                  # noqa: BLE001  reported in the synthesis, never hidden
        notes.append(f"{name}: not built ({e!r})"[:300])
        with open(Path(notes.out) / "report" / "report_errors.log", "a", encoding="utf-8") as f:
            f.write(f"{utc()} {name}\n{traceback.format_exc()}\n")
        return None


class Notes(list):
    def __init__(s, out):
        super().__init__()
        s.out = out


# ------------------------------------------------------------------ figures
def fig_budget(led, fdir):
    rows = pd.DataFrame(led)
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    y = np.arange(len(rows))
    ax.barh(y, rows.cap_cu, color=S.LIGHT, height=0.55, label="stage cap")
    ax.barh(y, rows.spent_cu, color=S.BLUE, height=0.55, label="spent (wall clock x rate)")
    for i, r in rows.iterrows():
        ax.text(max(r.spent_cu, 0) + 0.1, i, f"{r.spent_cu:.2f} / {r.cap_cu:.1f} CU ({r.status})", va="center", fontsize=7, color=S.INK)
    ax.set_yticks(y, rows.stage); ax.invert_yaxis(); ax.set_xlabel("Colab compute units"); ax.grid(axis="y", visible=False)
    ax.set_title("Compute ledger by stage"); ax.legend(loc="lower right")
    S.save(fig, fdir / "budget_by_stage", "Spent = ledger wall clock (setup, checks, profiling, training, evaluation, reporting) x 2.73 CU/h.")


def _forest(df, label_col, title, path, xlabel, note):
    df = df[df["class"].notna() & ~df["class"].astype(str).str.startswith("not_evaluated") & df.get("mae_rel", df.get("macro_f1_rel")).notna()].copy()
    if not len(df):
        return False
    tasks = [t for t in C.TASKS if t in set(df.task)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.3 * len(tasks), 0.42 * max(df.groupby("task").size()) + 1.3), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        d = df[df.task == t].reset_index(drop=True)
        m = "macro_f1" if t == "status" else "mae"
        y = np.arange(len(d))
        for i, r in d.iterrows():
            c = CLS_COL.get(r["class"], S.GRAY)
            ax.plot([100 * r[f"{m}_sup_lo"], 100 * r[f"{m}_sup_hi"]], [i, i], color=c, lw=2)
            ax.plot(100 * r[f"{m}_rel"], i, "o", color=c, ms=5)
        ax.axvline(0, color=S.INK2, lw=0.8)
        for x in (-1, 1):
            ax.axvline(x, color=S.INK2, lw=0.6, ls=":")
        ax.set_yticks(y, d[label_col]); ax.invert_yaxis(); ax.set_title(t); ax.set_xlabel(xlabel.format(m=m.upper().replace("_", "-")))
    handles = [plt.Line2D([], [], color=c, marker="o", lw=2, label=k.replace("_", " ")) for k, c in CLS_COL.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(title, fontweight="bold", fontsize=10)
    S.save(fig, path, note)
    return True


def fig_robustness(rob, fdir):
    d = rob[(rob.get("kind") == "degradation") & rob["class"].notna() & ~rob["class"].astype(str).str.startswith("not_evaluated")].copy() \
        if "kind" in rob else pd.DataFrame()
    if not len(d):
        return False
    d["model"] = d.A.str.split(":").str[0]
    tasks = [t for t in C.TASKS if t in set(d.task)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.4 * len(tasks), 2.8), squeeze=False)
    cols = {"A1": S.BLUE, "A2": S.ORANGE, "A3": S.AQUA}
    for ax, t in zip(axes[0], tasks):
        m = "macro_f1" if t == "status" else "mae"
        x = d[d.task == t]
        sc = list(C.ROBUST)
        for j, mid in enumerate(("A1", "A2", "A3")):
            z = x[x.model == mid].set_index("scenario").reindex(sc)
            ax.bar(np.arange(len(sc)) + (j - 1) * 0.26, -100 * z[f"{m}_rel"], width=0.24, color=cols[mid], label=mid)
        ax.set_xticks(np.arange(len(sc)), [s.replace("_", "\n") for s in sc], fontsize=6.5)
        ax.set_ylabel(f"{m.upper().replace('_', '-')} degradation vs clean (%)"); ax.set_title(t)
    axes[0][0].legend()
    fig.suptitle("Simulated input-corruption robustness (frozen C5 checkpoints)", fontweight="bold", fontsize=10)
    S.save(fig, fdir / "c6_robustness", "Simulated scenarios on outer months F1-F4 (pooled); positive = worse than the same model on clean inputs.")
    return True


def fig_screen(out, fdir):
    p = out / "decisions" / "c5r_screening.csv"
    if not p.exists():
        return False
    df = pd.read_csv(p)
    piv = df.pivot_table(index="rep", columns="task", values="nll")
    rel = pd.DataFrame({t: [100 * (piv.loc[r, t] / piv.loc[C.REP_CONTROL[r], t] - 1) if C.REP_CONTROL[r] in piv.index else np.nan
                            for r in piv.index] for t in piv.columns}, index=piv.index)
    fig, ax = plt.subplots(figsize=(6, 2.8))
    for j, t in enumerate(rel.columns):
        ax.bar(np.arange(len(rel)) + (j - 0.5) * 0.38, rel[t], width=0.36, color=(S.BLUE, S.ORANGE)[j % 2], label=t)
    ax.axhline(0, color=S.INK2, lw=0.8); ax.axhline(100 * C.SCREEN["max_worse"], color=S.INK2, lw=0.6, ls=":")
    ax.set_xticks(np.arange(len(rel)), rel.index); ax.set_ylabel("Holdout Poisson NLL vs matched control (%)")
    ax.set_title("C5R screening (F4 inner holdout; lower is better)"); ax.legend()
    S.save(fig, fdir / "c5r_screening", "Inner holdout = last 14 days of the F4 training window; controls: R0 (96 steps) or R0L (672 steps).")
    return True


def fig_official(out, fdir, phase):
    base = out / "c7" / ("validation" if phase == "validation" else "test/primary")
    if not base.exists():
        return False
    rows = []
    for p in base.glob("*/*/metrics.csv"):
        m = pd.read_csv(p)
        m = m[m.population == "full"]
        rows.append(m)
    if not rows:
        return False
    df = pd.concat(rows)
    tasks = [t for t in C.TASKS if t in set(df.task)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.4 * len(tasks), 2.8), squeeze=False)
    pal = [S.BLUE, S.ORANGE, S.AQUA, S.GRAY, S.INK2, "#9dc8f7", "#2370cd", "#0e3d7e", "#cce3fd"]
    for ax, t in zip(axes[0], tasks):
        met = "macro_f1" if t == "status" else "mae"
        d = df[(df.task == t) & (df.metric == met)]
        for j, (mid, g) in enumerate(sorted(d.groupby("model"), key=lambda z: z[0])):
            g = g.sort_values("horizon")
            ax.plot(g.horizon, g.value, marker="o", ms=4, color=pal[j % len(pal)], label=mid)
        ax.set_xscale("log", base=2); ax.set_xticks(C.H, [f"{h * 15} min" for h in C.H]); ax.set_title(t)
        ax.set_xlabel("horizon"); ax.set_ylabel(met.upper().replace("_", "-"))
    axes[0][-1].legend(fontsize=6.5, loc="best")
    lab = "official validation [29184, 35040)" if phase == "validation" else "official test [35040, 40896), frozen F4 checkpoints"
    fig.suptitle(f"Horizon-level comparison: {lab}", fontweight="bold", fontsize=10)
    S.save(fig, fdir / f"c7_{phase}_horizons", "Full C0 population; models trained on [0, 26208).")
    return True


# ------------------------------------------------------------------ synthesis
def build(out, settings, log=print):
    out = Path(out)
    rdir, fdir = out / "report", out / "report" / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    S.apply()
    sv = Saved(out, settings)
    notes = Notes(out)
    led = jload(out / "budget_ledger.json", dict(entries=[], units=[], stage_status={}))
    S_ = {**C.SETTINGS, **(settings or {})}
    budget = []
    for st in C.STAGES:
        sec = sum(e["seconds"] for e in led["entries"] if e["stage"] == st)
        budget.append(dict(stage=st, spent_hours=round(sec / 3600, 4), spent_cu=round(sec / 3600 * S_["units_per_hour"], 3), cap_cu=S_["stage_cu"][st],
                           status=led["stage_status"].get(st, {}).get("status", "not_started")))
    pd.DataFrame(budget).to_csv(rdir / "budget_summary.csv", index=False)
    units = pd.DataFrame(led["units"])
    counts = units.groupby(["stage", "outcome"]).size().unstack(fill_value=0).reset_index() if len(units) else pd.DataFrame()
    counts.to_csv(rdir / "unit_outcomes.csv", index=False)
    _safe("budget figure", lambda: fig_budget(budget, fdir), notes)
    dec = {}
    if (out / "units" / "C5G").exists():
        dec["C5G"] = _safe("C5G analysis", lambda: AN.c5g(sv), notes)
    promo = jload(out / "decisions" / "c5r_promotion.json")
    if promo is not None:
        dec["C5R"] = _safe("C5R analysis", lambda: AN.c5r(sv, promo), notes)
    if (out / "units" / "C6").exists() or (out / "jobs").exists():
        dec["C6"] = _safe("C6 analysis", lambda: AN.c6_acceptance(sv), notes)
    built = []
    for name, csv, lab, title, xl in (("c5g_graph_vs_self", "c5g_comparisons.csv", "A", "C5G: spatial branch vs own-history branch (frozen RASP-Net core)",
                                       "{m} improvement vs comparator (%)"),
                                      ("c5r_vs_control", "c5r_comparisons.csv", "comparison", "C5R: representation vs matched raw control",
                                       "{m} improvement vs control (%)"),
                                      ("c6_vs_rasp", "c6_acceptance.csv", "model", "C6 candidates vs C5 RASP-Net", "{m} improvement (%)")):
        p = rdir / csv
        if p.exists():
            df = pd.read_csv(p)
            if name == "c5g_graph_vs_self" and "family" in df:
                df = df[df.family == "C5G primary"]
            if name == "c5r_vs_control" and "family" in df:
                df = df[df.family == "C5R"]
            if name == "c6_vs_rasp" and "horizon" in df:
                df = df.assign(model=df.model + " h" + df.horizon.astype(str))
            if _safe(name, lambda: _forest(df, lab, title, fdir / name, xl, SRC + " Bars: family-corrected superiority intervals."), notes):
                built.append(name)
    if (rdir / "c6_robustness.csv").exists() and _safe("robustness figure", lambda: fig_robustness(pd.read_csv(rdir / "c6_robustness.csv"), fdir), notes):
        built.append("c6_robustness")
    if _safe("screening figure", lambda: fig_screen(out, fdir), notes):
        built.append("c5r_screening")
    for ph in ("validation", "test"):
        if _safe(f"{ph} figure", lambda ph=ph: fig_official(out, fdir, ph), notes):
            built.append(f"c7_{ph}_horizons")
    test_done = (out / "c7" / "test" / "TEST_DONE.json").exists()
    sel = jload(out / "c7" / "selection_manifest.json")
    L = ["# UM-FINAL synthesis report\n", f"Generated {utc()} from saved results only (no training). Campaign version {C.VERSION}.\n",
         "## Compute ledger\n", md_table(pd.DataFrame(budget)), "\n", "## Unit outcomes\n", md_table(counts) if len(counts) else "_no units recorded_\n",
         "\nOutcomes: done; failed (error recorded); skipped_budget / partial_budget_stop (cap or reserve); skipped_design "
         "(pre-registered trigger not met); blocked (missing prerequisite).\n"]
    for st, title in (("C5G", "C5G graph necessity"), ("C5R", "C5R temporal representations"), ("C6", "C6 confirmation and robustness")):
        L += [f"\n## {title}\n", "```json\n" + json.dumps(dec.get(st), indent=1, default=str)[:4000] + "\n```\n" if dec.get(st) is not None else "_not run or not analysable_\n"]
    L += ["\n## C7 official validation and test\n"]
    if sel:
        L += [f"Selection manifest SHA-256 `{AR.sha256(out / 'c7' / 'selection_manifest.json')}`.\n",
              f"Research arm (best custom architecture): {sel.get('research_arm', sel['selected'])}. Operational arm (best of custom and "
              f"simple baselines B02/B05/B09/BLEND): {sel.get('operational_arm')}.\n",
              (f"**A simple baseline wins the operational selection for: {sel['baseline_wins']}.**\n" if sel.get("baseline_wins") else ""),
              f"Primary arm: {sel['primary_arm']}. Secondary arm: {sel['secondary_arm']}.\n"]
    else:
        L += ["No selection manifest yet (official validation not run).\n"]
    L += [("Final test evaluated once (see c7/test/).\n" if test_done else "**The final test has not been accessed.**\n")]
    L += ["\n## Figures\n"] + [f"- report/figures/{b}.png (+ .pdf)" for b in built] + ["\n## Report notes\n"] + [f"- {n}" for n in notes] + \
         ["\n## Limitations\n",
          "- Reduced capacity, 4-epoch cap and seed 0 (one extra seed for A3 flows only if affordable): conclusions are about this budget.",
          "- C5G spatial branches are trained on a frozen core (2 epochs); a negative result does not exclude jointly trained graph models.",
          "- C5R representations are studied for flows only, in a standalone backbone; the incremental test uses the frozen RASP-Net core.",
          "- Image/token representations are simplified adaptations of the cited methods, not reimplementations.",
          "- Corruption scenarios are simulated; reported disruptions are evaluated on the C0 populations only.",
          "- Official validation was used once for the pre-registered selection; its numbers are optimistic for the selected model.",
          "- C5R promotion used the F1 inner holdout; F1-F4 comparisons of promoted representations are selection-conditioned (exploratory).",
          "- C5G: a graph-specific claim requires beating self, both matched random controls and network pooling; it is specific to the "
          "frozen-core residual design, this network and period (no universal claim about spatial dependence).",
          "- One training seed per model (one extra A3 flow seed only if affordable): seed variability is not established.\n"]
    (rdir / "UM-FINAL_SYNTHESIS.md").write_text("\n".join(L), encoding="utf-8")
    z = rdir / "UM-FINAL_review.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in list(rdir.glob("*.csv")) + list(rdir.glob("*.md")) + list(fdir.glob("*.png")) + list((out / "decisions").glob("*")) + \
                 list((out / "preflight").glob("*.csv")) + list((out / "preflight").glob("*.md")) + list((out / "preflight").glob("*.json")) + \
                 [out / "budget_ledger.json"] + list((out / "c7").glob("*.json")) + list((out / "c7").glob("*.md")) + list((out / "c7").glob("*.sha256")) + \
                 list((out / "c7" / "validation").glob("*.csv")) + list((out / "c7" / "test").glob("*.csv")) + list((out / "profile").glob("*.json")):
            if p.exists() and p.is_file():
                zf.write(p, p.relative_to(out).as_posix())
    res = dict(review_zip=str(z), review_zip_sha256=AR.sha256(z), figures=built, notes=list(notes), test_accessed=test_done, utc=utc())
    jdump(res, rdir / "report_index.json")
    log(f"report: {len(built)} figures, {len(notes)} notes; review archive {z.name}")
    return res
