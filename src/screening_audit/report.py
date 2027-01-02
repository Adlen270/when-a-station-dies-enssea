"""UM-C4.7 report, handoff and review zip, rebuilt from saved tables only (deterministic: no wall-clock time in the text)."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..diagnostics.report import md_table, record_units  # noqa: F401  (record_units re-exported for the notebook)
from . import config as C

REQUIRED = ("comparison_inventory", "fold_ranking_stability", "gain_preservation", "screening_decisions", "screening_threshold_sensitivity",
            "selection_optimism", "selection_regret", "screening_strategy_comparison", "comparison_family_sensitivity", "fold_heterogeneity",
            "missing_evidence", "final_screening_decision")


def _t(out, name):
    p = out / "tables" / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def _fmt(x, p=3):
    try:
        return f"{float(x):.{p}f}"
    except (TypeError, ValueError):
        return str(x)


def build(out, log=print):
    out = Path(out)
    prog = json.loads((out / "progress.json").read_text(encoding="utf-8")) if (out / "progress.json").exists() else {}
    led = json.loads((out / "ledger.json").read_text(encoding="utf-8")) if (out / "ledger.json").exists() else dict(sessions=[])
    hours = sum(s.get("seconds", 0) for s in led.get("sessions", [])) / 3600
    T = {n: _t(out, n) for n in REQUIRED}
    st = pd.DataFrame([dict(step=k, title=C.TITLES[k], status=(prog.get(k) or {}).get("status", "not started"), seconds=(prog.get(k) or {}).get("seconds"),
                            note=((prog.get(k) or {}).get("message") or (prog.get(k) or {}).get("error") or "")[:160]) for k in C.ORDER])
    inv = T["comparison_inventory"]
    units = inv.drop_duplicates("unit") if len(inv) else inv
    fam = units.groupby(["family", "cls"]).size().reset_index(name="units") if len(units) else pd.DataFrame()
    R = T["fold_ranking_stability"]
    rk = pd.DataFrame()
    if len(R):
        pr = R[R.fold_a != "all"]
        rk = pr.groupby(["task", "cls"]).agg(sets=("spearman", "size"), spearman=("spearman", "mean"), kendall_tau_b=("kendall_tau_b", "mean"),
                                            top1_agree=("top1_agree", "mean"), pairwise_agreement=("pairwise_agreement", "mean")).reset_index().round(3)
        w = R[R.fold_a == "all"].groupby(["task", "cls"]).kendall_w.mean().round(3).reset_index()
        rk = rk.merge(w, on=["task", "cls"], how="left")
    G = T["gain_preservation"]
    gp = G[(G.stratum == "all")] if len(G) else G
    TH = T["screening_threshold_sensitivity"]
    th = TH[(TH.strategy == "S1") & (TH.task == "all")] if len(TH) else TH
    STR = T["screening_strategy_comparison"]
    FS = T["comparison_family_sensitivity"]
    DEC = T["final_screening_decision"]
    rec = DEC[DEC.strategy == "RECOMMENDATION"].value.iloc[0] if len(DEC) and (DEC.strategy == "RECOMMENDATION").any() else "not reached (steps incomplete)"
    note = DEC[DEC.strategy == "RECOMMENDATION"].note.iloc[0] if len(DEC) and (DEC.strategy == "RECOMMENDATION").any() else ""
    sel = T["selection_regret"]
    rg = sel.groupby("strategy").agg(sets=("rel_regret", "size"), mean_rel_regret=("rel_regret", "mean"), median_rel_regret=("rel_regret", "median"),
                                     worst_rel_regret=("rel_regret", "max"), selection_accuracy=("selection_correct", "mean"),
                                     mean_optimism=("optimism", "mean")).reset_index().round(4) if len(sel) else pd.DataFrame()
    incomplete = [k for k in C.ORDER if (prog.get(k) or {}).get("status") not in ("done", "not_computed_no_data")]
    txt = [
        "# UM-C4.7 — Empirical validation of single-fold architecture screening\n",
        f"Code version {C.VERSION}. Rebuilt from saved tables (no recomputation).\n",
        "**Scope.** Retrospective screening reliability on the development folds F1-F4 of this project, measured on EXISTING "
        "comparisons (C3 refit baselines, C4 probes, C4.6 probes/stacking; C4.5 only if its per-fold tables were on Drive). It is "
        "not independent evidence of prospective screening performance for unseen architectures: the candidates were not chosen "
        "by screening, most families are linear probes or baselines rather than C5-style neural ablations, all results use one "
        "seed, and comparisons sharing models / tasks / horizons are dependent. No model was trained; no official validation or "
        "test outcome was loaded.\n",
        f"\n## Budget\nC4.7 sessions wall-clock {hours:.2f} h ~ {hours * C.SETTINGS['units_per_hour']:.2f} CU (cap {C.SETTINGS['units_budget']} CU "
        f"incl. setup and report). Owner-recorded balances: {led.get('units', [])}\n",
        "\n## Step status\n", md_table(st),
        ("\n**Incomplete steps: " + ", ".join(incomplete) + ". Conclusions depending on them are not available.**\n") if incomplete else "",
        "\n## Pre-registered criteria (fixed before outcomes)\n",
        "\n".join(f"- {k}: {v}" for k, v in C.PREREG["acceptable_screening"].items()) + "\n",
        "\n**Disclosed amendments (made after a first local mechanical run; both stricter):**\n" + "\n".join(f"- {x}" for x in C.AMENDMENTS) + "\n",
        f"- favourable: {C.PREREG['favourable']}\n- unfavourable: {C.PREREG['unfavourable']}\n- inconclusive: {C.PREREG['inconclusive']}\n",
        "\n## Evidence inventory\n", md_table(fam),
        "\nClasses: baseline_ranking (C3 model-vs-model), proxy_probe (linear probes), architectural_ablation (graph/residual "
        "branches), stacking (fusion of OOF forecasts). Only C3 has day-level statistics (registered C2 inference per fold); C4 "
        "probes give per-fold CIs on MAE only; C4.6-C gives MAE and RMSE without per-fold uncertainty; C4.6-A/B cover F2-F4 only.\n",
        "\n## Missing evidence\n", md_table(T["missing_evidence"]),
        "\n## C47-A Fold ranking stability (mean over candidate sets and metrics)\n", md_table(rk),
        "\n## C47-B Gain preservation (F1 discovery, all units)\n",
        md_table(gp, ["condition", "measure", "k", "n", "value", "wilson_lo", "wilson_hi", "cluster_lo", "cluster_hi", "n_clusters", "uncertainty"])
        if len(gp) else "_none_\n",
        "\n## C47-C Screening decisions, S1 (descriptive thresholds; the decision rule is fixed)\n",
        md_table(th, ["rule", "units", "promoted", "true_promotion", "false_promotion", "false_rejection", "true_rejection", "inconclusive",
                      "rule_unavailable", "precision", "recall", "false_promotion_prop", "false_rejection_prop", "sign_agreement"]) if len(th) else "_none_\n",
        "\nThese are empirical screening-performance proportions relative to later development-fold criteria, not formal type-I/II error rates.\n",
        "\n## C47-D Selection regret and optimism\n", md_table(rg),
        "\nThe retrospective oracle (best on the evaluation folds) is not an available prospective rule.\n",
        "\n## C47-E Screening strategies\n",
        md_table(STR, ["strategy", "kind", "discovery", "evaluation", "units", "promoted", "precision", "false_promotion_prop", "false_rejection_prop",
                       "preservation_strict", "nonbaseline_promoted", "nonbaseline_preservation_strict", "nonbaseline_false_promotion_strict",
                       "nonbaseline_false_rejection", "median_rel_regret", "worst_rel_regret", "mean_ranking_spearman", "screening_cost_share",
                       "expected_cost_share_per_candidate"])
        if len(STR) else "_none_\n",
        "\n`precision` counts only decisive outcomes; `preservation_strict` counts promoted-but-inconclusive units as not preserved "
        "(registered decision basis, non-baseline units).\n",
        "\nLOFO rows select on one fold and evaluate on the others, including earlier folds: descriptive only, not deployable.\n",
        "\n## Comparison-family sensitivity\n", md_table(FS),
        "\n## C47-F Temporal heterogeneity (descriptive)\n", md_table(T["fold_heterogeneity"]),
        "\n## Decision\n", md_table(DEC, ["strategy", "criterion", "value", "threshold_met"]),
        f"\n**Recommendation:** {rec}\n\n{note}\n",
        "\n## Explanation for the professor\n",
        "We asked whether an improvement seen on one chronological development fold predicts improvements on the later folds. "
        "Using every existing multi-fold comparison, we simulated a fixed screening rule (registered C2 criterion where day-level "
        "statistics exist, otherwise >= 1% on every primary metric), and checked each promotion or rejection against the "
        "registered outcome on the remaining folds. The criteria for acceptable screening were fixed before the outcomes were "
        "computed, and the decision follows a pre-registered ladder that defaults to the more conservative strategy when "
        "evidence is sparse or inconclusive. Whatever the outcome, the principal C5 architecture comparisons and contribution "
        "ablations are evaluated on all four folds; screening only decides which minor variants reach that stage. The "
        "estimates describe this project's past comparisons; they do not guarantee how screening will behave for new neural "
        "architectures.\n",
    ]
    rep = out / "report"; rep.mkdir(exist_ok=True)
    (rep / "UM-C47_REPORT.md").write_text("\n".join(txt), encoding="utf-8")
    hand = ["# UM-C4.7 handoff\n", f"Code {C.VERSION}. Recommendation: **{rec}**\n",
            "Read `report/UM-C47_REPORT.md`, `tables/final_screening_decision.csv`, `tables/screening_strategy_comparison.csv`, "
            "`tables/gain_preservation.csv` and `tables/missing_evidence.csv`.\n",
            "\n## Step status\n", md_table(st),
            "\n## For the independent reviewer (ChatGPT)\n",
            "- Check that the pre-registered criteria in `src/screening_audit/config.py` were applied unchanged.\n",
            "- Check dependence: proportions per unit vs equal family weights vs cluster bootstrap (`comparison_family_sensitivity.csv`).\n",
            "- Check that C4.6-A/B (F2-F4 only) were never used for F1 screening and that LOFO rows are treated as descriptive.\n",
            "- Retrospective reliability is not prospective validation; the C5 principal comparisons stay four-fold.\n",
            "\nNo C5 training, no official validation or test evaluation.\n"]
    (rep / "UM-C47_HANDOFF.md").write_text("\n".join(hand), encoding="utf-8")
    z = out / "UM-C47_review.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            rel = p.relative_to(out).as_posix()
            if p.is_dir() or p == z or p.suffix in (".npz", ".npy", ".pt", ".zip") or p.stat().st_size > 30e6:
                continue
            zf.write(p, rel)
    figs = len(list((out / "figures").glob("*.png"))) if (out / "figures").exists() else 0
    log(f"report: {figs} figures; recommendation: {rec}; review archive {z} ({z.stat().st_size / 1e6:.1f} MB)")
    return dict(figures=figs, recommendation=rec, review_zip=str(z), incomplete=incomplete)
