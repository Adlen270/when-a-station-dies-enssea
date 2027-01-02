"""Rebuild C3 interrupted-screening tables and figures from saved job artifacts.

No model training, inference, raw dataset, or official validation/test access.
Run from repository root: python experiments/UM-C3/restore_saved_report.py
The original pilot report and its figures remain in pilot_snapshot/.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.baselines import report


def main():
    out = ROOT / "results" / "UM-C3"
    folds = ("F1", "F2", "F3", "F4")
    expected = {
        (m, t, f, 0)
        for m in ("B01", "B02", "B03", "B04", "B05", "B06", "B09")
        for t in ("departures", "arrivals", "status")
        for f in folds
    }
    done, _ = report._jobs(out)
    observed = {(j["model"], j["task"], j["fold"], j["seed"]) for j in done}
    assert len(done) == len(expected) and observed == expected, "Incomplete or unexpected screening snapshot"
    for j in done:
        for name in ("metrics.csv", "eval_extras.npz", "config.json"):
            assert (Path(j["_dir"]) / name).is_file(), (j["job"], name)
        assert j.get("numerics", {}).get("invalid_in_mask", 0) == 0, j["job"]
    (out / "figures").mkdir(exist_ok=True)
    met, cost, cmp, done, bad, cov = report.tables(out, folds)
    if not cov.identical.all():
        raise ValueError("Unequal evaluation populations across models")
    _, samples = report.diagnostics(out, done, folds)
    if not samples.eval_identical_across_models.all():
        raise ValueError("Unequal horizon-level evaluation populations")
    try:
        report.figures(out, met, cost, done, folds)
    except MemoryError:
        # The inherited tight bounding box can expand excessively on the
        # final cost plot with logarithmic axes. Keep already rendered figures.
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        import numpy as np

        plt.close("all")
        full = met[(met.population == "full") & (met.horizon == 4)]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        for ax, (task, metric) in zip(axes, (("departures", "mae"), ("status", "macro_f1"))):
            hours = cost[cost.task == task].groupby("model").seconds.sum() / 3600
            values = full[(full.task == task) & (full.metric == metric)].groupby("model").value.mean()
            ax.set_xscale("log")
            for m in values.index.intersection(hours.index):
                if hours[m] > 0 and np.isfinite(values[m]):
                    ax.scatter(hours[m], values[m], color="#257de0", s=22)
                    ax.annotate(m, (hours[m], values[m]), xytext=(4, 3), textcoords="offset points", annotation_clip=True)
            ax.margins(x=0.18, y=0.14)
            ax.set(xlabel="Measured hours (four folds, incl. evaluation)", ylabel=f"{metric} (60 min; fold mean)", title=task.capitalize())
        fig.suptitle("C3 screening: accuracy versus cost, seed 0")
        with mpl.rc_context({"savefig.bbox": None, "savefig.dpi": 180}):
            for ext in ("png", "pdf"):
                fig.savefig(out / "figures" / f"c3_08_accuracy_cost.{ext}", bbox_inches=None)
        plt.close(fig)
    report.convergence_figure(out, done)
    n_figures = len(list((out / "figures").glob("*.png")))
    print(f"Verified {len(done)} completed jobs, {len(cov)} fold/task coverage groups, "
          f"{len(samples)} model/task/fold/horizon records; {n_figures} figure families.")
    print("No OOF payloads loaded: full quantization/residual correlation audit not regenerated.")


if __name__ == "__main__":
    main()
