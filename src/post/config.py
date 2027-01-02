"""UM-POST registry: experiments, frozen identities, cost model and budget rules (tasks/UM-POST.md).

Every result produced here is labelled LABEL. The C0-C7 campaign is closed; A3 RASP-Net remains the selected architecture.
GPU experiments use development folds only (rows < 29184); official validation and test rows are never loaded.
"""

import hashlib
from pathlib import Path

VERSION = "UM-POST-v1"
LABEL = "post-test supplementary analysis"
ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "experiments/UM-POST/reference"          # pinned historical sufficient statistics and configs (small)

# Frozen code identities (must be unchanged in the uploaded package; checked in preflight and in the tests).
FROZEN_CODE = dict(C3="28ed78a8cd35b7d2", C5="6316f82526e35134", C3B="61b29299a4ca0988")
# Historical job keys reproduced exactly by the POST runners (seed/config parity check).
PARITY_KEYS = {"A3/departures/F1/s0": "96f7b21cdc9eb5d2", "B09/departures/F1/s0": "b8a8b4bc0723bf22",
               "B13/departures/F1/s0": "730d4ff75a5baf59"}

# Frozen C5 A3 flow checkpoints (SHA-256 from the read-only closeout inventory, export 20261227T121221Z).
A3_CKPT_SHA = {
    ("departures", "F1"): "8bdc2cfa2e8e6e5b3804fe79ece4d2e08367d3e8a83e2d36ce89635a9c75bcaa",
    ("departures", "F2"): "a532da568a4535919007015971a82329c14a4a636525ee9fc265bf84c2eb91d1",
    ("departures", "F3"): "1eb36a7a1fb9519696ad65fdb13a8096e51fab5e071996cd4931fe8ff1db0c4e",
    ("departures", "F4"): "cfbad6632c66373562078e6498c087d6797cf51c804b889692c80210993bafe0",
    ("arrivals", "F1"): "7aac071a52d772aafaf43d8e38b8275ce89200df73f7c971a0dd044480de5ff6",
    ("arrivals", "F2"): "d9b8ec6425c00a64815174cbbac08ae265b467be3e71404aa644cf746b52b162",
    ("arrivals", "F3"): "7f6388236e4c32b41e8405c16cb69a50b32b48c1791ea4744be041b9929c198f",
    ("arrivals", "F4"): "dc243e1fb9fb23d4b2bf05c773d1c469df8b19db5f5dd86231241a3d9dee79b4",
}

FOLDS4 = ("F1", "F2", "F3", "F4")
Q_SCENARIOS = ("clean", "network_gap_1h", "contiguous_gap_6h")     # existing C6 scenarios (1-hour and 6-hour network gaps)
Q_TASKS = ("departures", "arrivals")
STGCN_PARAMS = 1247940                                              # B13 departures, N = 1200 (C3B done.json)

# Experiments in execution order. Each job runs the original protocol; only the declared factor changes.
EXPERIMENTS = {
    "POST-01": dict(title="Reliability ablation: normal q vs forced q = 1 (frozen A3 flow checkpoints, no retraining)",
                    kind="q_ablation", tasks=Q_TASKS, folds=FOLDS4),
    "POST-02": dict(title="A3-direct: explicit profile anchor replaced by a learned intercept", kind="c5", model="A3-direct",
                    task="departures", folds=FOLDS4, seed=0),
    "POST-03": dict(title="A3 initialisation sensitivity (seed 1)", kind="c5", model="A3", task="departures", folds=FOLDS4, seed=1),
    "POST-04": dict(title="B09 GRU initialisation sensitivity (seed 1)", kind="c3", model="B09", task="departures",
                    folds=("F1", "F4"), seed=1),
    "POST-05": dict(title="STGCN graph ablation: diagonal self-only Chebyshev support", kind="stgcn", model="B13S",
                    task="departures", folds=("F1",), seed=0),
    "POST-06": dict(title="Optional STGCN temporal replication (geographic graph, F4)", kind="stgcn", model="B13",
                    task="departures", folds=("F4",), seed=0, optional=True),
}
ORDER = tuple(EXPERIMENTS)
OMIT_FIRST = ("POST-06",)           # dropped first when the plan does not fit

# Protocols (identical to the historical runs; mismatches with controls are documented in PROTOCOL_NOTES).
C5_PROTOCOL = dict(capacity="reduced", max_epochs=4, patience=2)            # C5 approved full configuration, refit
C3_PROTOCOL = dict(max_epochs=8, patience=2)                                 # C3 portfolio, refit
STGCN_PROTOCOL = dict(max_epochs=3, patience=2, stgcn_prop="dense")         # C3B diagnostic: no refit, inner-holdout selection

# ---------------------------------------------------------------- cost model (measured L4 runtimes, seconds)
RATE_CU_PER_H = 2.73                # measured L4 rate (UM-C5 / UM-FINAL ledgers); override with the actual rate
MARGIN = 1.25
MEASURED = {
    "A3_dep_s0": dict(F1=416.78, F2=549.91, F3=626.25, F4=694.75, src="results/UM-C5/final/jobs/A3/departures/F*_s0/done.json"),
    "A3_dep_epochs": dict(F1=7, F2=8, F3=8, F4=8),                           # inner + refit epochs actually run (cap 4 + 4)
    "B09_dep_s0": dict(F1=1143.4, F4=2155.74, src="results/UM-C3/jobs/B09/departures/F*_s0/done.json"),
    "B09_dep_epochs": dict(F1=12, F4=15),                                    # cap 8 + 8
    "B13_dep_F1": dict(seconds=2207.28, train=2140.29, eval=66.14, src="results/UM-C3B/jobs/B13/departures/F1_s0/done.json"),
    "C6_robust_unit": dict(seconds=40.2, scenarios=6, src="results/UM-FINAL/budget_ledger.json (robust/A3/*)"),
    "F4_over_F1_epoch": 1.52,       # training seconds per epoch F4 / F1 (B09 departures 142.5 / 93.8; A3 84.6 / 56.9 = 1.49)
}
SETUP_H = dict(session=0.25, runner=0.033)          # notebook setup (Drive read, cache copy, checks); runner construction


def _job_upper(seconds, epochs_run, epochs_max):
    return seconds * max(1.0, epochs_max / epochs_run)


def estimates():
    """Expected and upper (worst-case epochs x MARGIN) GPU hours per experiment, from measured runtimes."""
    m = MEASURED
    a3 = sum(m["A3_dep_s0"][f] for f in FOLDS4)
    a3_up = sum(_job_upper(m["A3_dep_s0"][f], m["A3_dep_epochs"][f], 8) for f in FOLDS4)
    b9 = sum(m["B09_dep_s0"][f] for f in ("F1", "F4"))
    b9_up = sum(_job_upper(m["B09_dep_s0"][f], m["B09_dep_epochs"][f], 16) for f in ("F1", "F4"))
    q = 8 * m["C6_robust_unit"]["seconds"] * (2 * len(Q_SCENARIOS)) / m["C6_robust_unit"]["scenarios"] * 1.5 + 240   # + eval, I/O, checks
    b13f1 = m["B13_dep_F1"]["seconds"] + 120
    b13f4 = m["B13_dep_F1"]["train"] * m["F4_over_F1_epoch"] + m["B13_dep_F1"]["eval"] + 120 + 60       # + matched B09NR control
    r = SETUP_H["runner"]
    exp = {"POST-01": q / 3600 + r, "POST-02": a3 / 3600 + r, "POST-03": a3 / 3600 + r, "POST-04": b9 / 3600 + r,
           "POST-05": b13f1 / 3600 + r, "POST-06": b13f4 / 3600 + r}
    up = {"POST-01": q / 3600 * MARGIN + r, "POST-02": a3_up / 3600 * MARGIN + r, "POST-03": a3_up / 3600 * MARGIN + r,
          "POST-04": b9_up / 3600 * MARGIN + r, "POST-05": b13f1 / 3600 * MARGIN + r, "POST-06": b13f4 / 3600 * MARGIN + r}
    return exp, up


BUDGET = dict(cap_cu=12.0, protect_cu=3.0, report_reserve_h=0.10, pre_cell_minutes=5.0, mirror_minutes=15.0)


def sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


PROTOCOL_NOTES = {
    "POST-01": "Same frozen checkpoint, same corrupted inputs and clean targets for both arms; only q in the local-route gate changes "
               "(model.att = False sets q = 1). Inference only.",
    "POST-02": "C5 reduced capacity, 4-epoch cap, patience 2, refit, seed 0: identical to the A3 control (C5 job keys).",
    "POST-03": "Identical to C5 A3 except seed 1 (seed sets initialisation and mini-batch order).",
    "POST-04": "Original C3 B09 protocol (8-epoch cap, patience 2, refit), seed 1; two folds only: descriptive, not four-fold.",
    "POST-05": "C3B diagnostic protocol (3-epoch cap, no refit, inner-holdout checkpoint). Control B13 (geographic) and B09NR "
               "(B09 inner checkpoint, no refit) are matched; A3 (4 epochs + refit) is not matched. One fold: descriptive.",
    "POST-06": "Same as the C3B B13 run but on F4. A3 / B09 controls use refit (not matched); B09NR F4 is matched if the C3 "
               "inner checkpoint is readable. One fold: descriptive.",
}
