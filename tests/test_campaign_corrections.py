"""Targeted regression tests for the UM-FINAL independent-review corrections (package 2). Synthetic data on CPU only.

1 C7 with accepted graph (A3G-geo) and representation (A3R-R0) candidates: bound state, sealed evaluation, two frozen arms.
2 Resume: authoritative selection manifest (no refit / report rewrite), interrupted validation with a resumed BLEND,
  tampered evaluations / checkpoints / bound state, both test approval gates BEFORE any data load, per-arm test gating.
3 C5R screening on the F1 inner holdout; 4 status graph controls and the graph-specific acceptance rule.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.campaign import config as C  # noqa: E402
from src.campaign import official as OF  # noqa: E402
from src.campaign import stats as SS  # noqa: E402
from src.campaign.runner import CampaignRunner  # noqa: E402
from tests.test_campaign import fast, world  # noqa: E402,F401  (shared fixtures)

FAKE_PROF = dict(stats_s=1.0, core_s_per_origin=dict(flow=1e-4, status=1e-4), branch_s_per_step=dict(geo=1e-3), probe_s_per_step=1e-3,
                 rep_s_per_step={r: 1e-3 for r in C.REPS}, rep_pred_s_per_origin={r: 1e-4 for r in C.REPS},
                 predict_s_per_origin={f"{m}/{t}": 1e-4 for m in ("A1", "A2", "A3") for t in ("flow", "status")},
                 job_step_s={f"{m}/{t}": 1e-3 for m in ("A1", "A2", "A3") for t in ("flow", "status")},
                 job_hold_s_per_origin=dict(flow=1e-4, status=1e-4), ev_s=dict(flow=1.0, status=1.0))


def _runner(world, out, **S):
    r = CampaignRunner(out, world["cache"], None, "cpu", log=lambda *a: None, settings=dict(world["S"], **S),
                       **{k: v for k, v in world["kw"].items() if k != "device"})
    r.prof = dict(FAKE_PROF, code_hash=r.code_c, device="cpu")
    return r


def _sealed(world, out, phase, **S):
    return OF.SealedRunner(out, world["cache"], None, "cpu", phase, log=lambda *a: None, settings=dict(world["S"], **S),
                           **{k: v for k, v in world["sealed"].items() if k != "device"})


@pytest.fixture(scope="module")
def c7(world):
    """Development runner with two accepted campaign candidates trained on F4, frozen, then official validation once."""
    out = world["tmp"] / "UM-FINAL-c7"
    r = _runner(world, out)
    r.L.begin("C6")
    for mid in ("A3G-geo", "A3R-R0"):
        assert r.run_job(mid, "departures", "F4", 0, gate=False) == "done", mid
    (out / "decisions").mkdir(exist_ok=True)
    (out / "decisions" / "c6_decision.json").write_text(json.dumps(dict(acceptance={
        "A3G-geo": dict(accepted=True, tasks=["departures"]), "A3R-R0": dict(accepted=True, tasks=["departures"])})), encoding="utf-8")
    man, fsha = OF.freeze_development(r)
    del r
    vr = _sealed(world, out, "validation")
    vr.prof = dict(FAKE_PROF)
    sha = OF.run_validation(vr, log=lambda *a: None)
    return dict(out=out, man=man, fsha=fsha, sha=sha)


# ------------------------------------------------------------------ 1. accepted graph / representation candidates in C7
def test_c7_candidates_bound_state_and_two_arms(c7):
    out, man = c7["out"], c7["man"]
    ent = {(e["model"], e["task"]): e for e in man["entries"]}
    assert ent[("A3G-geo", "departures")]["state"]["graphs"]["fit_end"] == 2016
    assert ent[("A3R-R0", "departures")]["state"]["thresholds"]["path"].endswith("thresholds_E2016.npz")
    for mid in ("A3G-geo", "A3R-R0"):                                            # evaluated in the sealed runner without refitting
        d = json.loads((out / f"c7/validation/{mid}/departures/done.json").read_text(encoding="utf-8"))
        assert d["period_rows"] == [2112, 2208] and set(d["files"]) == {"metrics.csv", "eval_extras.npz", "pred.npz"}
    sm = json.loads((out / "c7/selection_manifest.json").read_text(encoding="utf-8"))
    assert c7["sha"] == OF.manifest_sha(out / "c7/selection_manifest.json")
    for t in C.TASKS:
        assert sm["research_arm"][t] in {c["model"] for c in man["contenders"] if t in c["tasks"]}
        assert sm["operational_arm"][t] in set(sm["operational_scores"][t])
        assert set(OF.OPERATIONAL[t]) <= set(sm["operational_scores"][t])
    assert "BLEND" in sm["operational_scores"]["departures"]
    assert sm["c7_plan_sha256"] == OF.manifest_sha(out / "c7/c7_plan.json")
    assert not (out / "c7/test").exists()


# ------------------------------------------------------------------ 2. resume and integrity
def test_selection_manifest_is_authoritative_on_resume(world, c7):
    out = c7["out"]
    files = [out / "c7/SELECTION_REPORT.md", out / "c7/selection_manifest.json"] + list((out / "c7/refit").rglob("final_model.pt"))
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in files}
    vr = _sealed(world, out, "validation"); vr.prof = dict(FAKE_PROF)
    assert OF.run_validation(vr, log=lambda *a: None) == c7["sha"]
    assert {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in files} == before


def test_interrupted_validation_resumes_blend_and_reuses_verified(world, c7, tmp_path):
    import shutil
    out = tmp_path / "copy"
    shutil.copytree(c7["out"], out)
    for f in ("selection_manifest.json", "selection_manifest.sha256", "SELECTION_REPORT.md"):
        (out / "c7" / f).unlink()
    (out / "c7/validation/VALIDATION_DONE.json").unlink()
    (out / "c7/validation/BLEND/arrivals/done.json").unlink()                   # interrupted mid-BLEND
    keep = (out / "c7/validation/A1/departures/pred.npz").stat().st_mtime_ns
    vr = _sealed(world, out, "validation"); vr.prof = dict(FAKE_PROF)
    sha = OF.run_validation(vr, log=lambda *a: None)
    sm = json.loads((out / "c7/selection_manifest.json").read_text(encoding="utf-8"))
    old = json.loads((c7["out"] / "c7/selection_manifest.json").read_text(encoding="utf-8"))
    assert sha and sm["research_arm"] == old["research_arm"] and sm["operational_arm"] == old["operational_arm"]
    assert "BLEND" in sm["operational_scores"]["departures"] and "BLEND" in sm["operational_scores"]["arrivals"]
    assert (out / "c7/validation/A1/departures/pred.npz").stat().st_mtime_ns == keep  # verified, not recomputed
    # a tampered stored evaluation STOPs instead of being reused or silently recomputed
    for f in ("selection_manifest.json", "selection_manifest.sha256"):
        (out / "c7" / f).unlink()
    p = out / "c7/validation/A2/status/pred.npz"
    p.write_bytes(p.read_bytes() + b"x")
    vr = _sealed(world, out, "validation"); vr.prof = dict(FAKE_PROF)
    with pytest.raises(SystemExit, match="does not verify"):
        OF.run_validation(vr, log=lambda *a: None)


def test_tampered_checkpoint_or_state_stops_before_validation(world, c7, tmp_path):
    import shutil
    for target in ("checkpoint", "state"):
        out = tmp_path / target
        shutil.copytree(c7["out"], out)
        man = json.loads((out / "c7/freeze_manifest.json").read_text(encoding="utf-8"))
        e = next(x for x in man["entries"] if x["model"] == "A3G-geo")
        p = Path(e["checkpoint"] if target == "checkpoint" else e["state"]["graphs"]["path"])
        orig = p.read_bytes()
        p.write_bytes(orig + b"x")                                              # entries point to the original out: restore after
        try:
            with pytest.raises(SystemExit, match="hash mismatch"):
                _sealed(world, out, "validation")
        finally:
            p.write_bytes(orig)


def test_both_test_gates_before_any_data_and_descriptive_tamper(world, c7):
    out, sha = c7["out"], c7["sha"]
    bogus = dict(cd_full=None, periods=world["sealed"]["periods"])                # data loading would fail: gates must fire first
    mk = lambda **S: OF.SealedRunner(out, "/nonexistent/cache", None, "cpu", "test", log=lambda *a: None, settings=dict(world["S"], **S), **bogus)
    with pytest.raises(SystemExit, match="APPROVED_FINAL_TEST"):
        mk()
    with pytest.raises(SystemExit, match="does not equal"):
        mk(approved_final_test=True, frozen_manifest_sha256="0" * 64)
    sm = json.loads((out / "c7/selection_manifest.json").read_text(encoding="utf-8"))
    assert sm["descriptive_entries"], "the C7 plan declares the descriptive arm"
    p = Path(sm["descriptive_entries"][0]["checkpoint"])
    orig = p.read_bytes()
    p.write_bytes(orig + b"x")
    try:
        with pytest.raises(SystemExit, match="hash mismatch"):
            mk(approved_final_test=True, frozen_manifest_sha256=sha)
    finally:
        p.write_bytes(orig)
    assert not (out / "c7/test").exists()


def test_final_test_gates_each_arm(world, c7, monkeypatch, tmp_path):
    import shutil
    out = tmp_path / "t"
    shutil.copytree(c7["out"], out)
    real = OF.eval_estimate
    monkeypatch.setattr(OF, "eval_estimate", lambda r, ents, per: 1e12 if any(e.get("role") == "descriptive" for e in ents) else real(r, ents, per))
    tr = _sealed(world, out, "test", approved_final_test=True, frozen_manifest_sha256=c7["sha"]); tr.prof = dict(FAKE_PROF)
    res = OF.run_test(tr, log=lambda *a: None)
    assert res["primary"] >= 6 and res["descriptive"] == "skipped_budget"
    led = json.loads((out / "budget_ledger.json").read_text(encoding="utf-8"))
    assert any(u["uid"] == "test/descriptive" and u["outcome"] == "skipped_budget" for u in led["units"])
    assert not (out / "c7/test/descriptive").exists() and (out / "c7/test/TEST_DONE.json").exists()


# ------------------------------------------------------------------ 3. C5R screening window
def test_c5r_screening_uses_f1_inner_holdout(world, monkeypatch):
    from src.campaign import reps as RP
    r = _runner(world, world["tmp"] / "UM-FINAL-c5r", stages=["C5R"])
    calls = []

    def fake_train(make, v, dd, banks, task, train_end, freeze, L, **k):
        calls.append((train_end, freeze)); raise RuntimeError("stop after recording")
    monkeypatch.setattr(RP, "train_rep", fake_train)
    monkeypatch.setattr(r, "decide_c5r", lambda promo: {})
    r.run_c5r()
    E1 = world["kw"]["folds"]["F1"]["train"][1]
    scr = calls[:len([x for x in C.REPS]) * len(C.FLOW_TASKS)]
    assert scr and all(c == (E1 - 1344, E1 - 1344) for c in scr), scr[:3]
    assert all(c[0] <= E1 for c in scr)                                          # holdout ends at F1's training end (< every outer month)


# ------------------------------------------------------------------ 4. status controls and graph acceptance rule
def test_status_graph_controls_and_acceptance_rule(world, monkeypatch):
    """Rule test: the paired comparison is stubbed (A beats B iff A is 'good' and B is not); real unit-stat files are written so
    the production analysis path (file discovery, four-fold requirement, decision) is exercised."""
    from src.campaign import analysis as AN
    assert {"random_deg", "random_dist", "network"} <= set(C.GRAPHS_STATUS)
    for network_good in (True, False):
        good = {"geo", "od", "func"} | ({"network"} if network_good else set())

        def cmp(r, task, A, B, m, label, extra=None, good=good):
            a, b = (extra or {}).get("A"), (extra or {}).get("B")
            if len(A[0]) < 4 or len(B[0]) < 4:
                return dict(task=task, comparison=label, **(extra or {}), **{"class": "not_evaluated (folds)"})
            cl = "meaningfully_beneficial" if a in good and b not in good else "practically_equivalent"
            return dict(task=task, comparison=label, **(extra or {}), **{"class": cl})
        monkeypatch.setattr(AN, "_cmp", cmp)
        r = _runner(world, world["tmp"] / f"UM-FINAL-g{network_good}")
        task = "departures"
        f = "F4"
        E, val = r.folds[f]["train"][1], tuple(r.folds[f]["validation"])
        p, y, m, _ = r._naive("B02", task, E, val)
        st = SS.unit_stats(torch.as_tensor(p), torch.as_tensor(y), torch.as_tensor(m), SS.subgroups(r, f, task), task)
        kinds = ("self", "random_deg", "random_dist", "geo", "od", "func", "network")
        for ff in r.CS["folds"]:
            for k in kinds + ("core",):
                d = r.unit_dir("C5G", f"g2/{k}/{task}/{ff}" if k != "core" else f"core/{task}/{ff}"); d.mkdir(parents=True, exist_ok=True)
                r.save_stats(d, st)
        dec = AN.c5g(r)[task]
        assert dec["controls"]["geo"]["random_deg"] == "meaningfully_beneficial", dec["controls"]
        if network_good:                                                         # does not beat network pooling -> not graph-specific
            assert dec["beneficial_graphs"] == [] and dec["graph_necessity"] != "meaningfully_beneficial"
        else:
            assert "geo" in dec["beneficial_graphs"] and dec["graph_necessity"] == "meaningfully_beneficial"
        assert dec["scope"].startswith("frozen RASP-Net core")
        st_dec = AN.c5g(r)["status"]                                              # no status units: missing controls -> inconclusive
        assert st_dec["graph_necessity"] == "inconclusive" and st_dec["beneficial_graphs"] == []
        # a missing random_deg control (three folds only) makes the claim inconclusive
        import shutil
        shutil.rmtree(r.unit_dir("C5G", f"g2/random_deg/{task}/F2"))
        dec = AN.c5g(r)[task]
        assert dec["beneficial_graphs"] == [] and "random_deg" in dec["missing_controls"]
