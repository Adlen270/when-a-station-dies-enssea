"""Explorer tests (app/explorer.py, app/app.py): every number on the page starts here.

The expected values are derived from replay.npz by other means than the explorer uses: target bins from clock arithmetic, silences
from a text search, scores from the archived files. `small` is a real slice (12 stations, 60 issue times) in which a few recorded
counts are marked unavailable, because the installed week contains none. Skipped when the replay assets are not installed.
"""

import csv
import hashlib
import http.client
import io
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import psutil
import pytest

from app import app as APP
from app import explorer as EX

pytestmark = pytest.mark.skipif(not (EX.ASSETS / "replay.npz").is_file(), reason="replay assets not installed")
LEADS = (15, 30, 60, 180)
GAP_BINS, GAP_STATION = range(20, 24), 3                 # target bins made unavailable in the small copy


@pytest.fixture(scope="module")
def replay():
    return EX.Replay()


@pytest.fixture(scope="module")
def raw():
    with np.load(EX.ASSETS / "replay.npz", allow_pickle=False) as z:
        return {k: z[k] for k in ("origin_ts", "y_departures", "y_arrivals", "pred_departures", "pred_arrivals", "y_status", "pred_status")}


def install(folder, arrays, n):
    """Write a consistent asset folder: arrays, the first n stations, and a model_info.json with matching hashes."""
    np.savez(folder / "replay.npz", **arrays)
    rows = (EX.ASSETS / "stations.csv").read_text(encoding="utf-8").splitlines()
    order = rows[0].split(",").index("node_index")
    keep = [r for r in csv.reader(rows[1:]) if int(r[order]) < n]
    with open(folder / "stations.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([rows[0].split(","), *keep])
    info = json.loads((EX.ASSETS / "model_info.json").read_text(encoding="utf-8"))
    info["files"] = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in ("replay.npz", "stations.csv")}
    (folder / "model_info.json").write_text(json.dumps(info), encoding="utf-8")


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    folder, n, issues = tmp_path_factory.mktemp("assets"), 12, 60
    with np.load(EX.ASSETS / "replay.npz", allow_pickle=False) as z:
        arrays = {}
        for k in z.files:
            v = z[k]
            if v.ndim and v.shape[0] == len(z["origin_ts"]):
                v = v[:issues]
            axis = {"pred_status": 2, "y_status": 2, "pred_departures": 2, "pred_arrivals": 2, "y_departures": 2, "y_arrivals": 2}.get(k, 1)
            arrays[k] = np.take(v, range(n), axis=axis) if v.ndim > axis and v.shape[axis] == 1200 else v
    for flow in EX.FLOWS:
        y = arrays[f"y_{flow}"] = arrays[f"y_{flow}"].copy()
        for i, lead in enumerate(LEADS):
            for k in GAP_BINS:
                y[k + 1 - lead // 15, i, GAP_STATION] = -1
    install(folder, arrays, n)
    return folder, arrays


# ---------------------------------------------------------------------------------------------------- alignment and sums
def test_every_forecast_sits_on_the_bin_that_ends_one_lead_after_its_issue(replay, raw):
    rng, t0 = np.random.default_rng(7), int(raw["origin_ts"][0])
    for _ in range(4000):
        f, i, o, s = rng.integers(2), rng.integers(4), rng.integers(672), rng.integers(1200)
        ends = int(raw["origin_ts"][o]) + 60 * LEADS[i]                       # wall-clock end of the target bin
        k = (ends - t0) // 900 - 1
        assert replay.end(k) == ends and replay.issued(k, i) == raw["origin_ts"][o]
        assert replay.expected[f, i, k, s] == raw[f"pred_{EX.FLOWS[f]}"][o, i, s]
        assert replay.recorded[f, k, s] == raw[f"y_{EX.FLOWS[f]}"][o, i, s]
    assert replay.new_york(replay.end(-1)) == "2025-07-31T20:00-04:00" and replay.new_york(replay.end(682)) == "2025-08-07T22:45-04:00"


def test_no_forecast_is_invented_outside_the_issued_range(replay):
    for i, lead in enumerate(LEADS):
        has = ~np.isnan(replay.expected[:, i]).any(axis=(0, 2))
        assert has.sum() == 672 and has.argmax() == lead // 15 - 1


def test_window_sums_match_the_raw_arrays_and_the_csv(replay, raw):
    a, b, i = 160, 168, 2                                                    # Saturday 12:00-14:00, one hour ahead
    issues = [k + 1 - 4 for k in range(a, b)]
    rows = list(csv.DictReader(io.StringIO(replay.window_csv(a, b, i).lstrip("\ufeff"))))
    assert len(rows) == 1200 and rows[0]["window_start_new_york"] == "2025-08-02T12:00-04:00"
    for flow in EX.FLOWS:
        e = raw[f"pred_{flow}"][issues, i].astype(np.float64).sum(0)
        r = raw[f"y_{flow}"][issues, i].astype(np.int64).sum(0)
        np.testing.assert_allclose([float(x[f"expected_{flow}"]) for x in rows], e, atol=6e-5)
        assert [int(x[f"recorded_{flow}"]) for x in rows] == r.tolist()
        np.testing.assert_allclose([float(x[f"error_{flow}_forecast_minus_recorded"]) for x in rows], e - r, atol=6e-5)


# ---------------------------------------------------------------------------------------------------- derived signals
def test_silent_stations_found_by_an_independent_search(replay, raw):
    y = {f: np.concatenate([raw[f"y_{f}"][:, 0], raw[f"y_{f}"][-11:, 3]]) for f in EX.FLOWS}          # one row per target bin
    p = sum(raw[f"pred_{f}"][:, 2].astype(np.float64) for f in EX.FLOWS)                              # 60 min: first bin is 3
    found = set()
    for s in range(1200):
        text = "".join("0" if d == 0 and a == 0 else "x" for d, a in zip(y["departures"][:, s], y["arrivals"][:, s]))
        for m in re.finditer("0{8,}", text):
            if p[max(0, m.start() - 3):max(0, m.end() - 3), s].sum() >= 20:
                found.add((s, m.start(), m.end()))
    listed = replay.silences()
    assert {(e["station"], e["start"], e["end"]) for e in listed} == found and len(found) == 20
    assert [e["expected"][2] for e in listed] == sorted((e["expected"][2] for e in listed), reverse=True)
    meta = replay.meta()                                                      # what the page receives
    assert meta["silences"] == listed and meta["silent_rule"]["if_expected_15"] == len(replay.silences(min_expected=15.0))
    assert meta["silent_rule"]["if_3_hours"] == len(replay.silences(min_bins=12))


def test_clear_miss_rule():
    assert EX.surprise(5, 5) == 0 and EX.surprise(8, 0) == pytest.approx(4) and EX.surprise(2, 9) < 0 < EX.surprise(9, 2)
    # Fixed forecasts, Poisson counts: about 0.27% would exceed 3 for a normal residual; the rule must stay of that order.
    counts = np.random.default_rng(1).poisson(20.0, 200_000)
    assert 0.001 < (np.abs(EX.surprise(20.0, counts)) >= EX.CLEAR_MISS).mean() < 0.005


def test_status_is_read_at_the_end_of_the_target_bin(replay, raw):
    s = 665
    d = replay.station(s)
    for o, i in ((0, 0), (100, 1), (300, 2), (671, 3)):
        np.testing.assert_allclose(d["prob"][o * 4 + i], raw["pred_status"][o, i, s], atol=1e-7)
        assert d["observed"][o + LEADS[i] // 15] == raw["y_status"][o, i, s]


# ---------------------------------------------------------------------------------------------------- missing and unsafe data
def test_unavailable_counts_are_never_zero(small):
    folder, arrays = small
    r = EX.Replay(folder)
    assert (r.recorded[:, list(GAP_BINS), GAP_STATION] == -1).all() and (r.recorded < 0).sum() == 8
    w = r.window(20, 26, 0)                                                   # four unavailable bins, two recorded ones
    assert w["matched"][:, GAP_STATION].tolist() == [2, 2] and w["unavailable"][:, GAP_STATION].tolist() == [4, 4]
    kept = arrays["pred_departures"][[24, 25], 0, GAP_STATION].astype(np.float64).sum()
    assert w["expected"][0, GAP_STATION] == pytest.approx(kept)
    row = list(csv.DictReader(io.StringIO(r.window_csv(20, 24, 0).lstrip("\ufeff"))))[GAP_STATION]
    assert row["recorded_departures"] == row["error_departures_forecast_minus_recorded"] == "" and row["unavailable_bins_departures"] == "4"
    every = r.silences(1, 0.0)                                                # any run of zeros, however short
    assert not any(e["station"] == GAP_STATION and e["start"] < 24 and e["end"] > 20 for e in every)
    assert any(e["start"] >= r.issues and e["oldest_report_min"] is None for e in every)       # starts after the last feed snapshot
    exported = list(csv.DictReader(io.StringIO(r.station_csv(GAP_STATION).lstrip("\ufeff"))))
    assert [x["recorded_arrivals"] for x in exported[20:24]] == [""] * 4 and exported[24]["recorded_arrivals"] != ""


def test_unverified_assets_are_refused(small, tmp_path):
    folder, arrays = small
    with pytest.raises(EX.ReplayError, match="not found"):
        EX.Replay(tmp_path)
    install(tmp_path, arrays, 12)
    info = json.loads((tmp_path / "model_info.json").read_text(encoding="utf-8"))
    (tmp_path / "model_info.json").write_text(json.dumps(dict(info, forecasts_available=False)), encoding="utf-8")
    with pytest.raises(EX.ReplayError, match="never shown"):
        EX.Replay(tmp_path)
    (tmp_path / "model_info.json").write_text(json.dumps(info), encoding="utf-8")
    with open(tmp_path / "stations.csv", "a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(EX.ReplayError, match="SHA-256"):
        EX.Replay(tmp_path)


# ---------------------------------------------------------------------------------------------------- official evidence
def test_official_scores_are_the_archived_ones():
    o, folder = EX.official_test(), EX.C7_TEST / "primary"
    for model in EX.MODELS:
        for task, metric in (("departures", "mae"), ("arrivals", "mae"), ("status", "macro_f1")):
            lines = [x.split(",") for x in (folder / model / task / "metrics.csv").read_text(encoding="utf-8").splitlines()]
            col = {name: j for j, name in enumerate(lines[0])}
            for i, lead in enumerate(LEADS):
                [value] = [x[col["value"]] for x in lines[1:] if x[col["horizon"]] == str(lead // 15) and x[col["metric"]] == metric and x[col["population"]] == "full"]
                assert o["scores"][task][model][i] == float(value)
    assert all(p > a for p, a in zip(o["scores"]["status"]["B02"], o["scores"]["status"]["A3"]))     # persistence wins on status
    assert {v for t in EX.FLOWS for v in o["verdicts"][t]["B09"]} == {"inconclusive"}


# ---------------------------------------------------------------------------------------------------- server
@pytest.fixture(scope="module")
def server(small):
    who = APP.identity(small[0])
    s = APP.Server(0, EX.Replay(small[0]), who)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


def ask(server, path, host=None, method="GET"):
    port = server.server_address[1]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.putrequest(method, path, skip_host=True)
    c.putheader("Host", host or f"127.0.0.1:{port}")
    c.endheaders()
    r = c.getresponse()
    return r.status, r.read(), r.headers


def test_server_serves_the_page_and_the_arrays_locally(server):
    assert server.server_address[0] == "127.0.0.1"
    status, page, headers = ask(server, "/")
    assert status == 200 and b"When a Station Dies" in page and "default-src 'self'" in headers["Content-Security-Policy"]
    replay = server.replay
    np.testing.assert_array_equal(np.frombuffer(ask(server, "/api/expected")[1], "<f2").reshape(replay.expected.shape), replay.expected)
    np.testing.assert_array_equal(np.frombuffer(ask(server, "/api/recorded")[1], "<i2").reshape(replay.recorded.shape), replay.recorded)
    assert len(json.loads(ask(server, "/api/meta")[1])["stations"]) == 12
    assert APP.listening(server.server_address[1]) == server.who
    status, _, headers = ask(server, "/export/window.csv?from=20&to=28&lead=60")
    assert status == 200 and headers["Content-Disposition"].startswith("attachment")


@pytest.mark.parametrize("path, status", [
    ("/static/../app.py", 404), ("/static/%2e%2e/explorer.py", 404), ("/geo/..%2f..%2frequirements.txt", 404), ("/geo/README.md", 404), ("/assets/replay.npz", 404),
    ("/api/station/12", 400), ("/api/station/-1", 400), ("/api/station/x", 400), ("/export/window.csv?from=9&to=9&lead=60", 400),
    ("/export/window.csv?from=0&to=8&lead=45", 400), ("/export/window.csv", 400)])
def test_server_refuses_anything_else(server, path, status):
    assert ask(server, path)[0] == status


def test_server_answers_only_this_computer(server):
    assert ask(server, "/api/meta", host="evil.example")[0] == 403
    assert ask(server, "/", method="POST")[0] == 501


def test_server_starts_no_thread_while_serving(server, monkeypatch):
    """Out of memory, Thread.start() can wait forever; the explorer once stopped answering that way."""
    def refuse(self):
        raise AssertionError("a thread was started for a request")
    monkeypatch.setattr(threading.Thread, "start", refuse)
    assert [ask(server, f"/api/station/{i}")[0] for i in range(12)] == [200] * 12


def test_server_survives_answers_that_run_out_of_memory(server, monkeypatch):
    def exhausted(station):
        raise MemoryError
    with monkeypatch.context() as m:
        m.setattr(server.replay, "station", exhausted)
        for _ in range(2 * APP.WORKERS):
            with pytest.raises((http.client.HTTPException, ConnectionError)):
                ask(server, "/api/station/3")
    assert ask(server, "/api/station/3")[0] == 200


def test_idle_connections_do_not_block_the_page(server, monkeypatch):
    monkeypatch.setattr(APP.Handler, "timeout", 0.3)
    idle = [socket.create_connection(server.server_address) for _ in range(3 * APP.WORKERS)]
    start = time.time()
    assert ask(server, "/")[0] == 200 and time.time() - start < 4
    for s in idle:
        s.close()


def test_a_running_explorer_is_found_without_waiting(server):
    """The launcher looks at ten ports before it starts; asking each closed one used to cost two seconds."""
    sockets = [socket.socket() for _ in range(10)]
    for s in sockets:
        s.bind(("127.0.0.1", 0))
    free = [s.getsockname()[1] for s in sockets]
    for s in sockets:
        s.close()
    port, start = server.server_address[1], time.time()
    assert APP.running(free, server.who) is None and APP.running([*free, port], server.who) == port
    assert APP.running([port], dict(server.who, id="another project")) is None
    assert time.time() - start < 2


def test_program_starts_small_and_a_second_start_reuses_it():
    """What the launcher runs. Numpy must not reserve memory per processor core: that alone took this server from 70 to 420 MB."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_NUM_THREADS"}
    command = [sys.executable, str(EX.APP / "app.py"), "--no-browser", "--port", str(port)]
    first = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL)
    try:
        deadline = time.time() + 40
        while APP.listening(port) is None and time.time() < deadline:
            time.sleep(0.2)
        assert APP.listening(port) == APP.identity(EX.ASSETS)
        used = [p.memory_info() for p in (psutil.Process(first.pid), *psutil.Process(first.pid).children(recursive=True))]
        assert sum(getattr(m, "private", m.rss) for m in used) < 160e6
        second = subprocess.run(command, env=env, capture_output=True, text=True, timeout=40)
        assert second.returncode == 0 and "already running" in second.stdout
    finally:
        for p in (*psutil.Process(first.pid).children(recursive=True), first):
            p.kill()


def test_page_contacts_nothing_but_street_tiles():
    text = "\n".join(p.read_text(encoding="utf-8") for p in (EX.APP / "static").rglob("*") if p.suffix in (".html", ".js", ".css", ".svg"))
    # w3.org is the SVG namespace name; citybik.es is the credit link, opened only by a click.
    assert set(re.findall(r"https?://([^/\s\"'`]+)", text)) == {"tile.openstreetmap.org", "www.w3.org", "citybik.es"}
