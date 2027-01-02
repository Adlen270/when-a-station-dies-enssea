"""Read-only data layer of the explorer: verified replay arrays -> target-bin view, silent stations, station detail, exports.

Time: bin k covers [t0 + 900 k, t0 + 900 (k + 1)). The forecast for bin k at lead H (steps of 15 min) was issued at bin end - H * 15 min,
so "60 minutes ahead" is the distance from issue to the END of one 15-minute bin, never a one-hour total.
"""

import csv
import hashlib
import io
import json
import threading
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

APP = Path(__file__).resolve().parent
ROOT = APP.parent
ASSETS = APP / "assets"
C7_TEST = ROOT / "results" / "UM-FINAL" / "c7" / "test"
NEW_YORK = ZoneInfo("America/New_York")
BIN = 900                                                # seconds
FLOWS = ("departures", "arrivals")
STATUS = ("empty", "normal", "full")
FEED = ("none", "empty", "normal", "full", "closed")     # what the station's own feed said at an instant
SILENT_MIN_BINS, SILENT_MIN_EXPECTED, SILENT_LEAD = 8, 20.0, 60
CLEAR_MISS = 3.0                                         # |signed Poisson deviance residual| beyond which a miss is called clear
MODELS = {"A3": "RASP-Net", "B09": "GRU", "B02": "Persistence", "B05": "Seasonal profile"}


class ReplayError(RuntimeError):
    """The installed replay cannot be shown; the message says what to do."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def surprise(expected, recorded):
    """Signed Poisson deviance residual, positive when the forecast is above the record (screening rule, not a confidence interval)."""
    e, r = np.maximum(np.asarray(expected, float), 1e-9), np.asarray(recorded, float)
    term = np.where(r > 0, r * np.log(np.maximum(r, 1) / e), 0.0) - (r - e)
    return np.sign(e - r) * np.sqrt(np.maximum(2 * term, 0))


class Replay:
    """The validated historical replay, aligned by target bin. Nothing is written and no value is imputed."""

    def __init__(self, assets=ASSETS):
        assets = Path(assets)
        for name in ("model_info.json", "stations.csv", "replay.npz"):
            if not (assets / name).is_file():
                raise ReplayError(f"Replay data not found: {assets / name}. See app/README.md, 'Replay data'.")
        self.info = json.loads((assets / "model_info.json").read_text(encoding="utf-8"))
        if not self.info.get("forecasts_available") or not self.info.get("validation", {}).get("all_passed"):
            raise ReplayError("The installed replay has no validated forecasts. Substitute predictions are never shown; "
                              "install the verified app_bundle.zip (app/README.md, 'Replay data').")
        for name in ("stations.csv", "replay.npz"):
            if sha256(assets / name) != self.info["files"][name]:
                raise ReplayError(f"{name} does not match the SHA-256 recorded in model_info.json. Reinstall app_bundle.zip.")
        self.path = assets / "replay.npz"
        self._lock, self._status = threading.Lock(), None
        with np.load(self.path, allow_pickle=False) as z:
            self.steps = tuple(int(h) for h in z["h"])
            issued = z["origin_ts"].astype(np.int64)
            if (np.diff(issued) != BIN).any():
                raise ReplayError("Issue times are not consecutive 15-minute steps.")
            self.t0, self.issues = int(issued[0]), len(issued)
            self.gate = z["net_flow_avail_q"].astype(float)
            self._align(z)
        self.leads = tuple(15 * h for h in self.steps)
        self._load_stations(assets / "stations.csv")

    def _align(self, z):
        """expected[flow, lead, bin, station] (NaN = no forecast at this lead); recorded[flow, bin, station] (-1 = unavailable)."""
        shape = z["y_departures"].shape
        self.bins, self.n = self.issues + max(self.steps) - 1, shape[2]
        self.expected = np.full((2, len(self.steps), self.bins, self.n), np.nan, "<f2")
        self.recorded = np.full((2, self.bins, self.n), -1, "<i2")
        for f, flow in enumerate(FLOWS):
            predicted, observed = z[f"pred_{flow}"], z[f"y_{flow}"]
            for i, h in enumerate(self.steps):
                target = slice(h - 1, h - 1 + self.issues)
                known, new = self.recorded[f, target], observed[:, i]
                if ((known >= 0) & (new >= 0) & (known != new)).any():
                    raise ReplayError("The same target bin has different recorded counts at different leads.")
                self.recorded[f, target] = np.where(new >= 0, new, known)
                self.expected[f, i, target] = predicted[:, i]

    def _load_stations(self, path):
        areas = {f["properties"]["code"]: f["properties"] for f in
                 json.loads((APP / "geo" / "neighbourhoods.geojson").read_text(encoding="utf-8"))["features"]}
        with open(APP / "geo" / "station_neighbourhoods.csv", encoding="utf-8", newline="") as f:
            area_of = {r["station_id"]: r["nta2020"] for r in csv.DictReader(f)}
        with open(path, encoding="utf-8", newline="") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: int(r["node_index"]))
        if [int(r["node_index"]) for r in rows] != list(range(self.n)):
            raise ReplayError("stations.csv does not list every station of the replay exactly once.")
        missing = [r["id"] for r in rows if r["id"] not in area_of]
        if missing:
            raise ReplayError(f"{len(missing)} stations have no neighbourhood; run scripts/build_app_geography.py.")
        self.stations = [dict(id=r["id"], name=r["name"], lat=float(r["latitude"]), lon=float(r["longitude"]), area=area_of[r["id"]])
                         for r in rows]
        self.areas = {code: areas[code] for code in sorted({s["area"] for s in self.stations})}

    # ---- time ---------------------------------------------------------------------------------------------------------------
    def end(self, k):
        """Unix time at which bin k ends."""
        return self.t0 + BIN * (k + 1)

    def issued(self, k, lead):
        """Unix time at which the forecast for bin k at this lead index was issued."""
        return self.end(k) - 60 * self.leads[lead]

    @staticmethod
    def new_york(ts):
        return datetime.fromtimestamp(ts, NEW_YORK).isoformat(timespec="minutes")

    # ---- silent stations ----------------------------------------------------------------------------------------------------
    def silences(self, min_bins=SILENT_MIN_BINS, min_expected=SILENT_MIN_EXPECTED, lead=SILENT_LEAD):
        """Runs of bins with zero recorded departures AND arrivals while the forecast kept expecting movements, largest first."""
        both = self.expected.astype(np.float32).sum(axis=0)
        zero = (self.recorded == 0).all(axis=0)
        edge = np.diff(np.pad(zero, ((1, 1), (0, 0))).astype(np.int8), axis=0)
        starts, stops = np.nonzero(edge.T == 1), np.nonzero(edge.T == -1)
        i, feed, out = self.leads.index(lead), self.feed(), []
        for s, a, b in zip(starts[0], starts[1], stops[1]):
            if b - a < min_bins or np.nansum(both[i, a:b, s]) < min_expected:
                continue
            state, age = feed["state"][a:min(b, self.issues), s], feed["age"][a:min(b, self.issues), s]    # empty after the last snapshot
            out.append(dict(
                station=int(s), start=int(a), end=int(b), ongoing=bool(b == self.bins),
                expected=[round(float(np.nansum(both[j, a:b, s])), 3) for j in range(len(self.leads))],
                feed={name: round(float((state == c).mean()), 4) for c, name in enumerate(FEED)} if len(state) else {},
                oldest_report_min=int(age.max()) if len(age) else None))
        return sorted(out, key=lambda e: -e["expected"][i])

    # ---- status -------------------------------------------------------------------------------------------------------------
    def _status_arrays(self):
        with self._lock:
            if self._status is None:
                with np.load(self.path, allow_pickle=False) as z:
                    known, closed, cls = z["st_observed"], z["st_closed"], z["st_class_now"]
                    state = np.where(closed, FEED.index("closed"), np.where(cls >= 0, cls + 1, 0)).astype(np.int8)
                    target, now = z["y_status"], z["st_class_now"].copy()
                    now[z["st_stale"]] = -1
                    observed = np.full((self.bins + 1, self.n), -1, np.int8)        # class at instant t0 + 900 i
                    observed[0] = now[0]
                    for j, h in enumerate(self.steps):
                        observed[h:h + self.issues] = np.where(target[:, j] >= 0, target[:, j], observed[h:h + self.issues])
                    self._status = dict(prob=z["pred_status"], observed=observed, reported=cls,
                                        feed=dict(state=state, stale=z["st_stale"], age=z["st_age_min"], usable=known))
            return self._status

    def feed(self):
        return self._status_arrays()["feed"]

    def station(self, s):
        """Status forecasts, observed status and feed state of one station (flows are already in the browser)."""
        st = self._status_arrays()
        return dict(station=s, prob=[[round(float(p), 7) for p in row] for row in st["prob"][:, :, s].reshape(-1, 3)],
                    observed=st["observed"][:, s].tolist(), reported=st["reported"][:, s].tolist(),
                    feed=dict(state=st["feed"]["state"][:, s].tolist(), stale=st["feed"]["stale"][:, s].astype(int).tolist(),
                              age_min=[int(v) for v in st["feed"]["age"][:, s]]))

    def noise_check(self, bins=8, lead=SILENT_LEAD, seed=0):
        """Share of station-windows called clear misses, in the record and in counts simulated as Poisson around the same forecast."""
        i, h = self.leads.index(lead), self.steps[self.leads.index(lead)]
        e, r = self.expected[:, i, h - 1:h - 1 + self.issues].astype(np.float64), self.recorded[:, h - 1:h - 1 + self.issues]
        ok = (r >= 0).all(0)
        blocks = lambda x: np.where(ok, x, 0)[:self.issues // bins * bins].reshape(-1, bins, self.n).sum(1)
        e, r = blocks(e.sum(0)), blocks(r.sum(0))
        share = lambda counts: round(float((np.abs(surprise(e, counts)) >= CLEAR_MISS).mean()), 5)
        return dict(threshold=CLEAR_MISS, bins=bins, lead=lead, recorded=share(r), chance=share(np.random.default_rng(seed).poisson(e)))

    # ---- summaries ----------------------------------------------------------------------------------------------------------
    def scores(self):
        """Descriptive replay-week errors per flow and lead over matched station-bins (development data, not the official test)."""
        out = {}
        for f, flow in enumerate(FLOWS):
            rows = []
            for i, lead in enumerate(self.leads):
                e, r = self.expected[f, i].astype(np.float64), self.recorded[f].astype(np.float64)
                ok = ~np.isnan(e) & (r >= 0)
                d = e[ok] - r[ok]
                rows.append(dict(lead=lead, n=int(ok.sum()), mae=float(np.abs(d).mean()), rmse=float(np.sqrt((d ** 2).mean())),
                                 mean_recorded=float(r[ok].mean())))
            out[flow] = rows
        return out

    def meta(self):
        wider = self.silences(min_expected=15.0)                       # one search; the shown rule and the 3-hour variant are subsets
        silences = [e for e in wider if e["expected"][self.leads.index(SILENT_LEAD)] >= SILENT_MIN_EXPECTED]
        return dict(
            t0=self.t0, bin=BIN, bins=self.bins, issues=self.issues, leads=self.leads, steps=self.steps, flows=FLOWS, status=STATUS,
            feed=FEED, stations=self.stations, areas=self.areas, silences=silences,
            silent_rule=dict(min_bins=SILENT_MIN_BINS, min_expected=SILENT_MIN_EXPECTED, lead=SILENT_LEAD,
                             if_expected_15=len(wider), if_3_hours=sum(e["end"] - e["start"] >= 12 for e in silences)),
            noise=self.noise_check(),
            gate_min=float(self.gate.min()), unavailable=int((self.recorded < 0).sum()), scores=self.scores(),
            source=dict(created=self.info["created_utc"], replay_sha256=self.info["files"]["replay.npz"],
                        checkpoints={m["task"]: m["sha256"] for m in self.info["models"]},
                        frozen=all(self.info["freeze_manifest"]["matches"].values())),
            official=official_test())

    # ---- exports ------------------------------------------------------------------------------------------------------------
    def window(self, a, b, lead):
        """Matched sums per station over bins [a, b): forecast available at this lead AND count recorded, separately per flow."""
        if not (0 <= a < b <= self.bins and 0 <= lead < len(self.leads)):
            raise ValueError("window outside the replay")
        e, r = self.expected[:, lead, a:b].astype(np.float64), self.recorded[:, a:b]
        forecast = ~np.isnan(e)
        ok = forecast & (r >= 0)
        return dict(expected=np.where(ok, e, 0).sum(1), recorded=np.where(ok, r, 0).sum(1), matched=ok.sum(1),
                    unavailable=(forecast & (r < 0)).sum(1))

    def window_csv(self, a, b, lead):
        w = self.window(a, b, lead)
        head = ["station_id", "station_name", "latitude", "longitude", "neighbourhood", "window_start_new_york", "window_end_new_york",
                "lead_minutes"]
        for flow in FLOWS:
            head += [f"expected_{flow}", f"recorded_{flow}", f"error_{flow}_forecast_minus_recorded", f"matched_bins_{flow}",
                     f"unavailable_bins_{flow}"]
        rows = []
        for s, st in enumerate(self.stations):
            row = [st["id"], st["name"], st["lat"], st["lon"], self.areas[st["area"]]["name"], self.new_york(self.end(a - 1)),
                   self.new_york(self.end(b - 1)), self.leads[lead]]
            for f in range(2):
                n, e, r = int(w["matched"][f, s]), float(w["expected"][f, s]), int(w["recorded"][f, s])
                row += ([round(e, 4), r, round(e - r, 4)] if n else ["", "", ""]) + [n, int(w["unavailable"][f, s])]
            rows.append(row)
        return _csv(head, rows)

    def station_csv(self, s):
        st, detail = self.stations[s], self._status_arrays()
        head = ["station_id", "station_name", "neighbourhood", "lead_minutes", "issued_new_york", "bin_start_new_york", "bin_end_new_york",
                "expected_departures", "recorded_departures", "expected_arrivals", "recorded_arrivals", "p_empty", "p_normal", "p_full",
                "observed_status_at_bin_end", "feed_state_at_issue", "last_report_age_minutes_at_issue"]
        rows = []
        for i, h in enumerate(self.steps):
            for o in range(self.issues):
                k = o + h - 1
                count = [("" if v < 0 else int(v)) for v in self.recorded[:, k, s]]
                e = [round(float(v), 4) for v in self.expected[:, i, k, s]]
                seen = int(detail["observed"][k + 1, s])
                rows.append([st["id"], st["name"], self.areas[st["area"]]["name"], self.leads[i], self.new_york(self.issued(k, i)),
                             self.new_york(self.end(k - 1)), self.new_york(self.end(k)), e[0], count[0], e[1], count[1],
                             *(round(float(p), 4) for p in detail["prob"][o, i, s]), STATUS[seen] if seen >= 0 else "",
                             FEED[detail["feed"]["state"][o, s]], int(detail["feed"]["age"][o, s])])
        return _csv(head, rows)


def _csv(head, rows):
    buffer = io.StringIO()
    w = csv.writer(buffer, lineterminator="\r\n")
    w.writerow(head)
    w.writerows(rows)
    return "\ufeff" + buffer.getvalue()                  # BOM: Excel then reads station names as UTF-8


def official_test():
    """Archived C7 final-test scores and registered verdicts (Nov-Dec 2025), read from the sealed result files."""
    if not (C7_TEST / "comparisons.csv").is_file():
        return None
    scores = {}
    for model in MODELS:
        for task, metric in (("departures", "mae"), ("arrivals", "mae"), ("status", "macro_f1")):
            with open(C7_TEST / "primary" / model / task / "metrics.csv", encoding="utf-8", newline="") as f:
                values = {int(r["horizon"]): float(r["value"]) for r in csv.DictReader(f) if r["population"] == "full" and r["metric"] == metric}
            scores.setdefault(task, {})[model] = [values[h] for h in (1, 2, 4, 12)]
    verdicts = {}
    with open(C7_TEST / "comparisons.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["arm"] == "research" and r["A"] == "A3" and r["B"] in MODELS:
                verdicts.setdefault(r["task"], {}).setdefault(r["B"], {})[int(r["horizon"])] = r["class"]
    return dict(models=MODELS, scores=scores, verdicts={t: {b: [v.get(h) for h in (1, 2, 4, 12)] for b, v in d.items()} for t, d in verdicts.items()},
                period="1 November to 31 December 2025", source="results/UM-FINAL/c7/test")
