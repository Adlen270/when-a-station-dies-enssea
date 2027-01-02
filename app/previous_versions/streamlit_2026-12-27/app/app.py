"""When a Station Dies — historical-replay application (UM-CLOSEOUT-01).

    streamlit run app/app.py

Reads app/assets/ written by `python -m app.prepare`. Forecasts are CPU outputs of the frozen A3 RASP-Net checkpoints, validated
against the saved C5 development predictions; when they are not installed the application says so and shows observations only.
Historical replay of August 2025 (F4 development month); real-time trip observations are not available.
"""

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"
TZ = "America/New_York"
HMIN = {1: 15, 2: 30, 4: 60, 12: 180}
CLASSES = ("empty", "normal", "full")
# Okabe-Ito colour-blind-safe hues: departures blue, arrivals vermillion; predicted dashed, actual solid (identity never colour-only)
C_DEP, C_ARR = "#0072B2", "#D55E00"
SEQ = np.array([[239, 243, 255], [189, 215, 231], [107, 174, 214], [49, 130, 189], [8, 81, 156]], float)   # one-hue sequential

LIMITATIONS = """
- **Historical replay only** (August 2025 development month, origins every 15 min). Real-time trip observations are not
  available, so this is not an operational forecasting service.
- **Status:** on the official final test, persistence (the current status) beats RASP-Net on macro-F1 at all four horizons, and
  RASP-Net is meaningfully worse than the GRU baseline at 15 minutes under the registered comparison. Treat the status
  probabilities as descriptive, not as an improvement over "the status stays as it is".
- **Flows:** development MAE gains over the GRU baseline were about 2.09–4.07%; on the final test they were 0.37–1.84% and
  statistically inconclusive. Gains over the seasonal profile (B05) and persistence (B02) are large; seasonal drift may
  contribute to the gain over B05 (not demonstrated).
- **Availability gate q is network-wide** (share of available flow bins in the last 4 hours of the whole feed), not station-specific;
  its independent benefit is unverified. The final model has **no graph**: each station is forecast from its own history.
- Station-specific outage forecasting remains unresolved; reported closures are input flags, not a causal outage model.
- 1,200 selected active stations of the NYC Citi Bike core; single seed, reduced capacity, four-epoch budget.
"""


@st.cache_resource(show_spinner=False)          # no pickling copy (low-memory machines)
def load():
    z = np.load(ASSETS / "replay.npz", allow_pickle=False)
    d = {k: z[k] for k in z.files}
    stations = pd.read_csv(ASSETS / "stations.csv")
    info = json.loads((ASSETS / "model_info.json").read_text(encoding="utf-8"))
    return d, stations, info


def seq_colour(v, lo, hi):
    x = np.clip((np.nan_to_num(v, nan=lo) - lo) / max(hi - lo, 1e-9), 0, 1) * (len(SEQ) - 1)
    i = np.minimum(x.astype(int), len(SEQ) - 2)
    f = (x - i)[:, None]
    rgb = SEQ[i] * (1 - f) + SEQ[i + 1] * f
    out = np.c_[rgb, np.full(len(v), 220)]
    out[np.isnan(v)] = [160, 160, 160, 120]                                   # unavailable -> grey, stated in the legend
    return out.astype(int).tolist()


def fmt_ts(sec):
    return pd.Timestamp(int(sec), unit="s", tz="UTC").tz_convert(TZ)


def main():
    st.set_page_config(page_title="When a Station Dies — historical replay", layout="wide")
    st.title("When a Station Dies: Evidence-Driven Multi-Horizon Bike-Sharing Forecasting")
    st.warning("**Historical replay** of August 2025 (development data). Real-time trip observations are not available; "
               "nothing on this page is a live forecast.", icon="⏪")
    if not (ASSETS / "replay.npz").exists():
        st.error("No replay assets. Run `python -m app.prepare --source <DIR>` (see app/README.md).")
        return
    d, S, info = load()
    fc = bool(info.get("forecasts_available"))
    if not fc:
        st.error("**Forecasts unavailable:** the frozen RASP-Net checkpoints (or their validation against the saved development "
                 "predictions) are not installed. Observations and availability indicators only; no substitute predictions are shown.")
    elif not info.get("validation", {}).get("all_passed"):
        st.error("Forecasts installed **without** a passing validation against the saved development predictions (--allow-unvalidated).")

    o_ts = [fmt_ts(s) for s in d["origin_ts"]]
    with st.sidebar:
        st.header("Replay controls")
        oi = st.select_slider("Forecast origin (New York time)", options=list(range(len(o_ts))), value=min(len(o_ts) - 1, 8 * 4 + 32),
                              format_func=lambda i: o_ts[i].strftime("%a %d %b %Y %H:%M"))
        h = st.radio("Horizon", list(HMIN), format_func=lambda x: f"{HMIN[x]} min", horizontal=True, index=0)
        hi = list(HMIN).index(h)
        layers = (["Predicted departures", "Predicted arrivals", "P(empty)", "P(full)"] if fc else []) + \
                 ["Actual departures", "Actual arrivals", "Status at origin"]
        layer = st.selectbox("Map colour", layers)
        names = S.name.astype(str).tolist()
        default = int(S.total_activity.idxmax())
        si = st.selectbox("Station", list(range(len(S))), index=default, format_func=lambda i: f"{names[i]} (#{i})")
        st.caption(f"{len(S):,} station identities · origin {o_ts[oi].strftime('%Y-%m-%d %H:%M %Z')} · "
                   f"target bin ends {HMIN[h]} min later")

    tgt = o_ts[oi] + pd.Timedelta(minutes=HMIN[h])
    # ------------------------------------------------------------------ map
    y_dep = d["y_departures"][oi, hi].astype(float); y_dep[y_dep < 0] = np.nan
    y_arr = d["y_arrivals"][oi, hi].astype(float); y_arr[y_arr < 0] = np.nan
    vals = {"Actual departures": y_dep, "Actual arrivals": y_arr,
            "Status at origin": np.where(d["st_class_now"][oi] >= 0, d["st_class_now"][oi], np.nan).astype(float)}
    if fc:
        vals.update({"Predicted departures": d["pred_departures"][oi, hi].astype(float),
                     "Predicted arrivals": d["pred_arrivals"][oi, hi].astype(float),
                     "P(empty)": d["pred_status"][oi, hi, :, 0].astype(float), "P(full)": d["pred_status"][oi, hi, :, 2].astype(float)})
    v = vals[layer]
    lo, hi_v = (0.0, 1.0) if layer.startswith("P(") else (0.0, 2.0) if layer == "Status at origin" else (0.0, max(1.0, float(np.nanquantile(v, 0.99))))
    M = S.assign(value=v, colour=seq_colour(v, lo, hi_v), label=[("n/a" if np.isnan(x) else f"{x:.2f}") for x in v],
                 radius=np.where(np.arange(len(S)) == si, 90, 45))
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader(f"{layer} — {'target ' + tgt.strftime('%H:%M') if layer != 'Status at origin' else 'at origin'}")
        deck = pdk.Deck(layers=[pdk.Layer("ScatterplotLayer", M, get_position=["longitude", "latitude"], get_fill_color="colour",
                                          get_radius="radius", pickable=True, stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=0.5)],
                        initial_view_state=pdk.ViewState(latitude=float(S.latitude.mean()), longitude=float(S.longitude.mean()), zoom=11.3),
                        tooltip={"text": "{name}\n" + layer + ": {label}"}, map_style=None)
        st.pydeck_chart(deck, height=520)
        unit = "probability" if layer.startswith("P(") else "class 0 empty · 1 normal · 2 full" if layer == "Status at origin" else "trips per 15-min bin"
        st.caption(f"Colour: light → dark = {lo:g} → {hi_v:.2g} ({unit}); grey = not observed/unavailable. Larger dot = selected station.")
    # ------------------------------------------------------------------ station panel
    with c2:
        st.subheader(names[si])
        ind = d
        q = float(ind["net_flow_avail_q"][oi])
        a, b = st.columns(2)
        if fc:
            a.metric("Departures forecast", f"{d['pred_departures'][oi, hi, si]:.2f}",
                     help="Expected trips in the 15-min target bin (Poisson mean)")
            b.metric("Arrivals forecast", f"{d['pred_arrivals'][oi, hi, si]:.2f}")
        a2, b2 = (st.columns(2))
        a2.metric("Actual departures", "n/a" if np.isnan(y_dep[si]) else f"{y_dep[si]:.0f}")
        b2.metric("Actual arrivals", "n/a" if np.isnan(y_arr[si]) else f"{y_arr[si]:.0f}")
        ys = int(d["y_status"][oi, hi, si])
        if fc:
            p = d["pred_status"][oi, hi, si].astype(float)
            bars = pd.DataFrame(dict(status=list(CLASSES), probability=p, actual=[("✓ actual" if ys == k else "") for k in range(3)]))
            ch = alt.Chart(bars).mark_bar(cornerRadiusEnd=4, color="#6B7280").encode(
                x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), title="Predicted probability"),
                y=alt.Y("status:N", sort=list(CLASSES), title=None), tooltip=["status", alt.Tooltip("probability:Q", format=".3f")])
            txt = ch.mark_text(align="left", dx=4, color="#111827").encode(text="actual:N")
            st.altair_chart((ch + txt).properties(height=120), width="stretch")
        st.caption(f"Actual status at target: **{CLASSES[ys] if ys >= 0 else 'not observed'}** · status at origin: "
                   f"**{CLASSES[int(d['st_class_now'][oi, si])] if d['st_class_now'][oi, si] >= 0 else 'unknown'}**")
        st.markdown("**Inputs available at the origin**")
        age = float(d["st_age_min"][oi, si])
        rows = [("Network flow feed, last 4 h (q, network-wide)", f"{q:.0%}", "ok" if q >= 0.99 else "degraded"),
                ("Network flow bin just before origin", "available" if d["net_flow_last"][oi] else "missing", "ok" if d["net_flow_last"][oi] else "missing"),
                ("Station status observed at origin", "yes" if d["st_observed"][oi, si] else "no", "ok" if d["st_observed"][oi, si] else "missing"),
                ("Status report stale", "yes" if d["st_stale"][oi, si] else "no", "warning" if d["st_stale"][oi, si] else "ok"),
                ("Reported closure / partial", "yes" if d["st_closed"][oi, si] else "no", "warning" if d["st_closed"][oi, si] else "ok"),
                ("Minutes since last status report", "n/a" if age < 0 else f"{age:.0f}", "ok")]
        icon = {"ok": "✅", "degraded": "⚠️", "warning": "⚠️", "missing": "⛔"}
        st.table(pd.DataFrame([(n, val, icon[s_] + " " + s_) for n, val, s_ in rows], columns=["Indicator", "Value", "State"]))
    # ------------------------------------------------------------------ traces
    st.subheader(("Actual vs predicted" if fc else "Actual flows (forecasts unavailable)") + f" — {names[si]}, {HMIN[h]}-min horizon, replay window")
    tt = [fmt_ts(s) + pd.Timedelta(minutes=HMIN[h]) for s in d["origin_ts"]]
    rows = []
    for task, col in (("departures", C_DEP), ("arrivals", C_ARR)):
        y = d[f"y_{task}"][:, hi, si].astype(float); y[y < 0] = np.nan
        rows.append(pd.DataFrame(dict(time=tt, value=y, series=f"actual {task}", kind="actual", task=task)))
        if fc:
            rows.append(pd.DataFrame(dict(time=tt, value=d[f"pred_{task}"][:, hi, si].astype(float), series=f"predicted {task}",
                                          kind="predicted", task=task)))
    T = pd.concat(rows)
    T["time"] = T["time"].dt.tz_localize(None)
    base = alt.Chart(T).encode(x=alt.X("time:T", title="Target time (New York)"),
                               y=alt.Y("value:Q", title="Trips per 15-min bin"),
                               color=alt.Color("task:N", scale=alt.Scale(domain=["departures", "arrivals"], range=[C_DEP, C_ARR]), title="Flow"),
                               strokeDash=alt.StrokeDash("kind:N", scale=alt.Scale(domain=["actual", "predicted"] if fc else ["actual"], range=[[1, 0], [5, 3]] if fc else [[1, 0]]), title="Series"),
                               tooltip=[alt.Tooltip("time:T", format="%a %d %b %H:%M"), "series:N", alt.Tooltip("value:Q", format=".2f")])
    rule = alt.Chart(pd.DataFrame(dict(t=[tgt.tz_localize(None)]))).mark_rule(color="#111827", strokeDash=[2, 2]).encode(x="t:T")
    st.altair_chart((base.mark_line(strokeWidth=2) + rule).properties(height=260).interactive(bind_y=False), width="stretch")
    if fc:
        P = pd.DataFrame(dict(time=[t.tz_localize(None) for t in tt], empty=d["pred_status"][:, hi, si, 0].astype(float),
                              full=d["pred_status"][:, hi, si, 2].astype(float))).melt("time", var_name="class", value_name="probability")
        ys_all = d["y_status"][:, hi, si]
        A = pd.DataFrame(dict(time=[t.tz_localize(None) for t in tt], actual=[CLASSES[k] if k >= 0 else "not observed" for k in ys_all]))
        A = A[A.actual.isin(["empty", "full"])].assign(probability=1.02)
        pc = alt.Chart(P).mark_line(strokeWidth=2).encode(x=alt.X("time:T", title="Target time (New York)"),
                                                          y=alt.Y("probability:Q", scale=alt.Scale(domain=[0, 1.05]), title="Predicted probability"),
                                                          color=alt.Color("class:N", scale=alt.Scale(domain=["empty", "full"], range=["#CC79A7", "#009E73"]), title="Status"),
                                                          tooltip=[alt.Tooltip("time:T", format="%a %d %b %H:%M"), "class:N", alt.Tooltip("probability:Q", format=".3f")])
        ac = alt.Chart(A).mark_tick(thickness=2, size=10).encode(x="time:T", y="probability:Q",
                                                                  color=alt.Color("actual:N", scale=alt.Scale(domain=["empty", "full"], range=["#CC79A7", "#009E73"]), legend=None),
                                                                  tooltip=["actual:N"])
        st.altair_chart((pc + ac + rule).properties(height=200).interactive(bind_y=False), width="stretch")
        st.caption("Lines: predicted P(empty) and P(full). Ticks at the top: actual empty / full status at the target instant.")
    # ------------------------------------------------------------------ model information
    with st.expander("Model information", expanded=False):
        st.markdown("**A3 RASP-Net** (reliability-aware seasonal-profile residual network, local core, no graph), one independent "
                    "model per task (departures, arrivals, status), trained on development rows [0, 26208) (fold F4), selected "
                    "on official validation by the pre-registered rule, frozen before the final test.")
        if fc:
            st.dataframe(pd.DataFrame(info["models"])[["task", "n_params", "sha256", "job_key", "cpu_seconds"]], hide_index=True)
            st.markdown("**CPU inference validation** against the saved C5 development predictions "
                        f"(tolerance {json.dumps(info['tolerance'])}):")
            st.dataframe(pd.DataFrame(info["validation"]["rows"]).drop(columns=["reference"], errors="ignore"), hide_index=True)
            if "freeze_manifest" in info:
                st.caption(f"C7 frozen-portfolio checkpoint hashes match: {info['freeze_manifest']['matches']}")
        st.caption(f"Replay window rows {info['window']} · fit end {info['fit_end']} · device {info['device']} · created {info['created_utc']}")
    with st.expander("Known limitations", expanded=True):
        st.markdown(LIMITATIONS)


if __name__ == "__main__":
    main()
