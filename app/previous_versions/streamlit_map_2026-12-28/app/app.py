"""Interactive historical replay of Citi Bike forecasts from the frozen RASP-Net."""

import base64
import html
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
VENDOR = APP / "geo" / "vendor"
ASSETS = APP / "assets"
RESULTS = APP.parent / "results" / "UM-FINAL" / "c7" / "test" / "primary"
BOROUGHS = APP / "geo" / "nyc_boroughs.geojson"
TZ = "America/New_York"
HMIN = (15, 30, 60, 180)
TASKS = ("departures", "arrivals")
CLASSES = ("Empty", "Normal", "Full")
BLUE, ORANGE = "#0072B2", "#C64F19"
TEAL = "#087F73"
GREY = [136, 151, 165, 190]
TEAL_SCALE = np.array([[179, 227, 220], [97, 195, 180], [25, 146, 131], [0, 83, 78]])

FORECAST_LAYERS = {
    "Empty probability": ("empty_prob", "probability"),
    "Full probability": ("full_prob", "probability"),
}
OBSERVED_LAYERS = {
    "Status at forecast time": ("origin_status", "status"),
    "Observation quality": ("quality", "quality"),
}
STATUS_COLORS = [[211, 98, 28, 230], [33, 141, 124, 220], [132, 79, 160, 235]]
QUALITY_LABELS = ("Fresh", "Stale", "Reported closure / partial", "Missing")
QUALITY_COLORS = [[33, 141, 124, 225], [209, 138, 28, 235], [168, 53, 80, 235], GREY]
MAP_KEY = "station_map"
STATION_KEY = "selected_station"
REPLAY_ARRAYS = {
    "origin_ts", "y_departures", "y_arrivals", "y_status", "st_class_now", "st_age_min",
    "net_flow_avail_q", "net_flow_last", "st_observed", "st_closed", "st_stale",
    "pred_departures", "pred_arrivals", "pred_status",
}


@st.cache_resource(show_spinner=False)
def station_map():
    javascript = (VENDOR / "leaflet.js").read_text(encoding="utf-8")
    renderer = (APP / "nyc_map.js").read_text(encoding="utf-8")
    css = (VENDOR / "leaflet.css").read_text(encoding="utf-8") + (APP / "map_replay.css").read_text(encoding="utf-8") + """
      .nyc-leaflet {
        height: 516px; width: 100%; overflow: hidden; border-radius: 12px;
        outline: 1px solid #d5e5e3; outline-offset: -1px; background: #dcecf5;
      }
      .nyc-borough-label {
        color: #345966; font: 650 11px/24px sans-serif; letter-spacing: 0.09em;
        text-align: center; white-space: nowrap; text-shadow: 0 1px #e9f4eb;
      }
      .nyc-fit-control button {
        background: white; border: 0; color: #183746; padding: 7px 10px;
        font: 600 12px sans-serif; cursor: pointer;
      }
      .leaflet-interactive { cursor: pointer; }
      .leaflet-tile-pane { filter: saturate(.72) brightness(1.02); }
      @media(max-width: 640px) { .nyc-leaflet { height: 450px; } }
    """
    return st.components.v2.component(
        "citi_bike_leaflet_map",
        html="""<div class="nyc-leaflet" role="region" aria-label="New York City station map"></div>
        <section class="nyc-replay" aria-label="Map replay controls" hidden>
          <div class="nyc-replay-top">
            <div class="nyc-modes" role="group" aria-label="Map values">
              <button type="button" data-mode="forecast">Forecast</button>
              <button type="button" data-mode="actual">Actual</button>
              <button type="button" data-mode="error">Error</button>
            </div>
            <strong class="nyc-time"></strong>
          </div>
          <canvas class="nyc-sparkline" role="img" aria-label="Network trip totals during the selected day; teal is forecast and charcoal is actual"></canvas>
          <div class="nyc-replay-bottom">
            <button type="button" class="nyc-play">Play</button>
            <input type="range" class="nyc-slider" min="0" step="1" aria-label="Forecast issue time">
            <select class="nyc-speed" aria-label="Playback speed">
              <option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option>
            </select>
          </div>
          <div class="nyc-legend"></div>
          <div class="nyc-station-reading" aria-live="off"></div>
        </section>""",
        css=css,
        js="if (!window.L) {\n" + javascript + "\n}\n" + renderer,
    )


def mapped_replay(archive, modified):
    """Extract the small set of arrays once and let the OS page in only the slices the UI reads."""
    directory = archive.parent / f".replay-{modified}-{archive.stat().st_size}"
    directory.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        names = REPLAY_ARRAYS.intersection(Path(name).stem for name in source.namelist())
        result = {}
        for name in sorted(names):
            member = source.getinfo(f"{name}.npy")
            path = directory / member.filename
            if not path.is_file() or path.stat().st_size != member.file_size:
                with tempfile.TemporaryDirectory(dir=directory) as temporary:
                    scratch = Path(temporary) / member.filename
                    with source.open(member) as incoming, scratch.open("wb") as outgoing:
                        shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
                    try:
                        scratch.replace(path)
                    except PermissionError:
                        if not path.is_file() or path.stat().st_size != member.file_size:
                            raise
            result[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    return result


@st.cache_resource(show_spinner=False)
def load_assets(assets, stamps):
    """Modification times in the cache key allow an installed bundle to replace older assets."""
    data = mapped_replay(assets / "replay.npz", stamps[0])
    required = REPLAY_ARRAYS.difference({"pred_departures", "pred_arrivals", "pred_status"})
    if not required.issubset(data):
        raise ValueError("The replay archive is missing required observations.")
    stations = pd.read_csv(assets / "stations.csv").sort_values("node_index").reset_index(drop=True)
    info = json.loads((assets / "model_info.json").read_text(encoding="utf-8"))
    ids = stations["node_index"].to_numpy()
    if not np.array_equal(ids, np.arange(len(stations))) or data["y_departures"].shape[-1] != len(stations):
        raise ValueError("Station IDs do not align with the forecast arrays.")
    bounds = stations[["latitude", "longitude"]].to_numpy()
    if not np.isfinite(bounds).all() or not np.logical_and(abs(bounds[:, 0]) <= 90, abs(bounds[:, 1]) <= 180).all():
        raise ValueError("Invalid station coordinates in the replay bundle.")
    forecasts = {"pred_departures", "pred_arrivals", "pred_status"}
    if info.get("forecasts_available") and not forecasts.issubset(data):
        raise ValueError("The forecast arrays listed in the replay metadata are missing.")
    return data, stations, info


@st.cache_data(show_spinner=False)
def borough_geography():
    return json.loads(BOROUGHS.read_text(encoding="utf-8")) if BOROUGHS.exists() else None


@st.cache_data(show_spinner=False)
def official_metrics():
    rows = []
    for model, label in (("A3", "RASP-Net"), ("B09", "GRU"), ("B02", "Persistence"), ("B05", "Seasonal profile")):
        for task in (*TASKS, "status"):
            path = RESULTS / model / task / "metrics.csv"
            if path.exists():
                table = pd.read_csv(path)
                rows.append(table.loc[table.population.eq("full"), ["task", "horizon", "metric", "value"]].assign(model=label))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def rounded(values):
    """Whole-number display, using the same nearest-integer rule as the rounding analysis."""
    return np.floor(np.asarray(values, dtype=np.float64) + 0.5)


def valid_counts(values):
    return np.where(np.asarray(values) >= 0, values, np.nan).astype(float)


def status_name(value):
    return CLASSES[int(value)] if np.isfinite(value) and 0 <= value < len(CLASSES) else "Unavailable"


def count_label(value, approximate=False):
    if not np.isfinite(value):
        return "Unavailable"
    count = f"{rounded(value).item():,.0f}"
    return f"≈ {count}" if approximate else count


def time_label(value):
    return value.strftime("%a %d %b · %H:%M %Z")


def sync_map_selection(count, choices, time_key):
    state = st.session_state.get(MAP_KEY)
    event = state.get("snapshot") if isinstance(state, dict) else getattr(state, "snapshot", None)
    if not isinstance(event, dict):
        return
    node = event.get("station")
    origin = event.get("origin")
    if type(node) is int and 0 <= node < count:
        st.session_state[STATION_KEY] = node
    if type(origin) is int and origin in choices:
        st.session_state[time_key] = origin


def flow_replay(data, task, horizon, forecasts, choices, origin, origin_times):
    actual = valid_counts(data[f"y_{task}"][choices, horizon, :])
    predicted = data[f"pred_{task}"][choices, horizon, :].astype(float) if forecasts else None
    comparable = np.concatenate((actual.ravel(), predicted.ravel())) if forecasts else actual.ravel()

    def scale(values):
        finite = values[np.isfinite(values)]
        return max(1, int(np.ceil(np.quantile(finite, .95)))) if finite.size else 1

    def encode(values):
        return base64.b64encode(values.astype("<f4").tobytes()).decode("ascii")

    def totals(values):
        return [float(np.nansum(row)) if np.isfinite(row).any() else None for row in values]

    delta = pd.Timedelta(minutes=HMIN[horizon])
    return {
        "key": f"{choices[0]}:{horizon}:{task}:{forecasts}",
        "frame": choices.index(origin), "origins": choices,
        "times": [origin_times[i].strftime("%H:%M") for i in choices],
        "targets": [(origin_times[i] + delta).strftime("%d %b %H:%M %Z") for i in choices],
        "actual": encode(actual), "prediction": encode(predicted) if forecasts else None,
        "actualSum": totals(actual), "predictionSum": totals(predicted) if forecasts else None,
        "countMax": scale(comparable), "errorMax": scale(np.abs(predicted - actual)) if forecasts else 1,
    }


def station_quality(data, origin):
    return np.select(
        [data["st_closed"][origin], ~data["st_observed"][origin], data["st_stale"][origin]],
        [2, 3, 1], default=0,
    )


def snapshot(data, stations, origin, horizon, forecasts):
    frame = stations[["node_index", "name", "latitude", "longitude"]].copy()
    for task in TASKS:
        frame[f"y_{task}"] = valid_counts(data[f"y_{task}"][origin, horizon])
        if forecasts:
            frame[f"pred_{task}"] = data[f"pred_{task}"][origin, horizon].astype(float)
    frame["origin_status"] = valid_counts(data["st_class_now"][origin])
    frame["quality"] = station_quality(data, origin)
    frame["age_min"] = valid_counts(data["st_age_min"][origin])
    if forecasts:
        frame["empty_prob"], frame["full_prob"] = data["pred_status"][origin, horizon, :, [0, 2]].astype(float)
    return frame


def marker_style(frame, layer, kind, forecast_count):
    values = frame[layer].to_numpy(dtype=float)
    if kind in ("status", "quality"):
        colors = STATUS_COLORS if kind == "status" else QUALITY_COLORS
        labels = CLASSES if kind == "status" else QUALITY_LABELS
        pairs = [(colors[int(x)], labels[int(x)]) if np.isfinite(x) else (GREY, "Unavailable") for x in values]
        legends = list(zip(labels, colors))
        if kind == "status":
            legends.append(("Unavailable", GREY))
        return [x[0] for x in pairs], [x[1] for x in pairs], legends

    finite = values[np.isfinite(values)]
    maximum = 1.0 if kind == "probability" else max(1.0, float(np.ceil(np.quantile(finite, .95)))) if finite.size else 1.0
    scaled = np.clip(np.nan_to_num(values, nan=0) / maximum, 0, 1) * (len(TEAL_SCALE) - 1)
    left = np.minimum(scaled.astype(int), len(TEAL_SCALE) - 2)
    fraction = (scaled - left)[:, None]
    rgb = TEAL_SCALE[left] * (1 - fraction) + TEAL_SCALE[left + 1] * fraction
    colors = np.c_[rgb, np.full(len(values), 230)].astype(int)
    colors[~np.isfinite(values)] = GREY
    if kind == "probability":
        labels = [f"{x:.1%}" if np.isfinite(x) else "Unavailable" for x in values]
        scale_labels = ("0%", "50%", "100%")
    else:
        labels = [count_label(x, forecast_count) for x in values]
        scale_labels = ("0 trips", f"{maximum / 2:g}", f"{maximum:g}+ trips")
    legends = list(zip(scale_labels, (TEAL_SCALE[0], TEAL_SCALE[2], TEAL_SCALE[-1])))
    if not finite.size or len(finite) != len(values):
        legends.append(("Unavailable", GREY))
    return colors.tolist(), labels, legends


def legend_html(legend):
    items = []
    for label, color in legend:
        r, g, b = color[:3]
        items.append(f'<span><i style="background:rgb({r},{g},{b})"></i>{html.escape(label)}</span>')
    return '<div class="map-legend">' + "".join(items) + "</div>"


def map_data(frame, node, layer_label, layer, kind, streets):
    colors, labels, legend = marker_style(frame, layer, kind, layer.startswith("pred_"))
    points = frame[["node_index", "name", "latitude", "longitude"]].assign(color=colors, value=labels)
    return {
        "stations": points.to_dict("records"), "selected": int(node), "layerLabel": layer_label, "streets": streets,
        "boroughs": borough_geography(),
        "boroughLabels": [
            ["MANHATTAN", 40.784, -73.974], ["BRONX", 40.849, -73.870], ["QUEENS", 40.732, -73.840],
            ["BROOKLYN", 40.645, -73.946], ["STATEN ISLAND", 40.580, -74.146],
        ],
    }, legend


def network_totals(frame, forecasts):
    count = len(frame)
    quality = frame.quality.to_numpy()
    with st.container(key="network_summary"):
        cards = st.columns(4)
    cards[0].metric("Stations on the map", f"{count:,}", help="Every station in the replay cohort")
    for index, task in enumerate(TASKS, 1):
        obs = frame[f"y_{task}"]
        pred = frame[f"pred_{task}"] if forecasts else None
        if pred is not None:
            total = pred.sum(min_count=1)
            cards[index].metric(f"Expected {task}", count_label(total, approximate=True),
                                help="Sum of the unrounded expected trips across the network for one 15-minute bin.")
        else:
            cards[index].metric(f"Observed {task}", count_label(obs.sum(min_count=1)))
    cards[3].metric("Status reports flagged", f"{np.count_nonzero(quality):,}",
                    help="Stations with a stale or missing status report, or a reported closure or partial closure at the origin.")


def station_panel(data, frame, node, origin, horizon, issued, target, forecasts):
    row = frame.iloc[node]
    with st.container(border=True):
        st.markdown(f"### {row['name']}")
        st.caption(f"Forecast at {issued:%H:%M} · target bin ends {target:%H:%M %Z}")
        for task in TASKS:
            observed = row[f"y_{task}"]
            explanation = f"Observed {count_label(observed).lower()}" if forecasts else "Recorded trips in target bin"
            prediction = row[f"pred_{task}"] if forecasts else observed
            st.metric(task.capitalize(), count_label(prediction, approximate=forecasts),
                      delta=explanation, delta_color="off", delta_arrow="off",
                      help=f"Unrounded expected count: {prediction:.2f} trips" if forecasts else None)
        st.markdown("**Station status**")
        current = status_name(row["origin_status"])
        actual = status_name(data["y_status"][origin, horizon, node])
        st.caption(f"At forecast time: **{current}** · observed at target: **{actual}**")
        if forecasts:
            probabilities = data["pred_status"][origin, horizon, node].astype(float)
            st.caption("Model probabilities · " + " · ".join(f"**{name}** {prob:.1%}" for name, prob in zip(CLASSES, probabilities)))
        st.divider()
        age = row["age_min"]
        age_label = f"{age:,.0f} min old" if np.isfinite(age) else "age unavailable"
        quality = QUALITY_LABELS[int(row.quality)]
        st.markdown(f"**Status feed:** {quality} · {age_label}")
        q = float(data["net_flow_avail_q"][origin])
        st.caption(f"Network trip feed: **{q:.0%}** of the preceding four hours available.")


def export_snapshot(frame, origin, target, forecasts):
    columns = frame[["node_index", "name", "latitude", "longitude", "y_departures", "y_arrivals"]].copy()
    columns["origin_nyc"] = origin.isoformat()
    columns["target_bin_end_nyc"] = target.isoformat()
    columns["status_at_origin"] = frame.origin_status.map(status_name)
    columns["observation_quality"] = frame.quality.map(dict(enumerate(QUALITY_LABELS)))
    if forecasts:
        for task in TASKS:
            columns[f"expected_{task}"] = frame[f"pred_{task}"]
            columns[f"rounded_{task}"] = pd.array(rounded(frame[f"pred_{task}"]), dtype="Int64")
        columns[["p_empty", "p_full"]] = frame[["empty_prob", "full_prob"]]
    return columns.to_csv(index=False).encode("utf-8")


def map_page(data, stations, origin, horizon, issued, target, forecasts, choices, origin_times, time_key):
    frame = snapshot(data, stations, origin, horizon, forecasts)
    network_totals(frame, forecasts)
    left, right = st.columns([3.1, 1.25], gap="medium")
    flow_layers = {task.capitalize(): (f"{'pred' if forecasts else 'y'}_{task}", "trips") for task in TASKS}
    layer_options = {**flow_layers, **(FORECAST_LAYERS if forecasts else {}), **OBSERVED_LAYERS}
    with left:
        with st.container(key="map_filters"):
            left_filter, right_filter = st.columns([3.0, 2.0])
        layer_label = left_filter.selectbox("Color stations by", tuple(layer_options), key="map_metric")
        streets = right_filter.selectbox("Basemap", ("NYC streets", "Borough outlines"), key="basemap") == "NYC streets"
        layer, kind = layer_options[layer_label]
        payload, legend = map_data(frame, st.session_state[STATION_KEY], layer_label, layer, kind, streets)
        if kind == "trips":
            payload["replay"] = flow_replay(data, layer.split("_", 1)[1], horizon, forecasts, choices, origin, origin_times)
        station_map()(key=MAP_KEY, data=payload,
                      on_snapshot_change=lambda: sync_map_selection(len(stations), choices, time_key))
        if kind == "trips":
            st.caption("Click a station or pause playback to sync the side panel and CSV to that frame.")
        else:
            st.html(legend_html(legend))
        st.caption("Select a dot to inspect a station. Use +/− to zoom, drag to pan, or choose Fit all stations.")
    with right:
        station_panel(data, frame, st.session_state[STATION_KEY], origin, horizon, issued, target, forecasts)
    if kind in ("trips", "probability"):
        ranked = frame.loc[np.isfinite(frame[layer]), ["name", layer]].nlargest(12, layer)
        if kind == "trips":
            ranked[layer] = ranked[layer].map(lambda value: count_label(value, layer.startswith("pred_")))
        else:
            ranked[layer] = ranked[layer].map(lambda value: f"{value:.1%}")
        if not ranked.empty:
            with st.expander(f"Top stations by {layer_label.lower()}"):
                st.dataframe(ranked.rename(columns={"name": "Station", layer: layer_label}), hide_index=True,
                             width="stretch")
                if kind == "probability":
                    st.caption("These rankings use model probabilities. On C7, persistence scored higher on status macro-F1 at every horizon.")
    st.download_button("Download this network snapshot", data=export_snapshot(frame, issued, target, forecasts),
                       file_name=f"citi-bike-{issued:%Y%m%d-%H%M}-h{HMIN[horizon]}.csv", mime="text/csv")


def flow_chart(time, y, pred, task, target, whole_counts):
    series = [pd.DataFrame({"time": time, "trips": y, "series": "Observed"})]
    if pred is not None:
        series.append(pd.DataFrame({"time": time, "trips": pred, "series": "Rounded forecast" if whole_counts else "Expected forecast"}))
    df = pd.concat(series, ignore_index=True)
    labels = [part.series.iloc[0] for part in series]
    base = alt.Chart(df).mark_line(interpolate="step-after", strokeWidth=2.1, clip=True).encode(
        x=alt.X("time:T", title="Target bin end (New York time)"),
        y=alt.Y("trips:Q", title="Trips in 15 minutes", scale=alt.Scale(zero=True)),
        color=alt.Color("series:N", title=None, scale=alt.Scale(domain=labels, range=[BLUE, ORANGE][:len(labels)])),
        strokeDash=alt.StrokeDash("series:N", legend=None,
                                  scale=alt.Scale(domain=labels, range=[[1, 0], [5, 3]][:len(labels)])),
        tooltip=[alt.Tooltip("time:T", title="Bin end", format="%a %d %b %H:%M"), alt.Tooltip("series:N", title="Series"),
                 alt.Tooltip("trips:Q", format=".2f" if pred is not None and not whole_counts else ".0f")],
    )
    cursor = alt.Chart(pd.DataFrame({"target": [target]})).mark_rule(color="#6b8090", strokeDash=[2, 4]).encode(x="target:T")
    return (base + cursor).properties(title=task.capitalize(), height=255).interactive(bind_y=False)


def station_page(data, stations, node, horizon, origin_times, issued, target, forecasts):
    st.subheader(stations.iloc[node]["name"])
    target_times = (origin_times + pd.Timedelta(minutes=HMIN[horizon])).tz_localize(None)
    cols = st.columns(2)
    span = cols[0].segmented_control("Chart window", ["Selected day", "Replay week"], default="Selected day", required=True)
    whole = cols[1].segmented_control("Counts", ["Whole trips", "Expected values"], default="Whole trips",
                                       required=True, disabled=not forecasts) == "Whole trips"
    selector = np.asarray(target_times.normalize() == target.tz_localize(None).normalize())
    if span == "Replay week":
        selector[:] = True
    time = target_times[selector]
    if not len(time):
        st.info("Choose a different forecast time or chart window.")
        return
    for task in TASKS:
        y = valid_counts(data[f"y_{task}"][:, horizon, node])[selector]
        predicted = data[f"pred_{task}"][:, horizon, node].astype(float)[selector] if forecasts else None
        shown = rounded(predicted) if whole and forecasts else predicted
        st.altair_chart(flow_chart(time, y, shown, task, target.tz_localize(None), whole), width="stretch")
        if forecasts:
            valid = np.isfinite(y) & np.isfinite(predicted)
            if valid.any():
                raw_mae = np.mean(np.abs(predicted[valid] - y[valid]))
                round_mae = np.mean(np.abs(rounded(predicted[valid]) - y[valid]))
                st.caption(f"{valid.sum():,} valid bins · expected-count MAE {raw_mae:.2f} · whole-count MAE {round_mae:.2f}")
    if forecasts:
        status = data["pred_status"][:, horizon, node, :].astype(float)[selector]
        status_df = pd.DataFrame({"time": time, "Empty": status[:, 0], "Full": status[:, 2]}).melt(
            id_vars="time", var_name="state", value_name="probability"
        )
        observed = data["y_status"][:, horizon, node][selector]
        events = pd.DataFrame({"time": time[np.isin(observed, (0, 2))],
                               "state": [CLASSES[int(y)] for y in observed if y in (0, 2)]})
        color = alt.Color("state:N", title="Status", scale=alt.Scale(domain=["Empty", "Full"], range=[ORANGE, "#7D489A"]))
        lines = alt.Chart(status_df).mark_line(strokeWidth=2).encode(
            x=alt.X("time:T", title="Target time (New York)"),
            y=alt.Y("probability:Q", scale=alt.Scale(domain=[0, 1.03]), axis=alt.Axis(format="%"), title="Predicted probability"),
            color=color, tooltip=[alt.Tooltip("time:T", format="%a %d %b %H:%M"), "state:N", alt.Tooltip("probability:Q", format=".1%")],
        )
        ticks = alt.Chart(events.assign(probability=1.02)).mark_tick(size=10).encode(
            x="time:T", y="probability:Q", color=color, tooltip=["time:T", "state:N"],
        )
        st.altair_chart((lines + ticks).properties(title="Empty and full probabilities", height=175), width="stretch")
        st.caption("Ticks mark observed empty or full states. The official test favored persistence on status macro-F1.")
    st.caption(f"Selected forecast issued at {time_label(issued)}. Dashed vertical lines mark its target time.")


def evidence_page(info):
    st.subheader("What the model achieved")
    st.caption("Official C7 test · November–December 2025 · archived, unrounded results")
    metrics = official_metrics()
    if not metrics.empty:
        task = st.segmented_control("Task", ["departures", "arrivals", "status"], default="departures",
                                    format_func=str.capitalize, required=True)
        selected = "macro_f1" if task == "status" else st.segmented_control("Metric", ["mae", "rmse"], default="mae",
                                                                            format_func=str.upper, required=True)
        frame = metrics.loc[(metrics.task == task) & (metrics.metric == selected)].copy()
        frame["minutes"] = frame.horizon * 15
        chart = alt.Chart(frame).mark_line(point=True, strokeWidth=2.4).encode(
            x=alt.X("minutes:O", sort=list(HMIN), title="Forecast horizon (minutes)"),
            y=alt.Y("value:Q", scale=alt.Scale(zero=False), title="Macro-F1" if task == "status" else selected.upper()),
            color=alt.Color("model:N", title=None, scale=alt.Scale(
                domain=["RASP-Net", "GRU", "Persistence", "Seasonal profile"], range=[TEAL, BLUE, ORANGE, "#7A5FA7"]
            )),
            tooltip=["model:N", alt.Tooltip("minutes:O", title="Horizon (min)"), alt.Tooltip("value:Q", format=".4f")],
        )
        st.altair_chart(chart.properties(height=260), width="stretch")
        tabular = frame.pivot(index="minutes", columns="model", values="value").reindex(HMIN).reset_index()
        st.dataframe(tabular.rename(columns={"minutes": "Horizon (min)"}).round(4), hide_index=True, width="stretch")
    else:
        st.info("Official test tables are unavailable in this checkout.")
    st.markdown("""
- **Flow forecasting.** RASP-Net beat persistence and the seasonal profile at every test horizon. Its smaller gains over GRU were statistically inconclusive.
- **Station status.** Persistence achieved higher test macro-F1 at all four horizons.
- **Spatial information.** The tested graph branches did not establish an overall advantage over matched controls. The selected RASP-Net uses a local station model.
- **Reliability.** The availability gate measures gaps in the network-wide trip feed. The supplementary study found a departure benefit under simulated six-hour gaps.
- **Rounding.** On a post-test CPU replay, rounding reduced MAE by roughly 11–12% and increased RMSE by roughly 3–4%. Daily totals in the dashboard sum the unrounded expectations.
""")
    with st.expander("Replay provenance and limitations"):
        st.write("The interactive map replays the first seven days of August 2025 from the F4 development period. The official November–December test is represented by the archived results above.")
        st.write("RASP-Net forecasts one 15-minute bin at each lead time using local history, seasonal profiles and station identity. Station-status scores are exploratory for operational use. The replay does not provide live alerts or identify the cause of a closure.")
        validation = info.get("validation", {})
        if validation.get("rows"):
            st.dataframe(pd.DataFrame(validation["rows"])[["task", "cells", "within_tolerance_fraction", "passed"]],
                         hide_index=True, width="stretch")
        st.caption("Forecast assets were generated on CPU from the frozen F4 checkpoints. The data cover the selected Citi Bike station cohort.")


def main():
    st.set_page_config(page_title="When a Station Dies · Citi Bike", layout="wide", initial_sidebar_state="collapsed")
    st.html((APP / "dashboard.css").read_text(encoding="utf-8"))
    st.html("""
    <header class="dashboard-hero">
        <div class="hero-copy">
            <p class="hero-kicker">CITI BIKE FORECAST EXPLORER</p>
            <h1>When a Station Dies</h1>
            <p class="hero-description">Explore trips, station status and data quality across New York City.</p>
        </div>
        <div class="hero-context">Historical replay · August 2025</div>
    </header>
    """)
    files = [ASSETS / name for name in ("replay.npz", "stations.csv", "model_info.json")]
    if not all(file.is_file() for file in files):
        st.error("Replay assets are missing. Install the verified replay bundle with the instructions in app/README.md.")
        return
    try:
        data, stations, info = load_assets(ASSETS, tuple(file.stat().st_mtime_ns for file in files))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        st.error(f"The replay could not be loaded: {exc}")
        return
    forecasts = bool(info.get("forecasts_available"))
    if not forecasts:
        st.warning("Forecast assets are unavailable. Showing observed trips and station reports.")
    elif not info.get("validation", {}).get("all_passed"):
        st.warning("These replay forecasts were installed without a passing CPU validation.")
    origin_times = pd.to_datetime(data["origin_ts"], unit="s", utc=True).tz_convert(TZ)
    page = st.segmented_control("Dashboard view", ["Network map", "Station trends", "Model evidence"],
                                default="Network map", required=True, label_visibility="collapsed", key="dashboard_view")
    # Keep shared controls live on every page so station, time and horizon carry across views.
    with st.container(key="replay_controls"):
        day_col, time_col, horizon_col, station_col = st.columns([1.15, 1.0, 1.05, 1.8], gap="medium")
    dates = list(dict.fromkeys(origin_times.date))
    default_date = origin_times[min(64, len(origin_times) - 1)].date()
    date = day_col.selectbox("Replay date", dates, index=dates.index(default_date), format_func=lambda value: value.strftime("%a %d %b"))
    choices = np.flatnonzero(origin_times.date == date).tolist()
    noon = min(range(len(choices)), key=lambda index: abs(origin_times[choices[index]].hour * 60 + origin_times[choices[index]].minute - 720))
    time_key = f"origin_{date.isoformat()}"
    origin = time_col.selectbox("Forecast time (NYC)", choices, index=noon, format_func=lambda index: origin_times[index].strftime("%H:%M"),
                                key=time_key)
    minutes = horizon_col.selectbox("Forecast horizon", HMIN, index=HMIN.index(60), format_func=lambda value: f"{value} min")
    if STATION_KEY not in st.session_state:
        st.session_state[STATION_KEY] = int(stations["total_activity"].idxmax())
    node = station_col.selectbox("Find a station", stations.node_index.tolist(), key=STATION_KEY,
                                 format_func=lambda index: stations.iloc[index]["name"])
    horizon = HMIN.index(minutes)
    issued = origin_times[origin]
    target = issued + pd.Timedelta(minutes=minutes)
    if page == "Network map":
        start = target - pd.Timedelta(minutes=15)
        start_label = start.strftime("%H:%M" if start.date() == target.date() else "%d %b %H:%M")
        st.caption(f"Target bin · {target:%a %d %b} · {start_label}–{target:%H:%M %Z}")
        map_page(data, stations, origin, horizon, issued, target, forecasts, choices, origin_times, time_key)
    elif page == "Station trends":
        station_page(data, stations, node, horizon, origin_times, issued, target, forecasts)
    else:
        evidence_page(info)


if __name__ == "__main__":
    main()
