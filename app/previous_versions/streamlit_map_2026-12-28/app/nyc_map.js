const instances = new WeakMap();

function createMap(element, data) {
  const L = window.L;
  const bounds = L.latLngBounds(data.stations.map(station => [station.latitude, station.longitude]));
  const map = L.map(element, {
    minZoom: 8,
    maxZoom: 18,
    preferCanvas: true,
    scrollWheelZoom: false,
    attributionControl: true,
  });
  map.fitBounds(bounds, { padding: [26, 26], maxZoom: 12 });
  map.createPane("shoreline");
  map.getPane("shoreline").style.zIndex = 180;
  map.getPane("shoreline").style.pointerEvents = "none";
  L.geoJSON(data.boroughs, {
    pane: "shoreline",
    interactive: false,
    style: { fillColor: "#e1eee3", fillOpacity: 1, color: "#86aeb0", weight: 1.1 },
  }).addTo(map);
  const labels = L.layerGroup();
  for (const [name, latitude, longitude] of data.boroughLabels) {
    const text = document.createElement("span");
    text.textContent = name;
    L.marker([latitude, longitude], {
      icon: L.divIcon({ html: text, className: "nyc-borough-label", iconSize: [128, 24] }),
      interactive: false,
      keyboard: false,
    }).addTo(labels);
  }
  const streets = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap contributors</a>',
    maxZoom: 18,
    updateWhenIdle: true,
    keepBuffer: 1,
    referrerPolicy: "strict-origin-when-cross-origin",
  });
  streets.on("tileerror", () => labels.addTo(map));
  streets.on("tileload", () => map.removeLayer(labels));
  map.attributionControl.setPrefix('<a href="https://leafletjs.com" target="_blank" rel="noopener">Leaflet</a>');
  map.attributionControl.addAttribution("NYC Department of City Planning");
  const FitControl = L.Control.extend({
    onAdd() {
      const container = L.DomUtil.create("div", "leaflet-bar nyc-fit-control");
      const button = L.DomUtil.create("button", "", container);
      button.type = "button";
      button.textContent = "Fit all stations";
      L.DomEvent.disableClickPropagation(container);
      button.onclick = () => map.fitBounds(bounds, { padding: [26, 26], maxZoom: 12 });
      return container;
    },
  });
  new FitControl({ position: "topright" }).addTo(map);
  return { map, streets, labels, markers: L.layerGroup().addTo(map), renderer: L.canvas({ padding: 0.2 }) };
}

function tooltipContent(station, layerLabel) {
  const label = document.createElement("div");
  const title = document.createElement("strong");
  title.textContent = station.name;
  label.append(title, document.createElement("br"), document.createTextNode(layerLabel + ": " + station.value));
  return label;
}

function decodeFrames(encoded) {
  if (!encoded) return null;
  const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
  return new Float32Array(bytes.buffer);
}

function blend(a, b, ratio) {
  return "rgb(" + a.map((v, i) => Math.round(v + ratio * (b[i] - v))).join(",") + ")";
}

const number = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
function formatValue(value) {
  return Number.isFinite(value) ? number.format(value) : "Unavailable";
}

function drawTimeline(canvas, replay, frame) {
  const width = Math.max(1, canvas.clientWidth);
  const height = canvas.clientHeight || 44;
  const pixelRatio = window.devicePixelRatio || 1;
  canvas.width = width * pixelRatio;
  canvas.height = height * pixelRatio;
  const ctx = canvas.getContext("2d");
  ctx.scale(pixelRatio, pixelRatio);
  const x = i => 5 + i * (width - 10) / Math.max(1, replay.origins.length - 1);
  const maximum = Math.max(1, ...replay.actualSum, ...(replay.predictionSum || []));
  for (const [series, color] of [[replay.actualSum, "#263847"], [replay.predictionSum, "#008478"]]) {
    if (!series) continue;
    ctx.beginPath();
    let continuing = false;
    series.forEach((value, i) => {
      if (value === null) {
        continuing = false;
        return;
      }
      const y = height - 4 - value / maximum * (height - 9);
      if (continuing) ctx.lineTo(x(i), y);
      else ctx.moveTo(x(i), y);
      continuing = true;
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.7;
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(x(frame), 0);
  ctx.lineTo(x(frame), height);
  ctx.strokeStyle = "#99470e";
  ctx.lineWidth = 1.5;
  ctx.stroke();
}

export default function ({ parentElement, data, setTriggerValue }) {
  const element = parentElement.querySelector(".nyc-leaflet");
  if (!element || !data?.stations?.length) return;
  let state = instances.get(element);
  if (!state) {
    state = createMap(element, data);
    instances.set(element, state);
  }
  const { map, streets, labels, markers, renderer } = state;
  const L = window.L;
  const ui = parentElement.querySelector(".nyc-replay");
  const replay = data.replay;
  const query = selector => ui.querySelector(selector);
  const play = query(".nyc-play");
  const slider = query(".nyc-slider");
  const speed = query(".nyc-speed");
  const chart = query(".nyc-sparkline");
  function stop() {
    clearInterval(state.timer);
    state.timer = null;
    play.textContent = "Play";
  }
  stop();
  if (data.streets && !map.hasLayer(streets)) {
    map.removeLayer(labels);
    streets.addTo(map);
  } else if (!data.streets) {
    map.removeLayer(streets);
    labels.addTo(map);
  }
  function commit(station = null) {
    setTriggerValue("snapshot", {station, origin: replay ? replay.origins[state.frame] : null});
  }
  state.commit = commit;
  if (!state.dots) {
    state.dots = data.stations.map(station => L.circleMarker([station.latitude, station.longitude], {
      renderer, radius: 4.0, color: "#ffffff", weight: 0.65, opacity: 0.85,
    }).on("click", () => {
      if (state.timer) state.stop();
      state.commit(station.node_index);
    }).bindTooltip(document.createElement("div"), { direction: "top", offset: [0, -5] }).addTo(markers));
    state.ring = L.circleMarker([0, 0], {
      renderer, radius: 10, color: "#142f3b", weight: 2.5, fill: false, interactive: false,
    }).addTo(markers);
  }
  state.stop = stop;
  const selected = data.stations[data.selected];
  state.ring.setLatLng([selected.latitude, selected.longitude]).bringToFront();
  ui.hidden = !replay;
  if (!replay) {
    data.stations.forEach((station, i) => {
      const color = station.color;
      state.dots[i].setRadius(4).setStyle({
        fillColor: "rgb(" + color.slice(0, 3).join(",") + ")", fillOpacity: color[3] / 255,
      }).setTooltipContent(tooltipContent(station, data.layerLabel));
    });
    return;
  }
  if (state.replayKey !== replay.key) {
    state.replayKey = replay.key;
    state.actual = decodeFrames(replay.actual);
    state.prediction = decodeFrames(replay.prediction);
  }
  state.frame = replay.frame;
  state.mode = state.prediction ? (state.mode || "forecast") : "actual";
  slider.max = replay.origins.length - 1;

  const modes = [...ui.querySelectorAll("[data-mode]")];
  function render() {
    const frame = state.frame;
    const mode = state.mode;
    const offset = frame * data.stations.length;
    const error = mode === "error";
    const ceiling = error ? replay.errorMax : replay.countMax;
    modes.forEach(button => {
      button.disabled = !state.prediction && button.dataset.mode !== "actual";
      button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
    });
    slider.value = frame;
    slider.setAttribute("aria-valuetext", replay.times[frame] + " New York time");
    query(".nyc-time").textContent = "Issued " + replay.times[frame] + " · Target " + replay.targets[frame];
    query(".nyc-legend").textContent = error
      ? "Blue: underestimated · Orange: overestimated · Scale ±" + ceiling + " trips · Gray: unavailable"
      : "Larger and darker: more trips · Scale 0–" + ceiling + "+ trips · Gray: unavailable";
    data.stations.forEach((station, i) => {
      const observed = state.actual[offset + i];
      const forecast = state.prediction?.[offset + i];
      const value = error ? forecast - observed : mode === "forecast" ? forecast : observed;
      const valid = Number.isFinite(value);
      const ratio = valid ? Math.min(1, Math.abs(value) / ceiling) : 0;
      let fill = "#8897a5";
      if (valid) {
        fill = error
          ? blend([220, 226, 229], value < 0 ? [32, 103, 167] : [192, 76, 23], ratio)
          : blend([179, 227, 220], [0, 83, 78], ratio);
      }
      const marker = state.dots[i];
      marker.setRadius(2.7 + 4.7 * Math.sqrt(ratio)).setStyle({fillColor: fill, fillOpacity: valid ? .91 : .58});
      marker.setTooltipContent(() => tooltipContent({
        ...station, value: error && valid && value > 0 ? "+" + formatValue(value) : formatValue(value),
      }, error ? "Forecast − actual" : data.layerLabel + " " + mode));
    });
    const observed = state.actual[offset + data.selected];
    const forecast = state.prediction?.[offset + data.selected];
    query(".nyc-station-reading").textContent =
      selected.name + " · " + data.layerLabel + " · Actual " + formatValue(observed)
      + (state.prediction ? " · Forecast " + formatValue(forecast) + " · Error " + formatValue(forecast - observed) : "");
    drawTimeline(chart, replay, frame);
  }
  function seek(frame) {
    state.frame = Math.max(0, Math.min(replay.origins.length - 1, frame));
    render();
  }
  function progress() {
    if (!element.isConnected) {
      stop();
      return;
    }
    if (state.frame === replay.origins.length - 1) {
      stop();
      commit();
    } else {
      seek(state.frame + 1);
    }
  }
  function start() {
    if (state.frame === replay.origins.length - 1) seek(0);
    play.textContent = "Pause";
    state.timer = setInterval(progress, 480 / Number(speed.value));
  }
  play.onclick = () => {
    if (state.timer) {
      stop();
      commit();
    } else {
      start();
    }
  };
  speed.onchange = () => {
    if (state.timer) {
      stop();
      start();
    }
  };
  slider.oninput = () => {
    stop();
    seek(Number(slider.value));
  };
  slider.onchange = () => commit();
  chart.onclick = event => {
    stop();
    const rect = chart.getBoundingClientRect();
    seek(Math.round((event.clientX - rect.left - 5) / Math.max(1, rect.width - 10) * (replay.origins.length - 1)));
    commit();
  };
  modes.forEach(button => {
    button.onclick = () => {
      state.mode = button.dataset.mode;
      render();
    };
  });
  render();
  if (!state.observer) {
    state.observer = new ResizeObserver(() => map.invalidateSize({ pan: false, debounceMoveend: true }));
    state.observer.observe(element);
  }
}
