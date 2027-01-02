// The map: bundled geography, neighbourhood circles that split into their stations on zoom, and silent stations always visible.
import { C, circles, paint } from "./glyph.js";
import { h } from "./dom.js";
import { count, moment, signed } from "./format.js";
import { surprise } from "./model.js";

const L = window.L;
const SPLIT_ZOOM = 13.25; // below: neighbourhoods; above: individual stations
const STREET_ZOOM = 14;
const FONT = '"Segoe UI Variable Text", "Segoe UI", system-ui, sans-serif';
const LAND = { residential: "#fdfcf9", special: "#f3f1ec", park: "#dce8d3", cemetery: "#e6ede0", airport: "#f1f0ec" };
const PLACES = [
  ["MANHATTAN", 40.8085, -73.9465, 11], ["BROOKLYN", 40.647, -73.948, 11], ["QUEENS", 40.7285, -73.8285, 11],
  ["THE BRONX", 40.8385, -73.885, 11], ["NEW JERSEY", 40.7265, -74.0775, 11], ["Hudson River", 40.7795, -74.0055, 10],
  ["Upper Bay", 40.6745, -74.0425, 10],
];
const calm = matchMedia("(prefers-reduced-motion: reduce)");

const Layer = L.Renderer.extend({
  initialize(owner, options) {
    L.Renderer.prototype.initialize.call(this, options);
    this.owner = owner;
  },
  _initContainer() {
    this._container = document.createElement("canvas");
    this.ctx = this._container.getContext("2d");
  },
  _destroyContainer() { this._container.remove(); },
  _onZoom() { this._update(); }, // redraw each frame of a flight instead of stretching the picture
  _update() {
    if (this._map._animatingZoom && this._bounds) return;
    L.Renderer.prototype._update.call(this);
    const size = this._bounds.getSize(), ratio = window.devicePixelRatio || 1, canvas = this._container;
    L.DomUtil.setPosition(canvas, this._bounds.min);
    canvas.width = Math.round(size.x * ratio);
    canvas.height = Math.round(size.y * ratio);
    canvas.style.width = `${size.x}px`;
    canvas.style.height = `${size.y}px`;
    this.owner.project();
    this.owner.draw();
  },
  frame() {
    const { min } = this._bounds, size = this._bounds.getSize(), ratio = window.devicePixelRatio || 1;
    this.ctx.setTransform(ratio, 0, 0, ratio, -min.x * ratio, -min.y * ratio);
    this.ctx.clearRect(min.x, min.y, size.x, size.y);
    return this.ctx;
  },
});

function insideRing(ring, x, y) {
  let hit = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

export class CityMap {
  constructor(root, model, { pick, describe }) {
    Object.assign(this, { root, model, pick, describe, data: null, place: { kind: "city" }, hovered: null, split: 0, cityView: null });
    const lat = model.stations.map((x) => x.lat), lon = model.stations.map((x) => x.lon);
    this.home = L.latLngBounds([Math.min(...lat), Math.min(...lon)], [Math.max(...lat), Math.max(...lon)]);
    this.map = L.map(root, {
      zoomControl: false, zoomSnap: 0.25, zoomDelta: 0.5, wheelPxPerZoomLevel: 100, minZoom: 10.5, maxZoom: 18,
      maxBounds: [[40.42, -74.42], [41.02, -73.48]], maxBoundsViscosity: 0.7, zoomAnimation: !calm.matches, fadeAnimation: !calm.matches,
    });
    this.map.attributionControl.setPrefix(false);
    this.map.attributionControl.addAttribution('Data: Citi Bike, <a href="https://citybik.es" target="_blank" rel="noopener">CityBikes</a>');
    this.map.attributionControl.addAttribution("Boundaries: NYC Planning, US Census");
    const zoom = L.control.zoom({ position: "topright" }).addTo(this.map).getContainer();
    zoom.append(h("a", { href: "#", role: "button", title: "Show the whole city", "aria-label": "Show the whole city", class: "whole", onclick: (e) => { e.preventDefault(); this.moved = false; this.fitHome(); } }));
    L.DomEvent.disableClickPropagation(zoom);
    this.addGeography();
    this.covers = [root.parentElement.querySelector(".ask"), root.querySelector(".leaflet-control-zoom")]; // labels keep clear of these
    this.fitHome(false);
    this.layer = new Layer(this, { pane: this.pane("circles", 450), padding: 0.2 }).addTo(this.map);
    this.tip = root.appendChild(h("div", { class: "tip", role: "status", hidden: true }));
    this.map.on("mousemove", (e) => this.hover(this.hit(e.layerPoint, e.latlng), e.containerPoint));
    this.map.on("mouseout movestart", () => this.hover(null));
    this.map.on("click", (e) => { const target = this.hit(e.layerPoint, e.latlng); if (target) this.pick(target); });
    this.map.on("dragstart", () => { this.moved = true; });
    root.addEventListener("wheel", () => { this.moved = true; }, { passive: true });
    new ResizeObserver(() => { this.map.invalidateSize({ pan: false }); if (!this.moved && this.place.kind === "city") this.fitHome(false); }).observe(root);
  }

  pane(name, z) {
    const pane = this.map.createPane(name);
    pane.style.zIndex = z;
    pane.style.pointerEvents = "none";
    return name;
  }

  addGeography() {
    const { land, around } = this.model, fixed = { interactive: false, smoothFactor: 0.6 };
    this.pane("land", 150);
    this.pane("borders", 350);
    L.geoJSON(around, { ...fixed, pane: "land", style: { stroke: false, fillColor: "#e3e7e8", fillOpacity: 1 } }).addTo(this.map);
    L.geoJSON(land, { ...fixed, pane: "land", style: (f) => ({ color: LAND[f.properties.kind], weight: 0.6, fillColor: LAND[f.properties.kind], fillOpacity: 1 }) }).addTo(this.map);
    // Street tiles sit above the bundled land and below everything else: if they never load, the city is still there.
    this.streets = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      minZoom: STREET_ZOOM, maxZoom: 19, className: "streets", opacity: 0.42, attribution: "Streets: © OpenStreetMap contributors",
    }).addTo(this.map);
    this.outline = new Map();
    this.shape = new Map();
    const covered = { ...land, features: land.features.filter((f) => f.properties.stations) };
    L.geoJSON(covered, {
      ...fixed, pane: "borders", style: { color: "#d3d0c6", weight: 1, fill: false },
      onEachFeature: (f, layer) => { this.outline.set(f.properties.code, layer); this.shape.set(f.properties.code, f.geometry.coordinates); },
    }).addTo(this.map);
  }

  // ---- view ----------------------------------------------------------------------------------------------------------------
  fitHome(animate = true) {
    const options = { paddingTopLeft: [20, 40], paddingBottomRight: [this.root.clientWidth < 560 ? 96 : 20, 14] };
    if (animate && !calm.matches) this.map.flyToBounds(this.home, { ...options, duration: 0.8 });
    else this.map.fitBounds(this.home, { ...options, animate: false });
  }

  // Moves only when the chosen place is not already comfortably in view, so a click on the map never shifts it.
  focus(place, { fly = true } = {}) {
    const before = this.place;
    if (before.kind === "city" && place.kind !== "city") this.cityView = this.moved && this.level === "area" ? { center: this.map.getCenter(), zoom: this.map.getZoom() } : null;
    this.place = place;
    this.highlight();
    const go = (center, zoom, duration) =>
      calm.matches || !fly ? this.map.setView(center, zoom, { animate: false }) : this.map.flyTo(center, zoom, { duration });
    if (place.kind === "city") {
      if (before.kind !== "city") this.cityView ? go(this.cityView.center, this.cityView.zoom, 0.8) : this.fitHome(fly);
      this.moved = Boolean(this.cityView);
    } else if (place.kind === "area") {
      const bounds = L.latLngBounds(place.members.map((i) => [this.model.stations[i].lat, this.model.stations[i].lon]));
      const zoom = Math.max(SPLIT_ZOOM + 0.5, Math.min(15.5, this.map.getBoundsZoom(bounds, false, L.point(200, 190)))), shift = L.point(-20, -28);
      go(this.map.unproject(this.map.project(bounds.getCenter(), zoom).add(shift), zoom), zoom, 0.8);
    } else {
      const s = this.model.stations[place.index], at = L.latLng(s.lat, s.lon), p = this.map.latLngToContainerPoint(at), size = this.map.getSize();
      const visible = p.x > 60 && p.y > 70 && p.x < size.x - 60 && p.y < size.y - 60;
      if (!visible || this.map.getZoom() < SPLIT_ZOOM + 0.5) go(at, Math.max(15, this.map.getZoom()), 0.9);
    }
    this.draw();
  }

  highlight() {
    const chosen = this.place.kind === "city" ? null : this.place.kind === "area" ? this.place.code : this.model.stations[this.place.index].area;
    const hovered = this.hovered?.kind === "area" ? this.model.areas[this.hovered.index].code : null;
    for (const [code, layer] of this.outline) {
      const on = code === chosen || code === hovered, key = on && `${code === chosen}-${this.place.kind}`;
      if ((layer.key ?? false) === key) continue;
      layer.key = key;
      layer.setStyle(on ? { color: code === chosen && this.place.kind === "station" ? C.faint : C.ink, weight: 1.6 } : { color: "#d3d0c6", weight: 1 });
      if (on) layer.bringToFront();
    }
  }

  // ---- data ----------------------------------------------------------------------------------------------------------------
  // data: { stations: {e, r, u}, areas: {e, r}, hours, last } with last = the bin at which the window ends.
  show(data) {
    this.data = data;
    this.draw();
  }

  // While playing, the set of named places changes at most twice a second so it can be read; their numbers stay live.
  steady(labels, limit) {
    const now = performance.now(), known = new Map(labels.map((l) => [l.key, l]));
    if (!this.data.playing || !this.named || now - this.namedAt > 550 || this.named.level !== this.level) {
      this.named = Object.assign(labels.slice(0, limit).map((l) => l.key), { level: this.level });
      this.namedAt = now;
    }
    return this.named.map((key) => known.get(key)).filter(Boolean);
  }

  project() {
    const { stations, areas } = this.model, at = (o) => this.map.latLngToLayerPoint([o.lat, o.lon]);
    this.sp = stations.map(at);
    this.ap = areas.map(at);
    this.pp = PLACES.map(([, la, lo]) => this.map.latLngToLayerPoint([la, lo]));
  }

  scale(level) {
    const z = this.map.getZoom();
    return level === "area" ? 0.72 * 2 ** ((z - 12.25) * 0.55) : 2.15 * 2 ** ((z - 14) * 0.4);
  }

  get level() { return this.map.getZoom() < SPLIT_ZOOM ? "area" : "station"; }

  draw() {
    if (!this.data || !this.layer?._bounds) return;
    const target = this.level === "area" ? 0 : 1;
    if (this.split !== target) {
      if (calm.matches) this.split = target;
      else if (!this.easing) {
        this.easing = true;
        const from = this.split, start = performance.now();
        const step = (now) => {
          const t = Math.min(1, (now - start) / 380), goal = this.level === "area" ? 0 : 1;
          this.split = from + (goal - from) * (1 - (1 - t) ** 3);
          if (t < 1) requestAnimationFrame(step);
          else { this.easing = false; this.split = goal; }
          this.render();
        };
        requestAnimationFrame(step);
      }
    }
    this.render();
  }

  render() {
    const { model, data, split } = this, { stations: st, areas: ar, hours, last } = data, ctx = this.layer.frame();
    const zoom = this.map.getZoom(), ka = this.scale("area"), ks = this.scale("station"), view = this.layer._bounds, labels = [];
    const visible = (p, m = 40) => p.x > view.min.x - m && p.x < view.max.x + m && p.y > view.min.y - m && p.y < view.max.y + m;
    const chosen = this.place.kind === "station" ? this.place.index : -1;
    this.drawPlaces(ctx, zoom);

    if (split < 1) {
      ctx.globalAlpha = 1 - split;
      ctx.fillStyle = "#a9b3bb";
      for (const p of this.sp) if (visible(p, 2)) ctx.fillRect(p.x - 0.9, p.y - 0.9, 1.8, 1.8);
      const order = model.areas.map((a) => a.index).sort((a, b) => Math.max(ar.e[b], ar.r[b]) - Math.max(ar.e[a], ar.r[a]));
      this.areaRadius = [];
      for (const i of order) {
        const e = ar.e[i], r = ar.r[i], p = this.ap[i], clear = Math.abs(surprise(e, r)) >= model.meta.noise.threshold;
        const list = circles(e / hours, r / hours, ka, clear), radius = Math.max(...list.map((c) => c.r));
        this.areaRadius[i] = radius;
        ctx.beginPath(); ctx.arc(p.x, p.y, radius + 1.6, 0, 7); ctx.fillStyle = "rgba(251,250,246,.85)"; ctx.fill();
        paint(ctx, p.x, p.y, list);
        if (clear) labels.push({ key: `a${i}`, p, r: radius, title: model.areas[i].label, value: `${signed(e - r)} (${count(e)} → ${count(r)})`, weight: Math.abs(e - r) });
      }
      ctx.globalAlpha = 1;
    }

    if (split > 0) {
      const outside = this.place.kind === "area" ? this.place.index : -1;
      const drawn = [];
      for (const s of model.stations) {
        const to = this.sp[s.index], from = this.ap[s.areaIndex];
        const p = split === 1 ? to : { x: from.x + (to.x - from.x) * split, y: from.y + (to.y - from.y) * split };
        if (visible(p)) drawn.push([s, p, outside >= 0 && s.areaIndex !== outside ? 1 : 0, Math.max(st.e[s.index], st.r[s.index])]);
      }
      drawn.sort((a, b) => b[2] - a[2] || b[3] - a[3]); // the chosen neighbourhood on top, small circles above large ones
      if (split === 1 && zoom < 15.5) this.drawAreaNames(ctx, visible);
      this.stationRadius = [];
      for (const [s, p, faded] of drawn) {
        const i = s.index, e = st.e[i], r = st.r[i], clear = Math.abs(surprise(e, r)) >= model.meta.noise.threshold, silent = model.silentAt(i, last);
        ctx.globalAlpha = split * (faded ? 0.35 : 1);
        if (e === 0 && r === 0 && st.u[i] > 0) this.stationRadius[i] = this.drawUnavailable(ctx, p);
        else {
          const list = circles(e / hours, r / hours, ks, clear || Boolean(silent));
          if (Math.max(...list.map((c) => c.r)) < 4) this.drawPosition(ctx, p); // too quiet for a visible circle, but still there to find and click
          if (silent) list[0].r = Math.max(5, list[0].r); // a silent station never shrinks out of sight
          paint(ctx, p.x, p.y, list);
          this.stationRadius[i] = Math.max(1.5, ...list.map((c) => c.r));
        }
        const own = outside < 0 || s.areaIndex === outside, label = { key: `s${i}`, p, r: this.stationRadius[i], title: s.name, value: silent ? "silent" : clear ? signed(e - r) : "" };
        if (i === chosen) labels.push({ ...label, r: label.r + 5, weight: 1e9 });
        else if (silent && own) labels.push({ ...label, weight: 1e6 + e });
        else if (clear && own) labels.push({ ...label, weight: 1e3 + Math.abs(e - r) });
        else if (zoom >= 16.25) labels.push({ ...label, weight: 0 });
      }
      ctx.globalAlpha = 1;
    }

    if (split < 1) {
      ctx.globalAlpha = 1 - split;
      for (const e of model.silences) {
        if (last < e.start || last >= e.end || e.station === chosen) continue;
        const p = this.sp[e.station];
        this.drawSilentMark(ctx, p);
        labels.push({ key: `s${e.station}`, p, r: 7, title: model.stations[e.station].name, value: `silent since ${moment(model.edge(e.start))}`, weight: 1e6 + e.expected[2], long: true });
      }
      ctx.globalAlpha = 1;
    }
    for (const target of [this.hovered, chosen >= 0 ? { kind: "station", index: chosen, chosen: true } : null]) if (target) this.drawRing(ctx, target);
    labels.sort((a, b) => b.weight - a.weight);
    if (split < 0.5) this.drawRails(ctx, this.steady(labels, this.root.clientWidth < 560 ? 5 : 9));
    else this.drawLabels(ctx, zoom >= 16.25 ? labels : this.steady(labels, 24), zoom >= 16.25 ? 60 : 14);
  }

  // Rectangles of the controls that lie on the map, in layer coordinates.
  covered(origin) {
    const box = this.root.getBoundingClientRect();
    return this.covers.map((node) => { const r = node.getBoundingClientRect(); return { x0: origin.x + r.left - box.left, x1: origin.x + r.right - box.left, y1: origin.y + r.bottom - box.top }; });
  }

  // City view: names stand in two columns beside the circles, joined by thin leaders, so no label covers another place.
  drawRails(ctx, items) {
    const origin = this.map.containerPointToLayerPoint([0, 0]), size = this.map.getSize(), shown = items.filter(({ p }) => p.x > origin.x && p.x < origin.x + size.x && p.y > origin.y && p.y < origin.y + size.y);
    this.labelled = shown.length;
    if (!shown.length) return;
    const xs = this.ap.map((p, i) => [p.x - (this.areaRadius[i] || 0), p.x + (this.areaRadius[i] || 0)]), widest = 218;
    const left = Math.max(origin.x + 150, Math.min(...xs.map((x) => x[0])) - 26), right = Math.min(origin.x + size.x - widest, Math.max(...shown.map(({ p, r }) => p.x + r)) + 40);
    // Each name goes to the side its leader can reach while crossing the fewest other circles.
    const crossed = (p, to) => this.ap.filter((q, i) => q !== p && Math.abs(q.y - p.y) < this.areaRadius[i] && (q.x - p.x) * (to - p.x) > 0 && Math.abs(q.x - p.x) < Math.abs(to - p.x)).length;
    const side = ({ p, long }) => (size.x < 560 || long || crossed(p, right) < crossed(p, left) || (crossed(p, right) === crossed(p, left) && right - p.x < p.x - left) ? 1 : -1);
    ctx.textBaseline = "middle"; ctx.lineJoin = "round";
    for (const way of [-1, 1]) {
      const column = shown.filter((item) => side(item) === way).sort((a, b) => a.p.y - b.p.y);
      const reach = way < 0 ? [left - widest, left] : [right, right + widest];
      const top = Math.max(origin.y + 22, ...this.covered(origin).filter((c) => c.x0 < reach[1] && c.x1 > reach[0]).map((c) => c.y1 + 22)), bottom = origin.y + size.y - 26, step = 34;
      column.forEach((c, i) => { c.y = Math.max(c.p.y, i ? column[i - 1].y + step : top); });
      for (let i = column.length - 1, floor = bottom; i >= 0; i--) { column[i].y = Math.min(column[i].y, floor); floor = column[i].y - step; }
      for (const { p, r, y, title, value } of column) {
        const x = way < 0 ? left : right, angle = Math.atan2(y - p.y, x - p.x), ring = value.startsWith("silent") ? r + 1.5 : 0;
        const end = { x: p.x + Math.cos(angle) * ring, y: p.y + Math.sin(angle) * ring };
        ctx.beginPath(); ctx.moveTo(x - way * 5, y); ctx.lineTo(end.x, end.y);
        ctx.lineWidth = 3; ctx.strokeStyle = "rgba(255,255,255,.75)"; ctx.stroke(); ctx.lineWidth = 1; ctx.strokeStyle = C.ink; ctx.stroke();
        if (!ring) { ctx.beginPath(); ctx.arc(p.x, p.y, 2.6, 0, 7); ctx.fillStyle = C.ink; ctx.fill(); ctx.lineWidth = 1.2; ctx.strokeStyle = "#fff"; ctx.stroke(); }
        ctx.textAlign = way < 0 ? "right" : "left";
        const lines = [[title, -7, "600", C.ink], [value, 8, "400", C.soft]].map(([text, dy, weight, color]) => {
          const font = `${weight} 12px ${FONT}`;
          ctx.font = font;
          return { text, dy, font, color, w: ctx.measureText(text).width };
        });
        const w = Math.max(...lines.map((l) => l.w)) + 10;
        ctx.beginPath(); ctx.roundRect(way < 0 ? x - w + 5 : x - 5, y - 16, w, 32, 4); ctx.fillStyle = "rgba(255,255,255,.9)"; ctx.fill();
        for (const l of lines) { ctx.font = l.font; ctx.fillStyle = l.color; ctx.fillText(l.text, x, y + l.dy); }
      }
    }
    ctx.textBaseline = "alphabetic";
  }

  drawSilentMark(ctx, p) {
    ctx.beginPath(); ctx.arc(p.x, p.y, 8.5, 0, 7); ctx.fillStyle = "#fff"; ctx.fill();
    ctx.beginPath(); ctx.arc(p.x, p.y, 6, 0, 7); ctx.fillStyle = C.overTint; ctx.fill();
    ctx.lineWidth = 2.4; ctx.strokeStyle = C.over; ctx.stroke();
  }

  drawPosition(ctx, p) {
    ctx.beginPath(); ctx.arc(p.x, p.y, 4.5, 0, 7); ctx.fillStyle = "#fff"; ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = C.faint; ctx.stroke();
  }

  drawUnavailable(ctx, p) {
    ctx.beginPath(); ctx.arc(p.x, p.y, 6, 0, 7); ctx.setLineDash([2.5, 2.5]); ctx.lineWidth = 1.4; ctx.strokeStyle = C.soft; ctx.stroke(); ctx.setLineDash([]);
    return 6;
  }

  drawRing(ctx, { kind, index, chosen }) {
    const p = (kind === "area" ? this.ap : this.sp)[index], r = (kind === "area" ? this.areaRadius : this.stationRadius)?.[index] ?? 6;
    if (kind === "area" && this.split > 0.5) return;
    ctx.beginPath(); ctx.arc(p.x, p.y, Math.max(r, 6) + (chosen ? 4.5 : 3), 0, 7);
    ctx.lineWidth = chosen ? 2.5 : 1.5; ctx.strokeStyle = C.ink; ctx.stroke();
  }

  drawPlaces(ctx, zoom) {
    if (zoom > 13.5) return;
    ctx.textAlign = "center";
    PLACES.forEach(([name, , , size], i) => {
      const water = name.endsWith("River");
      ctx.font = `${water ? "italic 400" : "600"} ${size}px ${FONT}`;
      ctx.letterSpacing = water ? "0.5px" : "2.5px";
      ctx.fillStyle = water ? "#7f9bad" : "#9aa3a8";
      ctx.fillText(name, this.pp[i].x, this.pp[i].y);
    });
    ctx.letterSpacing = "0px";
  }

  drawAreaNames(ctx, visible) {
    ctx.textAlign = "center"; ctx.font = `600 11px ${FONT}`; ctx.lineJoin = "round"; ctx.lineWidth = 3; ctx.strokeStyle = "rgba(251,250,246,.8)"; ctx.fillStyle = "#8b9298";
    this.model.areas.forEach((a, i) => { const p = this.ap[i]; if (visible(p, 0)) { ctx.strokeText(a.label, p.x, p.y); ctx.fillText(a.label, p.x, p.y); } });
  }

  // Greedy labels: most important first, right / left / above / below the mark, skipped when they would cover another label. A spot
  // that crosses no large circle is preferred.
  drawLabels(ctx, items, limit) {
    const large = items.filter(({ r }) => r > 13), crosses = (item, x, y, w) => large.some((q) => q !== item
      && Math.max(x - q.p.x, 0, q.p.x - x - w) ** 2 + Math.max(Math.abs(y - q.p.y) - 7, 0) ** 2 < q.r ** 2);
    const view = this.map.getPixelBounds().getSize(), origin = this.map.containerPointToLayerPoint([0, 0]);
    const placed = this.covered(origin).map((c) => ({ x: c.x0, w: c.x1 - c.x0, y: (origin.y + c.y1) / 2, h: (c.y1 - origin.y) / 2 + 9 }));
    ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.lineJoin = "round";
    let shown = 0;
    for (const item of items) {
      if (shown >= limit) break;
      ctx.font = `600 12px ${FONT}`;
      const a = ctx.measureText(item.title).width;
      ctx.font = `500 12px ${FONT}`;
      const b = item.value ? ctx.measureText(item.value).width + 5 : 0, w = a + b, { p, r } = item, gap = r + 5;
      const spots = [[p.x + gap, p.y], [p.x - gap - w, p.y], [p.x - w / 2, p.y - gap - 6], [p.x - w / 2, p.y + gap + 7]];
      const free = spots.filter(([x, y]) => {
        const inView = x > origin.x + 6 && x + w < origin.x + view.x - 6 && y > origin.y + 10 && y < origin.y + view.y - 10;
        return inView && !placed.some((q) => x < q.x + q.w + 6 && x + w + 6 > q.x && Math.abs(y - q.y) < (q.h ?? 15));
      });
      if (!free.length) continue;
      const [x, y] = free.find((q) => !crosses(item, ...q, w)) ?? free[0];
      placed.push({ x, y, w });
      shown++;
      ctx.lineWidth = 3.6; ctx.strokeStyle = "rgba(255,255,255,.94)";
      for (const [text, dx, font, color] of [[item.title, 0, "600", C.ink], [item.value, a + 5, "500", C.soft]]) {
        if (!text) continue;
        ctx.font = `${font} 12px ${FONT}`;
        ctx.strokeText(text, x + dx, y); ctx.fillStyle = color; ctx.fillText(text, x + dx, y);
      }
    }
    ctx.textBaseline = "alphabetic";
    this.labelled = shown;
  }

  // ---- pointer -------------------------------------------------------------------------------------------------------------
  hit(p, latlng) {
    if (!this.data || !this.sp) return null;
    const nearest = (points, reach, allowed) => {
      let best = -1, least = Infinity;
      for (const i of allowed) {
        const d = Math.hypot(points[i].x - p.x, points[i].y - p.y);
        if (d <= reach(i) && d < least) { best = i; least = d; }
      }
      return best;
    };
    if (this.level === "station") {
      const i = nearest(this.sp, (j) => Math.max(12, (this.stationRadius?.[j] ?? 0) + 4), this.model.everyone);
      return i < 0 ? null : { kind: "station", index: i };
    }
    const silent = this.model.silences.filter((e) => this.data.last >= e.start && this.data.last < e.end).map((e) => e.station);
    const i = nearest(this.sp, () => 11, silent);
    if (i >= 0) return { kind: "station", index: i };
    const j = nearest(this.ap, (k) => Math.max(9, (this.areaRadius?.[k] ?? 0) + 2), this.model.areas.map((a) => a.index));
    if (j >= 0) return { kind: "area", index: j };
    const inside = this.model.areas.find((a) => this.shape.get(a.code).some((polygon) =>
      insideRing(polygon[0], latlng.lng, latlng.lat) && !polygon.slice(1).some((hole) => insideRing(hole, latlng.lng, latlng.lat))));
    return inside ? { kind: "area", index: inside.index } : null;
  }

  hover(target, at) {
    const same = target?.kind === this.hovered?.kind && target?.index === this.hovered?.index;
    this.root.style.cursor = target ? "pointer" : "";
    if (!same) { this.hovered = target; this.highlight(); this.draw(); this.tip.replaceChildren(...(target ? this.describe(target) : [])); }
    this.tip.hidden = !target;
    if (target && at) {
      const box = this.root.getBoundingClientRect(), w = this.tip.offsetWidth, tall = this.tip.offsetHeight;
      this.tip.style.left = `${Math.max(8, Math.min(box.width - w - 8, at.x + 16))}px`;
      this.tip.style.top = `${at.y + tall + 26 > box.height ? at.y - tall - 12 : at.y + 18}px`;
    }
  }
}
