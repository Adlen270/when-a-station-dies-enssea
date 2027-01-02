// The week under the map: network-wide expected vs recorded, the silent stations, and the time window everything else follows.
import { C } from "./glyph.js";
import { h, s } from "./dom.js";
import { count, day, duration, span, time } from "./format.js";

const TOP = 14, SIDE = 14, AXIS = 18;

export function areaPath(x, top, bottom, from, to) {
  // One closed step area per unbroken run of finite values, so gaps stay gaps.
  let d = "", open = null;
  const close = (k) => { if (open !== null) { for (let j = k - 1; j >= open; j--) d += `L${x(j + 1).toFixed(1)},${bottom(j).toFixed(1)}L${x(j).toFixed(1)},${bottom(j).toFixed(1)}`; d += "Z"; open = null; } };
  for (let k = from; k < to; k++) {
    const y = top(k);
    if (y !== y) { close(k); continue; }
    d += open === null ? `M${x(k).toFixed(1)},${y.toFixed(1)}` : `L${x(k).toFixed(1)},${y.toFixed(1)}`;
    if (open === null) open = k;
    d += `L${x(k + 1).toFixed(1)},${y.toFixed(1)}`;
  }
  close(to);
  return d;
}

export function linePath(x, y, from, to) {
  let d = "", pen = false;
  for (let k = from; k < to; k++) {
    const v = y(k);
    if (v !== v) { pen = false; continue; }
    d += `${pen ? "L" : "M"}${x(k).toFixed(1)},${v.toFixed(1)}L${x(k + 1).toFixed(1)},${v.toFixed(1)}`;
    pen = true;
  }
  return d;
}

export class Week {
  constructor(root, model, { change, begin, follow }) {
    Object.assign(this, { root, model, change, begin, follow, a: 0, b: 1 });
    this.rows = this.stack();
    this.svg = root.appendChild(s("svg", { class: "week", role: "group", "aria-label": "The replay week" }));
    this.tip = root.appendChild(h("div", { class: "tip", hidden: true }));
    new ResizeObserver(() => { if (this.series && root.clientWidth !== this.width) this.rebuild(); }).observe(root);
    addEventListener("resize", () => { if (this.series && this.small !== this.isSmall()) this.rebuild(); });
    this.svg.addEventListener("pointerdown", (e) => this.down(e));
    this.svg.addEventListener("pointermove", (e) => this.move(e));
    this.svg.addEventListener("pointerup", (e) => this.up(e));
    this.svg.addEventListener("pointercancel", (e) => this.up(e));
    this.svg.addEventListener("pointerleave", () => { this.tip.hidden = true; this.cross?.setAttribute("opacity", 0); });
  }

  isSmall() { return innerHeight < 780 || innerWidth <= 900; } // leaves more room for the map

  rebuild() { this.build(); this.show(this.a, this.b); }

  // Overlapping silences go on separate rows.
  stack() {
    const free = [], rows = new Map();
    for (const e of [...this.model.silences].sort((p, q) => p.start - q.start)) {
      let row = free.findIndex((end) => end + 3 <= e.start);
      if (row < 0) row = free.length;
      free[row] = e.end;
      rows.set(e, row);
    }
    return rows;
  }

  setSeries(series, chosen) {
    const redraw = series !== this.series || chosen !== this.chosen;
    Object.assign(this, { series, chosen });
    if (redraw) this.build();
  }

  build() {
    const { model, series } = this, { T } = model;
    this.small = this.isSmall();
    const CHART = this.small ? 54 : 84, LANE = this.small ? 5 : 7;
    this.height = TOP + CHART + 13 + (Math.max(...this.rows.values(), 0) + 1) * LANE + 3 + AXIS;
    this.width = this.root.clientWidth;
    const inner = this.width - 2 * SIDE, x = (this.x = (k) => SIDE + (k / T) * inner);
    let peak = 0;
    for (let k = 0; k < T; k++) peak = Math.max(peak, series.e[k] || 0, series.all[k] || 0);
    const y = (v) => TOP + CHART * (1 - v / (peak * 1.04)), base = () => TOP + CHART, has = (k) => series.e[k] === series.e[k];
    const low = (k) => (has(k) ? Math.min(series.e[k], series.r[k]) : NaN);
    const midnights = [];
    for (let k = 0; k < T; k++) if (time(model.edge(k)) === "00:00") midnights.push(k);
    const lane = TOP + CHART + 13, floor = this.height - AXIS;
    const bars = [...this.rows].map(([e, row]) => {
      const name = model.stations[e.station].name, on = e.station === this.chosen;
      const open = () => this.follow(e);
      return s("g", {
        class: on ? "silence on" : "silence", role: "button", tabindex: 0, "data-key": `silence-${e.station}`,
        "aria-label": `${name}: nothing recorded ${span(model.edge(e.start), model.edge(e.end))}, ${count(e.expected[2])} movements expected. Open.`,
        onclick: open, onkeydown: (v) => { if (v.key === "Enter" || v.key === " ") { v.preventDefault(); v.stopPropagation(); open(); } },
        onpointermove: (v) => this.say(v, name, `Nothing recorded for ${duration(e.end - e.start)}${e.ongoing ? ", to the end of the replay" : ""}`,
          `${count(e.expected[2])} movements expected one hour ahead`),
        onpointerleave: () => { this.tip.hidden = true; },
      },
      s("rect", { x: x(e.start) - 4, y: lane + (row - 0.5) * LANE, width: x(e.end) - x(e.start) + 6, height: LANE, fill: "transparent" }),
      s("line", { x1: x(e.start), x2: x(e.end), y1: lane + row * LANE, y2: lane + row * LANE }),
      s("circle", { cx: x(e.start), cy: lane + row * LANE, r: this.small ? 2 : 2.7 }));
    });
    this.box = s("g", { class: "window", role: "slider", tabindex: 0, "aria-label": "Time window", "aria-valuemin": 0, "aria-valuemax": T, onkeydown: (e) => this.key(e) },
      s("rect", { class: "pane", y: TOP - 4, height: floor - TOP + 4, rx: 3 }), [0, 1].map(() => s("rect", { class: "grip", y: TOP + CHART / 2 - 13, width: 3, height: 26, rx: 1.5 })));
    this.cross = s("line", { class: "cross", y1: TOP, y2: TOP + CHART, opacity: 0 });
    this.svg.setAttribute("width", this.width);
    this.svg.setAttribute("height", this.height);
    this.svg.replaceChildren(...[
      ...midnights.map((k) => s("line", { class: "grid", x1: x(k), x2: x(k), y1: TOP - 4, y2: floor })),
      s("path", { d: areaPath(x, (k) => (has(k) ? y(series.e[k]) : NaN), base, 0, T), fill: C.overTint }),
      s("path", { d: areaPath(x, (k) => (has(k) ? y(series.r[k]) : NaN), base, 0, T), fill: C.under }),
      s("path", { d: areaPath(x, (k) => (has(k) ? y(low(k)) : NaN), base, 0, T), fill: C.matchSoft }),
      s("path", { d: areaPath(x, (k) => (has(k) ? NaN : y(series.all[k])), base, 0, T), fill: "#e8ebee" }),
      s("path", { d: linePath(x, (k) => (has(k) ? y(series.e[k]) : NaN), 0, T), fill: "none", stroke: C.ring, "stroke-width": 1.1 }),
      s("line", { class: "axis", x1: SIDE, x2: this.width - SIDE, y1: TOP + CHART, y2: TOP + CHART }),
      s("text", { class: "tick", x: SIDE, y: TOP - 3 }, `Network, per 15 minutes (highest ${count(peak)})`),
      this.width > 700 && s("text", { class: "tick", x: SIDE, y: lane + 20 }, `${this.rows.size} silent stations`),
      ...midnights.map((k, i) => s("text", { class: "tick", x: x(k) + 5, y: this.height - 5 }, this.width < 620 ? day(model.edge(k)).split(" ")[0] : day(model.edge(k)))),
      ...(this.width < 800 ? [] : [s("text", { class: "tick", x: SIDE, y: this.height - 5 }, day(model.edge(0)).slice(0, 3))]),
      this.cross, this.box, ...bars,
    ].filter(Boolean));
    this.y = y;
  }

  // Fractional positions are only used while playing; the panel always reads whole bins.
  show(a, b) {
    Object.assign(this, { a, b });
    if (!this.box) return;
    const x0 = this.x(a), x1 = this.x(b), [pane, left, right] = this.box.children;
    pane.setAttribute("x", x0); pane.setAttribute("width", Math.max(2, x1 - x0));
    left.setAttribute("x", x0 - 1.5); right.setAttribute("x", x1 - 1.5);
    this.box.setAttribute("aria-valuenow", Math.round(b));
    this.box.setAttribute("aria-valuetext", span(this.model.edge(Math.round(a)), this.model.edge(Math.round(b))));
  }

  say(event, title, ...lines) {
    this.tip.replaceChildren(h("strong", {}, title), ...lines.map((line) => h("span", {}, line)));
    this.tip.hidden = false;
    const box = this.root.getBoundingClientRect();
    this.tip.style.left = `${Math.max(6, Math.min(box.width - this.tip.offsetWidth - 6, event.clientX - box.left + 12))}px`;
    this.tip.style.top = `${event.clientY - box.top - this.tip.offsetHeight - 12}px`;
  }

  // ---- dragging: inside moves, the two edges resize, anywhere else draws a new window or jumps on a simple click ---------------
  bin(event) {
    const { T } = this.model, inner = this.width - 2 * SIDE;
    return Math.max(0, Math.min(T, ((event.clientX - this.svg.getBoundingClientRect().left - SIDE) / inner) * T));
  }

  down(event) {
    if (event.target.closest(".silence") || event.button) return;
    const x = event.clientX - this.svg.getBoundingClientRect().left, x0 = this.x(this.a), x1 = this.x(this.b), k = this.bin(event);
    const mode = x > x0 && x < x1 ? "move" : x >= x0 - 8 && x <= x0 ? "left" : x >= x1 && x <= x1 + 8 ? "right" : "new";
    this.drag = { mode, k, a: Math.round(this.a), b: Math.round(this.b), x };
    this.svg.setPointerCapture(event.pointerId);
    this.begin();
    this.box.focus({ preventScroll: true });
    event.preventDefault();
  }

  move(event) {
    const { T } = this.model, k = this.bin(event), d = this.drag;
    if (!d) {
      const i = Math.min(T - 1, Math.floor(k)), { e, r, all } = this.series, onBar = event.target.closest(".silence");
      this.cross.setAttribute("opacity", onBar ? 0 : 1);
      this.cross.setAttribute("x1", this.x(i + 0.5)); this.cross.setAttribute("x2", this.x(i + 0.5));
      if (!onBar) this.say(event, span(this.model.edge(i), this.model.edge(i + 1)), e[i] === e[i] ? `Expected ${count(e[i])}, recorded ${count(r[i])}` : `Recorded ${count(all[i])}, no forecast at this lead`);
      return;
    }
    this.tip.hidden = true;
    if (d.mode === "new" && Math.abs(event.clientX - this.svg.getBoundingClientRect().left - d.x) < 4) return;
    const shift = Math.round(k - d.k), w = d.b - d.a;
    if (d.mode === "move") { const a = Math.max(0, Math.min(T - w, d.a + shift)); this.change(a, a + w); }
    else if (d.mode === "left") this.change(Math.max(0, Math.min(d.b - 1, d.a + shift)), d.b);
    else if (d.mode === "right") this.change(d.a, Math.max(d.a + 1, Math.min(T, d.b + shift)));
    else { d.drawn = true; const p = Math.round(Math.min(k, d.k)), q = Math.round(Math.max(k, d.k)); this.change(Math.min(p, T - 1), Math.max(q, p + 1)); }
  }

  up(event) {
    const d = this.drag;
    this.drag = null;
    if (!d || event.type !== "pointerup" || d.mode !== "new" || d.drawn) return;
    const w = d.b - d.a, a = Math.max(0, Math.min(this.model.T - w, Math.round(d.k - w / 2)));
    this.change(a, a + w);
  }

  key(event) {
    const { T } = this.model, w = Math.round(this.b - this.a), at = Math.round(this.a);
    const jump = { ArrowLeft: -1, ArrowRight: 1, ArrowDown: -1, ArrowUp: 1, PageDown: -96, PageUp: 96, Home: -T, End: T }[event.key];
    if (!jump) return;
    event.preventDefault();
    this.begin();
    const a = Math.max(0, Math.min(T - w, at + jump * (event.shiftKey ? 4 : 1)));
    this.change(a, a + w);
  }

}
