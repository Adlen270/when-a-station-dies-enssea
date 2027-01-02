// The reading beside the map: what was expected, what happened and how wrong it was, for the network, a neighbourhood or a station.
import { h, s } from "./dom.js";
import { C, glyph, icon } from "./glyph.js";
import { ALL, ARRIVALS, DEPARTURES, surprise } from "./model.js";
import { count, day, decimals, duration, lead as leadName, moment, percent, signed, span, time, trio, weekday } from "./format.js";
import { areaPath, linePath } from "./week.js";

const LEAD_INK = ["#1f2d3a", "#4c6072", "#7f93a5", "#a9b8c4"]; // 15 to 180 minutes
const FEED = {
  normal: ["#cdd5da", "normal"], full: ["#5d6b76", "full"], empty: ["#ffffff", "empty"], closed: [C.ink, "closed or partly closed"],
  none: ["url(#dots)", "no usable status"],
};

const block = (title, note, ...content) =>
  h("section", { class: "block" }, h("h3", {}, title), note && h("p", { class: "note" }, note), ...content);

// Same decimals for the expectation and the error, and an error that always equals the two printed numbers.
const bin = (e, r) => trio(e, r, 2);

export class Panel {
  constructor(root, model, act) {
    Object.assign(this, { root, model, act });
    this.threshold = model.meta.noise.threshold;
  }

  clear(e, r) { return Math.abs(surprise(e, r)) >= this.threshold; }

  render(view) {
    const { root } = this, active = document.activeElement, key = root.contains(active) ? active.dataset.key : null;
    const same = root.dataset.place === view.place.key, top = root.scrollTop;
    this.view = view;
    this.width = Math.min(560, root.clientWidth - 40);
    const station = view.place.kind === "station", silence = station && this.model.silenceOf.get(view.place.index);
    root.replaceChildren(...[
      this.heading(view),
      this.verdict(view, silence),
      view.place.kind === "city" && this.invitation(view),
      silence && this.silence(view, silence),
      station && this.trace(view),
      this.otherDays(view),
      this.leads(view),
      station && this.exact(view),
      !station && this.silentNow(view),
      !station && this.largest(view),
      this.downloads(view),
    ].filter(Boolean));
    root.dataset.place = view.place.key;
    root.scrollTop = same ? top : 0;
    if (key) root.querySelector(`[data-key="${key}"]`)?.focus({ preventScroll: true });
  }

  // ---- what am I looking at -------------------------------------------------------------------------------------------------
  heading({ place, a, b }) {
    const { model, act } = this, trail = [];
    const crumb = (text, target, key) => h("button", { class: "crumb", "data-key": key, onclick: () => act.select(target) }, text);
    if (place.kind !== "city") trail.push(crumb("Whole network", { kind: "city" }, "crumb-city"));
    if (place.kind === "station") {
      const area = model.areas[model.stations[place.index].areaIndex];
      trail.push(crumb(area.label, { kind: "area", index: area.index }, "crumb-area"));
    }
    const size = { city: `${count(model.N)} stations in ${model.areas.length} neighbourhoods`, area: `${place.members.length} stations`, station: "" }[place.kind];
    return h("header", {},
      trail.length > 0 && h("nav", { class: "crumbs", "aria-label": "Back to" }, trail),
      h("h2", { tabindex: -1 }, place.name),
      h("p", { class: "when" }, span(model.edge(a), model.edge(b)), size && h("span", {}, size)));
  }

  verdict({ total, place, flow, a, b, lead, opening }, silence) {
    const { model } = this, noun = ["departures", "arrivals", "movements"][flow];
    if (!total.matched) {
      const why = total.noForecast === total.bins
        ? `No forecast made ${leadName(model.leads[lead])} ahead falls in this window. In this replay they cover ${moment(model.edge(model.steps[lead] - 1))} to ${moment(model.edge(model.steps[lead] - 1 + model.meta.issues))}.`
        : "The record is unavailable in this window. That is not the same as zero, so no error is shown.";
      return h("section", { class: "verdict" }, h("p", { class: "say" }, why));
    }
    const quiet = Boolean(silence) && a >= silence.start && b <= silence.end; // inside a silence, zero is the finding even when little was expected
    const shown = trio(total.e, total.r), clear = quiet || this.clear(total.e, total.r), over = total.e > total.r;
    const say = total.r === 0 && clear ? `Nothing was recorded${total.e >= 0.5 ? `, although the model expected ${shown.expected} ${noun}` : ", and by now the model expected almost nothing"}.`
      : !clear ? "Close to the forecast: a gap this small could be counting noise."
        : over ? `Fewer ${noun} than the model expected.` : `More ${noun} than the model expected.`;
    const share = !clear || total.r === 0 ? "" : over ? ` Only ${percent(total.r / total.e)} of the expected ${noun} were recorded.` : ` The forecast covered ${percent(total.e / total.r)} of what was recorded.`;
    const cell = (name, value, mark) => h("div", {}, h("dt", {}, mark, name), h("dd", {}, value));
    const ring = glyph(1, 0, 5, false, 13), disc = glyph(0, 1, 5, false, 13);
    ring.firstChild.setAttribute("fill", "none"); ring.firstChild.setAttribute("stroke", C.ring); ring.firstChild.setAttribute("stroke-width", 1.8);
    disc.firstChild.setAttribute("fill", C.match);
    return h("section", { class: "verdict" },
      h("dl", {}, cell("Expected", shown.expected, ring), cell("Recorded", shown.recorded, disc),
        cell("Error", shown.error, h("i", { class: `sign ${!clear ? "" : over ? "over" : "under"}` }))),
      h("p", { class: "say" }, say, share),
      opening && h("p", { class: "note" }, `The explorer opens on the two hours with the week's largest network-wide miss.`),
      total.noForecast > 0 && h("p", { class: "note" }, `${total.noForecast} of ${b - a} bins have no forecast at this lead and are left out.`),
      total.unavailable > 0 && h("p", { class: "note" }, `${count(total.unavailable)} ${place.kind === "station" ? "bins" : "station-bins"} have no usable record and are left out, not counted as zero.`));
  }

  invitation() {
    const { model, act } = this, [first] = model.silences, rule = model.meta.silent_rule;
    return h("section", { class: "invite" },
      h("button", { class: "primary", "data-key": "follow", onclick: () => act.follow(first) }, "Follow a station that went silent"),
      h("p", { class: "note" }, `${model.silences.length} stations recorded nothing for ${duration(rule.min_bins)} or more while the model kept expecting movements. This starts with the largest: ${model.stations[first.station].name}.`));
  }

  // ---- the silence ------------------------------------------------------------------------------------------------------------
  silence({ lead }, e) {
    const { model, act, width } = this, { edge } = { edge: (k) => model.edge(k) }, place = { key: `station-${e.station}`, members: [e.station] };
    const from = Math.max(0, e.start - 6), to = Math.min(e.end, e.start + 34), tall = 136, left = 4, right = 46, axis = 16;
    const x = (k) => left + ((k - from) / (to - from)) * (width - left - right);
    const lines = model.leads.map((_, i) => model.series(place, ALL, i).e), seen = model.series(place, ALL, lead).all;
    let peak = 1;
    for (let k = from; k < to; k++) peak = Math.max(peak, ...lines.map((l) => l[k] || 0), seen[k] || 0);
    const y = (v) => 12 + (tall - 12) * (1 - v / (peak * 1.05)), base = () => tall, blind = (i) => Math.min(to, e.start + model.steps[i]);
    const ends = model.leads.map((m, i) => ({ i, y: y(lines[i][Math.min(to, model.steps[i] - 1 + model.meta.issues) - 1]) })).sort((p, q) => p.y - q.y);
    ends.forEach((p, j) => { if (j) p.y = Math.max(p.y, ends[j - 1].y + 12); });
    for (let j = ends.length - 1, floor = tall; j >= 0; j--) { ends[j].y = Math.min(ends[j].y, floor); floor = ends[j].y - 12; }
    const hours = [];
    for (let k = e.start; k < to; k += 8) hours.push(k);
    const chart = s("svg", { width, height: tall + axis, role: "img", "aria-label": `Expected movements per 15 minutes at four leads after the last recorded movement at ${model.stations[e.station].name}` },
      s("path", { d: areaPath(x, (k) => (k >= e.start ? y(lines[lead][k]) : NaN), base, from, to), fill: C.overTint }),
      s("path", { d: areaPath(x, (k) => (k < e.start ? y(seen[k]) : NaN), base, from, to), fill: C.matchSoft }),
      s("line", { class: "axis", x1: left, x2: width - right, y1: tall, y2: tall }),
      s("line", { x1: x(e.start), x2: x(e.start), y1: 4, y2: tall, stroke: C.over, "stroke-width": 1.5 }),
      s("text", { class: "tick", x: x(e.start) + 4, y: 11 }, "silence starts"),
      s("text", { class: "tick", x: width - right, y: 11, "text-anchor": "end" }, `highest ${count(peak, 1)}`),
      hours.map((k) => s("text", { class: "tick", x: x(k), y: tall + 13, "text-anchor": k === e.start ? "start" : "middle" }, k === e.start ? time(edge(k)) : `+${(k - e.start) / 4} h`)),
      lines.map((l, i) => [
        s("path", { d: linePath(x, (k) => y(l[k]), from, blind(i)), fill: "none", stroke: LEAD_INK[i], "stroke-width": i === lead ? 2.4 : 1.4, "stroke-dasharray": "3 3" }),
        s("path", { d: linePath(x, (k) => y(l[k]), Math.max(from, blind(i)), to), fill: "none", stroke: LEAD_INK[i], "stroke-width": i === lead ? 2.4 : 1.4 }),
      ]),
      ends.map((p) => s("text", { class: p.i === lead ? "tick strong" : "tick", x: width - right + 5, y: p.y + 4 }, `${model.leads[p.i]} min`)));
    const later = e.start + 8 < e.end ? e.start + 8 : e.end - 1, said = Object.entries(e.feed).filter(([, v]) => v >= 0.005).sort((p, q) => q[1] - p[1]);
    const next = model.silences[(model.silences.indexOf(e) + 1) % model.silences.length];
    return h("section", { class: "block silent" },
      h("h3", {}, "This station went silent"),
      h("p", {}, `No departure and no arrival ${e.ongoing ? `from ${moment(edge(e.start))} to the end of the replay` : `between ${moment(edge(e.start))} and ${moment(edge(e.end))}`} (${duration(e.end - e.start)}). `,
        `Forecasts made ${leadName(model.leads[lead])} ahead still expected `, h("b", {}, count(e.expected[lead])), " movements in that time."),
      h("div", { class: "row" },
        h("button", { class: "primary small", "data-key": "again", onclick: () => act.follow(e) }, "Replay it on the map"),
        h("button", { class: "quiet", "data-key": "next", onclick: () => act.follow(next) }, `Next silent station (${model.silences.indexOf(next) + 1} of ${model.silences.length})`)),
      h("h4", {}, "How long did the forecast keep believing?"),
      chart,
      h("p", { class: "note" }, `Expected movements per 15 minutes, by how far ahead the forecast was made. Dashed: issued before the first empty bin was complete, so the model could not have known. ${duration(later - e.start)} in, the 15-minute forecast expected ${count(lines[0][later], 1)} and the 3-hour forecast ${count(lines[3][later], 1)}.`),
      h("p", { class: "note" }, h("b", {}, "What its feed reported: "), !said.length ? "no snapshot in this part of the replay. " : `${said.map(([k, v]) => `${FEED[k][1]} ${percent(v)} of the time`).join(", ")}. The oldest report was ${e.oldest_report_min < 120 ? `${e.oldest_report_min} minutes` : `${count(e.oldest_report_min / 60)} hours`} old. `,
        `The data do not say why. The model's reliability gate ${model.meta.gate_min === 1 ? "stayed at 100%" : `never fell below ${percent(model.meta.gate_min)}`} this week: it watches the whole network, not one station.`));
  }

  // ---- expected and recorded around the window ---------------------------------------------------------------------------------
  trace(view) {
    const { model, width, act } = this, { place, flow, lead, a, b, detail } = view, { T } = model, x4 = model.series(place, flow, lead);
    const half = Math.max(48, Math.ceil((b - a) * 0.75)), from = Math.max(0, Math.min(T - 2 * half, Math.round((a + b) / 2) - half)), to = Math.min(T, from + 2 * half);
    const tall = 104, axis = 16, strip = 9, x = (k) => ((k - from) / (to - from)) * width, has = (k) => x4.e[k] === x4.e[k], missing = (k) => x4.u[k] > 0;
    let peak = 2;
    for (let k = from; k < to; k++) peak = Math.max(peak, x4.e[k] || 0, x4.all[k] || 0);
    const y = (v) => 6 + (tall - 6) * (1 - v / (peak * 1.05)), base = () => tall, both = (k) => has(k) && !missing(k);
    const gaps = [];
    for (let k = from; k < to; k++) if (missing(k)) gaps.push(s("rect", { x: x(k), width: x(k + 1) - x(k) + 0.3, y: 6, height: tall - 6, fill: "url(#hatch)" }));
    const ticks = [], every = to - from <= 100 ? 24 : to - from <= 200 ? 48 : 96;
    for (let k = from; k < to; k++) {
      const clock = time(model.edge(k)), quarter = Number(clock.slice(0, 2)) * 4 + Number(clock.slice(3)) / 15;
      if (quarter % every === 0 && x(k) < width - 30) ticks.push(s("line", { class: "grid", x1: x(k), x2: x(k), y1: 6, y2: tall }),
        s("text", { class: "tick", x: x(k) + 3, y: tall + 12 }, quarter === 0 ? day(model.edge(k)) : clock));
    }
    const feed = [], states = new Set();
    if (detail) {
      for (let k = from; k < Math.min(to, detail.feed.state.length);) {
        const code = detail.feed.state[k], old = detail.feed.stale[k];
        let j = k;
        while (j < Math.min(to, detail.feed.state.length) && detail.feed.state[j] === code && detail.feed.stale[j] === old) j++;
        const name = model.meta.feed[code];
        states.add(old && name !== "closed" && name !== "none" ? `${name}*` : name);
        feed.push(s("rect", { x: x(k), width: Math.max(0.5, x(j) - x(k)), y: tall + axis + 5, height: strip, fill: FEED[name][0], stroke: name === "empty" ? C.faint : "none", "stroke-width": 0.8, opacity: old && name !== "closed" ? 0.55 : 1 }));
        k = j;
      }
    }
    const tip = h("div", { class: "tip", hidden: true }), cross = s("line", { class: "cross", y1: 6, y2: tall, opacity: 0 });
    const at = (v) => Math.max(from, Math.min(to - 1, Math.floor(from + ((v.clientX - chart.getBoundingClientRect().left) / width) * (to - from))));
    const chart = s("svg", { class: "trace", width, height: tall + axis + (detail ? strip + 7 : 0), role: "img", "aria-label": "Expected and recorded movements per 15 minutes around the window",
      onpointermove: (v) => {
        const k = at(v), known = both(k), t = known && bin(x4.e[k], x4.r[k]);
        cross.setAttribute("x1", x(k + 0.5)); cross.setAttribute("x2", x(k + 0.5)); cross.setAttribute("opacity", 1);
        tip.replaceChildren(h("strong", {}, span(model.edge(k), model.edge(k + 1))), h("span", {}, known ? `Expected ${t.expected}, recorded ${t.recorded}` : missing(k) ? "Record unavailable" : `Recorded ${count(x4.all[k])}, no forecast at this lead`), known && h("span", {}, `Error ${t.error}`));
        tip.hidden = false;
        tip.style.left = `${Math.max(0, Math.min(width - tip.offsetWidth, x(k) + 10))}px`; tip.style.top = `${-tip.offsetHeight + 4}px`;
      },
      onpointerleave: () => { tip.hidden = true; cross.setAttribute("opacity", 0); },
      onclick: (v) => { const k = at(v), w = b - a, start = Math.max(0, Math.min(T - w, k + 1 - w)); act.window(start, start + w); } },
    s("defs", {}, s("pattern", { id: "hatch", width: 5, height: 5, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, s("rect", { width: 1.5, height: 5, fill: C.faint })),
      s("pattern", { id: "dots", width: 4, height: 4, patternUnits: "userSpaceOnUse" }, s("circle", { cx: 2, cy: 2, r: 1, fill: C.faint }))),
    ticks,
    s("path", { d: areaPath(x, (k) => (both(k) ? y(x4.e[k]) : NaN), base, from, to), fill: C.overTint }),
    s("path", { d: areaPath(x, (k) => (both(k) ? y(x4.r[k]) : NaN), base, from, to), fill: C.under }),
    s("path", { d: areaPath(x, (k) => (both(k) ? y(Math.min(x4.e[k], x4.r[k])) : NaN), base, from, to), fill: C.matchSoft }),
    s("path", { d: areaPath(x, (k) => (has(k) || missing(k) ? NaN : y(x4.all[k])), base, from, to), fill: "#e8ebee" }),
    s("path", { d: linePath(x, (k) => (has(k) ? y(x4.e[k]) : NaN), from, to), fill: "none", stroke: C.ring, "stroke-width": 1.4 }),
    gaps, s("line", { class: "axis", x1: 0, x2: width, y1: tall, y2: tall }),
    s("rect", { class: "span", x: x(Math.max(from, a)), width: Math.max(2, x(Math.min(to, b)) - x(Math.max(from, a))), y: 0.75, height: tall - 0.75, rx: 2 }),
    s("text", { class: "tick", x: 2, y: 13 }, `highest ${count(Math.max(...Array.from({ length: to - from }, (_, j) => x4.all[from + j] || 0)))}`), feed, cross);
    const names = [...states].map((k) => { const name = k.replace("*", ""); return h("span", {}, h("i", { class: `feed ${name}` }), FEED[name][1], k !== name && " (report over 24 h old)"); });
    return block("Expected and recorded, every 15 minutes", null, h("div", { class: "holder" }, chart, tip),
      h("p", { class: "legend" }, h("span", {}, h("i", { class: "line" }), "expected"), h("span", {}, h("i", { class: "match" }), "recorded"),
        h("span", {}, h("i", { class: "over" }), "expected, not recorded"), h("span", {}, h("i", { class: "under" }), "recorded, not expected")),
      states.size > 0 && h("p", { class: "legend" }, h("b", {}, "Station feed"), names));
  }

  // ---- four forecasts of the same window ----------------------------------------------------------------------------------------
  leads({ place, flow, lead, a, b }) {
    const { model, act } = this, totals = model.leads.map((_, i) => model.total(place, flow, i, a, b));
    const usable = totals.filter((t) => t.matched), wide = Math.max(90, this.width - 232), most = Math.max(1e-6, ...usable.flatMap((t) => [t.e, t.r])) * 1.02, x = (v) => (v / most) * wide, digits = decimals([most / 1.02]);
    const row = (t, i) => {
      const shown = t.matched ? trio(t.e, t.r, digits) : null, clear = t.matched && this.clear(t.e, t.r), low = Math.min(t.e, t.r), high = Math.max(t.e, t.r), over = t.e > t.r;
      return h("button", { class: "lead", role: "radio", "aria-checked": String(i === lead), "data-key": `lead-${i}`, tabindex: i === lead ? 0 : -1, onclick: () => act.lead(i),
        onkeydown: (e) => { const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key]; if (step) { e.preventDefault(); e.stopPropagation(); act.lead((i + step + model.L) % model.L, true); } } },
      h("span", { class: "name" }, leadName(model.leads[i])),
      s("svg", { width: wide, height: 18, "aria-hidden": "true" }, t.matched && [
        s("rect", { x: 0, y: 4, width: Math.max(0.5, x(low)), height: 10, fill: C.matchSoft }),
        s("rect", { x: x(low), y: 4, width: Math.max(0, x(high) - x(low)), height: 10, fill: over ? (clear ? C.overTint : C.overFaint) : clear ? C.under : C.underPale }),
        s("line", { x1: Math.max(1, x(t.e)), x2: Math.max(1, x(t.e)), y1: 2, y2: 16, stroke: C.ring, "stroke-width": 2 })]),
      h("span", { class: "value" }, shown ? shown.expected : "none"), h("span", { class: "value error" }, shown ? shown.error : ""));
    };
    const recorded = totals[lead].matched ? `Recorded: ${count(totals[lead].r)}. ` : "";
    return block("The same window, forecast earlier or later", `${recorded}Each row uses forecasts made that long before every 15-minute bin ended.`,
      h("div", { class: "leads", role: "radiogroup", "aria-label": "How far ahead the forecast was made" }, h("div", { class: "lead head", "aria-hidden": "true" }, h("span", {}, "Made ahead"), h("span", { style: { width: `${wide}px` } }), h("span", { class: "value" }, "Expected"), h("span", { class: "value" }, "Error")), totals.map(row)));
  }

  // ---- one bin, with its clock, its counts and the status forecast ---------------------------------------------------------------
  exact(view) {
    const { model, act } = this, { place, lead, b, detail } = view, k = b - 1, i = place.index, forecast = model.hasForecast(k, lead);
    const title = "The last bin of the window, exactly";
    if (!forecast) return block(title, `${span(model.edge(k), model.edge(k + 1))}. No forecast made ${leadName(model.leads[lead])} ahead exists for this bin in the replay.`);
    const issued = model.issued(k, lead), row = (name, flow) => {
      const e = model.expected(flow, lead, k, i), r = model.recorded(flow, k, i), t = r < 0 ? { expected: e.toFixed(2), recorded: "unavailable", error: "" } : bin(e, r);
      return h("tr", {}, h("th", { scope: "row" }, name), h("td", {}, t.expected), h("td", {}, t.recorded), h("td", {}, t.error));
    };
    const sameDay = day(issued) === day(model.edge(k));
    return block(title, null,
      h("div", { class: "clock" }, h("div", {}, h("small", {}, "Forecast issued"), h("b", {}, sameDay ? time(issued) : moment(issued))), h("div", { class: "arrow" }, leadName(model.leads[lead])),
        h("div", { class: "target" }, h("small", {}, "15-minute target bin"), h("b", {}, `${time(model.edge(k))}–${time(model.edge(k + 1))}`), h("small", {}, day(model.edge(k))))),
      h("table", {}, h("thead", {}, h("tr", {}, h("td", {}), ["Expected", "Recorded", "Error"].map((t) => h("th", { scope: "col" }, t)))),
        h("tbody", {}, row("Departures", DEPARTURES), row("Arrivals", ARRIVALS))),
      detail ? this.status(view, k, act) : h("p", { class: "note" }, view.failed === i ? "The station's status could not be loaded. Check that the explorer's black window is still open, then open the station again."
        : "Loading the station's status..."));
  }

  status({ lead, detail }, k, act) {
    const { model } = this, o = k + 1 - model.steps[lead], names = model.meta.status, p = detail.prob[o * model.L + lead], seen = detail.observed[k + 1], now = detail.reported[o];
    const best = p.indexOf(Math.max(...p)), tones = ["#ffffff", "#cdd5da", "#5d6b76"];
    return h("div", { class: "status" },
      h("h4", {}, `Station status at ${time(model.edge(k + 1))}`),
      h("div", { class: "bar", role: "img", "aria-label": names.map((n, j) => `${n} ${percent(p[j], 1)}`).join(", ") }, names.map((n, j) => h("i", { style: { "flex-grow": Math.max(0.004, p[j]), background: tones[j] } }))),
      h("dl", {}, names.map((n, j) => h("div", { class: j === best ? "best" : "" }, h("dt", {}, h("i", { style: { background: tones[j] } }), n), h("dd", {}, percent(p[j], 1))))),
      h("p", {}, "Observed: ", h("b", {}, seen < 0 ? "unknown" : names[seen]), `. Status when the forecast was issued: `, h("b", {}, now < 0 ? "unknown" : names[now]), "."),
      h("p", { class: "note" }, "Do not act on these probabilities. On the official test, simply repeating the current status scored higher at all four leads. ",
        h("button", { class: "link", "data-key": "see-test", onclick: () => act.notes("test") }, "See the test")));
  }

  // ---- repeated or isolated? ------------------------------------------------------------------------------------------------------
  otherDays({ place, flow, lead, a, b }) {
    const { model, act } = this, w = b - a;
    if (w > 96) return null;
    const days = [];
    for (let d = -7; d <= 7; d++) {
      const p = a + 96 * d, q = b + 96 * d;
      if (p < 0 || q > model.T) continue;
      const t = model.total(place, flow, lead, p, q);
      if (t.matched && !t.noForecast) days.push({ d, p, q, t, clear: this.clear(t.e, t.r), side: Math.sign(t.e - t.r) });
    }
    const here = days.find((x) => x.d === 0), others = days.filter((x) => x.d !== 0);
    if (!here || !others.length) return null;
    const most = Math.max(1e-6, ...days.flatMap(({ t }) => [t.e, t.r])), scale = 19 / Math.sqrt(most), printed = (t) => trio(t.e, t.r, decimals([most])), alike = others.filter((x) => x.clear && (!here.clear || x.side === here.side)).length;
    const say = here.clear
      ? alike === 0 ? "Isolated: no other day misses clearly in this direction at these hours."
        : alike === others.length ? `Repeated: all ${alike} other days miss clearly in this direction too.`
          : `Partly repeated: ${alike} of the other ${others.length} days miss clearly in this direction too.`
      : `No clear miss here. ${alike === 0 ? "No other day has one" : alike === 1 ? "1 other day has one" : `${alike} other days have one`} at these hours.`;
    return block("The same hours on the other days", say, h("div", { class: "days" }, days.map(({ d, p, q, t, clear }) =>
      h("button", { class: d === 0 ? "day here" : "day", "aria-current": d === 0 ? "true" : null, "data-key": `day-${p}`, title: `Expected ${printed(t).expected}, recorded ${printed(t).recorded}`, onclick: () => act.window(p, q) },
        h("span", {}, weekday(model.edge(p))), glyph(t.e, t.r, scale, clear, 44), h("span", { class: "error" }, printed(t).error)))));
  }

  // ---- where to look next ---------------------------------------------------------------------------------------------------------
  item(i, { e, r }, sub, digits) {
    const { model, act } = this, t = trio(e[i], r[i], digits);
    return h("li", {}, h("button", { "data-key": `go-${i}`, onclick: () => act.select({ kind: "station", index: i }) },
      icon(e[i], r[i], true), h("span", { class: "who" }, h("b", {}, model.stations[i].name), h("small", {}, sub)), h("span", { class: "error" }, t.error, h("small", {}, `${t.expected} → ${t.recorded}`))));
  }

  silentNow({ place, sums, b }) {
    const { model } = this, set = new Set(place.members), list = model.silences.filter((e) => set.has(e.station) && b - 1 >= e.start && b - 1 < e.end);
    if (!list.length) return null;
    list.sort((p, q) => sums.e[q.station] - sums.e[p.station]);
    const digits = decimals(list.flatMap((e) => [sums.e[e.station], sums.r[e.station]]));
    return block(`Silent at ${time(model.edge(b))}`, null, h("ul", { class: "list" }, list.map((e) => this.item(e.station, sums, `silent since ${moment(model.edge(e.start))}`, digits))));
  }

  largest({ place, sums, flow, b, total }) {
    if (!total.matched) return null; // nothing was compared, so there is no miss to rank
    const { model } = this, noun = ["departures", "arrivals", "movements"][flow], found = place.members.filter((i) => this.clear(sums.e[i], sums.r[i]));
    found.sort((p, q) => Math.abs(sums.e[q] - sums.r[q]) - Math.abs(sums.e[p] - sums.r[p]));
    const shown = found.filter((i) => !model.silentAt(i, b - 1)).slice(0, 8), share = found.length / place.members.length, digits = decimals(shown.flatMap((i) => [sums.e[i], sums.r[i]]));
    return block("Largest misses in this window", found.length === 0 ? "No station misses by more than counting noise would explain."
      : `${count(found.length)} of ${count(place.members.length)} stations (${percent(share, share < 0.1 ? 1 : 0)}) miss by more than counting noise. Ranked by ${noun} missed: expected → recorded.`,
    shown.length > 0 && h("ul", { class: "list" }, shown.map((i) => this.item(i, sums, model.areas[model.stations[i].areaIndex].label, digits))));
  }

  downloads({ place, a, b, lead }) {
    const { model } = this, minutes = model.leads[lead];
    return h("p", { class: "downloads" }, h("a", { href: `/export/window.csv?from=${a}&to=${b}&lead=${minutes}`, download: "" }, "All stations in this window (CSV)"),
      place.kind === "station" && h("a", { href: `/export/station/${place.index}.csv`, download: "" }, "This station's whole week (CSV)"));
  }
}
