// One state, one clock: the map, the week and the panel always show the same place, window and lead.
import { $, h } from "./dom.js";
import { C, glyph, icon } from "./glyph.js";
import { count, day, lead as leadName, moment, span, trio } from "./format.js";
import { CityMap } from "./map.js";
import { ALL, loadModel, surprise } from "./model.js";
import { openNotes } from "./notes.js";
import { Panel } from "./panel.js";
import { Week } from "./week.js";

const PACE = [4, 12, 32]; // 15-minute bins per second: 1, 3 or 8 hours of the week
const calm = matchMedia("(prefers-reduced-motion: reduce)");

function start(model) {
  const T = model.T, buffers = () => ({ e: new Float64Array(model.N), r: new Float64Array(model.N), u: new Float64Array(model.N) });
  const mapSums = buffers(), panelSums = buffers(), areas = { e: new Float64Array(model.areas.length), r: new Float64Array(model.areas.length) };
  const places = {
    city: () => ({ kind: "city", key: "city", name: "Whole network", members: model.everyone }),
    area: (i) => ({ ...model.areas[i], kind: "area", key: `area-${i}`, index: i }),
    station: (i) => ({ kind: "station", key: `station-${i}`, index: i, name: model.stations[i].name, members: [i] }),
  };
  const city = places.city(), first = opening(model, city);
  const state = { ...first, lead: model.leads.indexOf(60), flow: ALL, place: city, speed: 0 };
  let playing = null, waiting = 0;

  // ---- drawing --------------------------------------------------------------------------------------------------------------
  function drawMap(a, b) {
    model.stationSums(state.flow, state.lead, a, b, mapSums);
    areas.e.fill(0); areas.r.fill(0);
    for (const s of model.stations) { areas.e[s.areaIndex] += mapSums.e[s.index]; areas.r[s.areaIndex] += mapSums.r[s.index]; }
    const low = model.steps[state.lead] - 1, covered = Math.min(b, low + model.meta.issues) - Math.max(a, low);
    map.show({ stations: mapSums, areas, hours: Math.max(covered, 0.25) / 4, last: Math.max(0, Math.ceil(b - 1e-6) - 1), playing: Boolean(playing) });
    week.show(a, b);
  }

  function refresh() {
    const { a, b, flow, lead, place } = state, chosen = place.kind === "station" ? place.index : null;
    const view = { ...state, total: model.total(place, flow, lead, a, b), sums: model.stationSums(flow, lead, a, b, panelSums),
      opening: place.kind === "city" && a === first.a && b === first.b && flow === ALL && lead === 2, detail: chosen === null ? null : model.details.get(chosen) };
    panel.render(view);
    week.setSeries(model.series(city, flow, lead), chosen);
    $("#when").replaceChildren(span(model.edge(a), model.edge(b)));
    $("#lead").value = lead; $("#flow").value = flow;
    $("#play").disabled = b - a >= T;
    $("#play").title = b - a >= T ? "Choose a shorter window to play the week" : "";
    for (const button of $("#length").children) button.setAttribute("aria-pressed", String(Number(button.value) === b - a));
    if (!playing) {
      drawMap(a, b);
      const t = view.total, x = trio(t.e, t.r);
      $("#live").textContent = `${place.name}, ${span(model.edge(a), model.edge(b))}. ${t.matched ? `Expected ${x.expected}, recorded ${x.recorded}, error ${x.error}.` : "No matched observation."}`;
    }
    if (chosen !== null && !view.detail && state.failed !== chosen && !model.asked.has(chosen)) {
      const again = () => { if (state.place.index === chosen && state.place.kind === "station") refresh(); };
      model.detail(chosen).then(again, (error) => { console.error(error); state.failed = chosen; again(); });
    }
  }

  // ---- state ------------------------------------------------------------------------------------------------------------------
  const address = () => `#w=${state.a}-${state.b}&lead=${model.leads[state.lead]}&flow=${["departures", "arrivals", "all"][state.flow]}&at=${state.place.key}`;
  let saving = 0;
  function remember(step) {
    clearTimeout(saving);
    if (step) history.pushState(null, "", address());
    else saving = setTimeout(() => history.replaceState(null, "", address()), 250);
  }

  function fromAddress() {
    const q = new URLSearchParams(location.hash.slice(1)), whole = (text) => (/^\d+$/.test(text ?? "") ? Number(text) : NaN);
    const [a, b] = (q.get("w") ?? "").split("-").map(whole), lead = model.leads.indexOf(Number(q.get("lead"))), flow = ["departures", "arrivals", "all"].indexOf(q.get("flow"));
    const [kind, index] = (q.get("at") ?? "city").split("-"), limit = { area: model.areas.length, station: model.N }[kind];
    const good = a >= 0 && b > a && b <= T;
    return { a: good ? a : first.a, b: good ? b : first.b, lead: lead < 0 ? model.leads.indexOf(60) : lead, flow: flow < 0 ? ALL : flow,
      place: whole(index) < limit ? places[kind](whole(index)) : city };
  }

  const act = {
    window(a, b) { pause(); Object.assign(state, { a, b }); refresh(); remember(); },
    lead(i, focus) { state.lead = i; refresh(); remember(); if (focus) $(`[data-key="lead-${i}"]`)?.focus({ preventScroll: true }); },
    select(target, options) {
      const place = target.kind === "city" ? city : places[target.kind](target.index), fromPanel = $("#panel").contains(document.activeElement);
      if (place.key === state.place.key) return map.focus(place, options);
      Object.assign(state, { place, failed: null }); // opening a station again also retries its status
      refresh();
      if (fromPanel) $("#panel h2").focus({ preventScroll: true });
      map.focus(place, options);
      remember(true);
    },
    // Watch a silence: start one hour before it, slide a one-hour window through its first six hours.
    follow(e) {
      pause();
      const a = Math.max(0, Math.min(T - 4, e.start - 4));
      Object.assign(state, { a, b: a + 4, flow: ALL, place: places.station(e.station) });
      refresh();
      map.focus(state.place);
      remember(true);
      const lastForecast = model.steps[state.lead] - 1 + model.meta.issues;
      waiting = setTimeout(() => play(Math.min(e.end, e.start + 24, lastForecast), 0), calm.matches ? 400 : 1300);
    },
    notes: (tab) => { pause(); openNotes($("#notes"), model, tab); },
  };

  // ---- playback -----------------------------------------------------------------------------------------------------------------
  function play(until = T, speed = state.speed) {
    clearTimeout(waiting);
    const w = state.b - state.a;
    if (state.b >= T) Object.assign(state, { a: 0, b: w });
    if (w >= T) return;
    playing = { at: state.a, end: Math.max(state.a + 1, until - w), then: performance.now(), pace: PACE[speed], width: w };
    button(true);
    requestAnimationFrame(frame);
  }

  function frame(now) {
    if (!playing) return;
    const p = playing;
    p.at = Math.min(p.end, p.at + (Math.max(0, Math.min(120, now - p.then)) / 1000) * p.pace); // a first frame can predate the click
    p.then = now;
    const a = Math.floor(p.at + 1e-9);
    if (a !== state.a && (now - (p.read ?? 0) > 110 || p.at >= p.end)) { // the panel re-reads whole bins, at most nine times a second
      Object.assign(state, { a, b: a + p.width });
      p.read = now;
      refresh();
    }
    calm.matches ? drawMap(state.a, state.b) : drawMap(p.at, p.at + p.width);
    if (p.at >= p.end) pause();
    else requestAnimationFrame(frame);
  }

  function pause() {
    clearTimeout(waiting);
    if (!playing) return;
    const a = Math.min(playing.end, Math.round(playing.at)), w = playing.width;
    playing = null;
    Object.assign(state, { a, b: a + w });
    button(false);
    refresh();
    remember();
  }

  function button(on) {
    $("#play").setAttribute("aria-pressed", String(on));
    $("#play path").setAttribute("d", on ? "M1 1h3.5v10H1zM7.5 1H11v10H7.5z" : "M2 1l9 5-9 5z");
    $("#play span").textContent = on ? "Pause" : "Play the week";
  }

  // ---- page ----------------------------------------------------------------------------------------------------------------------
  const map = new CityMap($("#map"), model, { pick: (target) => act.select(target), describe });
  const week = new Week($("#week"), model, { change: (a, b) => act.window(a, b), begin: pause, follow: act.follow });
  const panel = new Panel($("#panel"), model, act);

  function describe(target) {
    const isArea = target.kind === "area", sums = isArea ? areas : mapSums, e = sums.e[target.index], r = sums.r[target.index], x = trio(e, r);
    const silence = !isArea && model.silentAt(target.index, Math.max(0, state.b - 1)), gone = !isArea && e === 0 && r === 0 && mapSums.u[target.index] > 0;
    const name = isArea ? model.areas[target.index].name : model.stations[target.index].name;
    return [h("strong", {}, name), h("span", {}, gone ? "Record unavailable in this window" : `Expected ${x.expected}, recorded ${x.recorded}`), !gone && h("span", {}, `Error ${x.error}`),
      silence && h("span", {}, `Silent since ${moment(model.edge(silence.start))}`), isArea && h("span", { class: "dim" }, `${model.areas[target.index].members.length} stations. Click to open.`)].filter(Boolean);
  }

  function key() {
    // The reference circle always fits the same box: the legend's height sets the map's height, which must not depend on the zoom.
    const area = map.level === "area", scale = map.scale(map.level), box = 28;
    const sample = (area ? [500, 200, 100] : [20, 10, 5]).find((n) => scale * Math.sqrt(n) <= box / 2 - 1) ?? (area ? 100 : 5);
    const line = (mark, text) => h("li", {}, mark, h("span", {}, text));
    const size = glyph(0, sample, scale, false, box);
    size.firstChild.setAttribute("fill", "none"); size.firstChild.setAttribute("stroke", C.soft); size.firstChild.setAttribute("stroke-width", 1.2);
    $("#key").replaceChildren(
      line(glyph(12, 5, 3.3, true, box), "fewer than expected"), line(glyph(5, 12, 3.3, true, box), "more than expected"),
      line(glyph(8, 0, 2.6, true, box), area ? "station gone silent" : "nothing recorded"),
      line(size, `${count(sample)} an hour, per ${area ? "neighbourhood" : "station"}`));
  }
  map.map.on("zoomend", key);

  $("#lead").replaceChildren(...model.leads.map((m, i) => h("option", { value: i }, `${leadName(m)} ahead`)));
  $("#lead").addEventListener("change", (e) => act.lead(Number(e.target.value)));
  $("#flow").addEventListener("change", (e) => { state.flow = Number(e.target.value); refresh(); remember(); });
  $("#length").append(...[[1, "15 min"], [4, "1 h"], [8, "2 h"], [24, "6 h"], [96, "1 day"], [T, "Week"]].map(([bins, text]) => h("button", { value: bins, onclick: () => {
    const middle = (state.a + state.b) / 2, a = Math.max(0, Math.min(T - bins, Math.round(middle - bins / 2)));
    act.window(a, a + bins);
  } }, text)));
  $("#play").addEventListener("click", () => (playing ? pause() : play()));
  $("#speed").addEventListener("click", () => {
    state.speed = (state.speed + 1) % PACE.length;
    speedLabel();
    if (playing) playing.pace = PACE[state.speed];
  });
  function speedLabel() {
    const hours = PACE[state.speed] / 4;
    $("#speed").textContent = `${hours} h/s`;
    $("#speed").setAttribute("aria-label", `Speed: ${hours} ${hours === 1 ? "hour" : "hours"} of the week per second. Change.`);
  }
  speedLabel();
  for (const b of document.querySelectorAll("[data-notes]")) b.addEventListener("click", () => act.notes(b.dataset.notes));
  $("#notes").addEventListener("click", (e) => { if (e.target === e.currentTarget) e.currentTarget.close(); });
  $("#period").textContent = `${day(model.edge(0)).slice(4)} to ${day(model.edge(T)).slice(4)} 2025`;
  search(model, places, act);

  document.addEventListener("keydown", (e) => {
    if ($("#notes").open || e.ctrlKey || e.metaKey || e.altKey || e.target.matches("input, select")) return;
    if (e.key === " " && !e.target.closest("button, [role=button], a, summary")) { e.preventDefault(); playing ? pause() : play(); }
    if (e.key === "Escape" && state.place.kind !== "city") {
      act.select(state.place.kind === "station" ? { kind: "area", index: model.stations[state.place.index].areaIndex } : { kind: "city" });
      $("#panel h2")?.focus({ preventScroll: true });
    }
  });
  addEventListener("popstate", () => { pause(); Object.assign(state, fromAddress()); refresh(); map.focus(state.place); });
  let settle = 0;
  addEventListener("resize", () => { clearTimeout(settle); settle = setTimeout(refresh, 120); });

  Object.assign(state, fromAddress());
  refresh();
  key();
  if (state.place.kind !== "city") map.focus(state.place, { fly: false });
  history.replaceState(null, "", address());
  document.body.classList.add("ready");
  window.explorer = { model, state, map, week, act, play, pause, isPlaying: () => Boolean(playing), surprise }; // used by the browser checks
}

// The first view is chosen by a rule, not by hand: the two hours with the largest network-wide miss, all movements, one hour ahead.
function opening(model, city) {
  const { e, r } = model.series(city, ALL, model.leads.indexOf(60)), w = 8;
  let best = 0, most = -1;
  for (let a = 0; a + w <= model.T; a++) {
    let gap = 0;
    for (let k = a; k < a + w; k++) gap += e[k] - r[k];
    if (Math.abs(gap) > most) { most = Math.abs(gap); best = a; }
  }
  return { a: best, b: best + w };
}

function search(model, places, act) {
  const input = $("#find"), list = $("#found"), plain = (text) => text.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "").replaceAll("&", " ").replace(/[^a-z0-9]+/g, " ").trim();
  const entries = [...model.areas.map((a) => ({ kind: "area", index: a.index, name: a.name, sub: `Neighbourhood, ${a.members.length} stations` })),
    ...model.stations.map((s) => ({ kind: "station", index: s.index, name: s.name, sub: model.areas[s.areaIndex].label + (model.silenceOf.has(s.index) ? ", went silent this week" : "") }))]
    .map((x) => ({ ...x, words: ` ${plain(x.name)}` }));
  let found = [], at = 0;
  const close = () => { list.hidden = true; input.setAttribute("aria-expanded", "false"); input.removeAttribute("aria-activedescendant"); };
  const choose = (x) => { close(); input.value = ""; input.blur(); act.select({ kind: x.kind, index: x.index }); $("#panel h2")?.focus({ preventScroll: true }); };
  const mark = () => {
    [...list.children].forEach((li, i) => li.setAttribute("aria-selected", String(i === at)));
    list.children[at]?.scrollIntoView({ block: "nearest" });
    input.setAttribute("aria-activedescendant", found.length ? `found-${at}` : "");
  };
  const look = () => {
    const words = plain(input.value).split(" ").filter(Boolean);
    if (!words.length) return close();
    const hits = entries.filter((x) => words.every((w) => x.words.includes(` ${w}`)));
    const exact = plain(input.value);
    hits.sort((p, q) => (q.words === ` ${exact}`) - (p.words === ` ${exact}`) || q.words.startsWith(` ${exact}`) - p.words.startsWith(` ${exact}`));
    found = hits.slice(0, 40); at = 0;
    list.replaceChildren(...(found.length ? found.map((x, i) => h("li", { id: `found-${i}`, role: "option", onpointerdown: (e) => { e.preventDefault(); choose(x); } },
      x.kind === "station" && model.silenceOf.has(x.index) ? icon(1, 0, true, 14) : h("i", { class: x.kind }), h("span", {}, x.name), h("small", {}, x.sub)))
      : [h("li", { class: "none" }, "No station or neighbourhood with that name in this study")]));
    list.hidden = false; input.setAttribute("aria-expanded", "true"); mark();
  };
  input.addEventListener("input", look);
  input.addEventListener("focus", look);
  input.addEventListener("blur", close);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { input.value = ""; close(); input.blur(); }
    if (list.hidden || !found.length) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); at = (at + (e.key === "ArrowDown" ? 1 : -1) + found.length) % found.length; mark(); }
    if (e.key === "Enter") { e.preventDefault(); choose(found[at]); }
  });
}

loadModel().then(start).catch((error) => {
  console.error(error);
  $("#panel").replaceChildren(h("p", { class: "loading" }, "The replay could not be loaded. Close the explorer's black window and open the dashboard again."), h("p", { class: "note" }, String(error.message ?? error)));
});
