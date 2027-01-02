// The two reference pages: the official test (a separate evidence source) and how to read the explorer.
import { h, s } from "./dom.js";
import { C, glyph } from "./glyph.js";
import { count, duration, lead as leadName, moment, percent } from "./format.js";

const VERDICT = {
  meaningfully_beneficial: "better", meaningfully_harmful: "worse", practically_equivalent: "practically equal", inconclusive: "inconclusive",
};
// Shapes, not hues: orange and blue only ever mean the sign of an error.
const MARK = {
  A3: (x) => s("circle", { cx: x, cy: 8, r: 5, fill: C.ink }), B09: (x) => s("circle", { cx: x, cy: 8, r: 4, fill: "#fff", stroke: C.ink, "stroke-width": 1.8 }),
  B02: (x) => s("path", { d: `M${x - 5},8L${x},3L${x + 5},8L${x},13Z`, fill: C.match }), B05: (x) => s("path", { d: `M${x},3.5V12.5`, stroke: C.faint, "stroke-width": 2.5 }),
};
const sample = (m) => s("svg", { width: 12, height: 16, "aria-hidden": "true" }, MARK[m](6));

function strip(values, low, high) {
  const w = 150, x = (v) => 6 + ((v - low) / (high - low)) * (w - 12);
  return s("svg", { width: w, height: 16, "aria-hidden": "true" }, s("line", { x1: 0, x2: w, y1: 8, y2: 8, stroke: C.line }),
    Object.entries(values).reverse().map(([m, v]) => MARK[m](x(v))));
}

function scoreTable(model, task, models, best, versus, caption) {
  const { scores, verdicts, models: names } = model.meta.official, all = models.flatMap((m) => scores[task][m]);
  const low = Math.min(...all), high = Math.max(...all);
  return h("table", { class: "scores" }, h("caption", {}, caption),
    h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Made ahead"), h("td", {}), models.map((m) => h("th", { scope: "col" }, sample(m), names[m])),
      versus.map((m) => h("th", { scope: "col", class: "verdict-col" }, `RASP-Net vs ${names[m]}`)))),
    h("tbody", {}, model.leads.map((minutes, i) => {
      const row = Object.fromEntries(models.map((m) => [m, scores[task][m][i]])), top = best(...Object.values(row));
      return h("tr", {}, h("th", { scope: "row" }, leadName(minutes)), h("td", {}, strip(row, low, high)),
        models.map((m) => h("td", { class: row[m] === top ? "best" : "" }, row[m].toFixed(4))), versus.map((m) => h("td", { class: "verdict-col" }, VERDICT[verdicts[task][m][i]])));
    })));
}

function test(model) {
  const o = model.meta.official;
  if (!o) return [h("h2", {}, "Official test"), h("p", {}, "The archived result files are not in this copy of the project.")];
  const gains = ["departures", "arrivals"].flatMap((t) => o.scores[t].A3.map((v, i) => 1 - v / o.scores[t].B09[i]));
  const status = o.scores.status, wins = status.B02.filter((v, i) => v > status.A3[i]).length, favour = o.verdicts.status.B02.filter((v) => v === "meaningfully_beneficial").length;
  return [
    h("h2", {}, `Official test, ${o.period}`),
    h("p", { class: "banner" }, "A separate result, not the week on the map. The test was opened once, after the model had been chosen."),
    h("h3", {}, "Movements: no conclusive gain over the GRU"),
    h("p", {}, `RASP-Net's error is ${percent(Math.min(...gains), 1)} to ${percent(Math.max(...gains), 1)} lower than the GRU's, but all eight registered comparisons are inconclusive. It is clearly better than persistence and the seasonal profile.`),
    scoreTable(model, "departures", ["A3", "B09", "B02", "B05"], Math.min, ["B09"], "Departures: mean absolute error per station and 15-minute bin, lower is better"),
    scoreTable(model, "arrivals", ["A3", "B09", "B02", "B05"], Math.min, ["B09"], "Arrivals: mean absolute error per station and 15-minute bin, lower is better"),
    h("h3", {}, "Station status: no gain over repeating the present"),
    h("p", {}, `Persistence, which only repeats the current status, scores higher than RASP-Net at ${wins === 4 ? "all four leads" : `${wins} of 4 leads`}, and ${favour === 0 ? "none" : favour} of the four registered comparisons favours RASP-Net. That is why the explorer never colours the map by empty or full probability.`),
    scoreTable(model, "status", ["A3", "B09", "B02"], Math.max, ["B02", "B09"], "Empty, normal or full: macro-F1, higher is better"),
    h("h3", {}, "Two cautions"),
    h("p", {}, "An exploratory check after the test found that rounding forecasts to whole trips lowers MAE by roughly 11 to 12% and raises RMSE by roughly 3 to 4%. The scores above are the official, unrounded ones, and the explorer never rounds before adding or subtracting."),
    h("p", {}, "RASP-Net uses no map of the network, and its reliability gate reacts to gaps in the whole feed. Forecasting one station's outage remains unresolved in this study."),
    h("p", { class: "note" }, `Read from the sealed files in ${o.source}. Verdicts are the registered ones (block bootstrap, joint rule).`),
  ];
}

function method(model) {
  const { meta } = model, rule = meta.silent_rule, noise = meta.noise, end = model.edge(model.T);
  const example = (e, r, clear, title, text) => h("li", {}, glyph(e, r, 4.4, clear, 48), h("p", {}, h("b", {}, title), " ", text));
  const range = (rows) => `${rows[0].mae.toFixed(2)} to ${rows.at(-1).mae.toFixed(2)}`;
  return [
    h("h2", {}, "How to read this"),
    h("h3", {}, "The circle"),
    h("ul", { class: "examples" },
      example(22, 9, true, "Orange gap: positive error.", "The model expected more than was recorded."),
      example(9, 22, true, "Blue rim: negative error.", "More was recorded than the model expected."),
      example(20, 0, true, "Empty ring.", "Movements were expected and none was recorded."),
      example(18, 14, false, "Pale colour.", "The gap is small enough to be counting noise.")),
    h("p", {}, "The ring's area is what the model expected, the disc's area is what was recorded, both per hour. Error always means forecast minus recorded. A small white dot only marks where a quiet station stands."),
    h("h3", {}, "The clock"),
    h("div", { class: "clock wide" }, h("div", {}, h("small", {}, "Forecast issued"), h("b", {}, "12:00")), h("div", { class: "arrow" }, "1 hour"), h("div", { class: "target" }, h("small", {}, "15-minute target bin"), h("b", {}, "12:45–13:00"))),
    h("p", {}, "A forecast made one hour ahead is about the single 15-minute bin that ends one hour later. It is not a total for that hour. A window on the timeline adds up its bins, each with the forecast issued that long before the bin ended."),
    h("h3", {}, "The rules behind the highlights"),
    h("p", {}, h("b", {}, "Clear miss. "), `Counts vary by chance even when a forecast is right. A miss is drawn in full colour when it is larger than a Poisson count around the forecast would normally give (deviance residual beyond ${noise.threshold}). In ${duration(noise.bins)} windows of this week, chance alone would flag ${percent(noise.chance, 1)} of stations; the record flags ${percent(noise.recorded, 1)}. This is a screening rule, not a confidence interval.`),
    h("p", {}, h("b", {}, "Silent station. "), `No departure and no arrival for ${duration(rule.min_bins)} or more, while forecasts made one hour ahead still expected at least ${rule.min_expected} movements. ${model.silences.length} stations qualify. With ${duration(12)} or more it would be ${rule.if_3_hours}; with at least 15 expected movements, ${rule.if_expected_15}. The rule looks back over the whole week, so it describes the past and is not an alarm.`),
    h("p", {}, h("b", {}, "Movements. "), "One bike leaving or arriving. A trip across the network counts twice, once at each end; choose departures or arrivals to count it once."),
    h("p", {}, h("b", {}, "Unavailable data. "), meta.unavailable === 0 ? "Every departure and arrival count of this week is available. An unavailable count would be hatched and left out of every sum, never treated as zero. The status feed does have gaps, drawn as dots." : `${count(meta.unavailable)} counts are unavailable. They are hatched and left out of every sum, never treated as zero.`),
    h("h3", {}, "Where the numbers come from"),
    h("p", {}, `The map, the timeline and the panel replay forecasts of the frozen RASP-Net for ${moment(model.edge(0))} to ${moment(end)} (New York time), 2025. The week belongs to the development period in which models were compared, so it is not a test: its own mean absolute error is ${range(meta.scores.departures)} for departures and ${range(meta.scores.arrivals)} for arrivals. The official test is a separate page.`),
    h("p", { class: "note" }, `Replay file SHA-256 ${meta.source.replay_sha256.slice(0, 16)}…, checked at start. Checkpoints match the freeze manifest: ${meta.source.frozen ? "yes" : "no"}.`),
    h("h3", {}, "What it cannot tell you"),
    h("p", {}, "Why a station went silent, which route a bike took, what is happening now, or how many bikes to move. The replay holds no weather, events or reasons for closures."),
    h("h3", {}, "Data and map credits"),
    h("p", {}, "Trips: Citi Bike trip histories. Station status: collected by ", h("a", { href: "https://citybik.es", target: "_blank", rel: "noopener" }, "CityBikes (citybik.es)"), "."),
    h("p", { class: "note" }, "Neighbourhoods: NYC Department of City Planning, 2020 Neighborhood Tabulation Areas. Surrounding land: US Census Bureau. Streets, shown only when zoomed in: OpenStreetMap contributors. Map library: Leaflet."),
  ];
}

export function openNotes(dialog, model, tab) {
  const pages = { test: ["Official test", test], method: ["How to read this", method] };
  const chosen = () => dialog.querySelector('[aria-selected="true"]'), show = (name) => {
    dialog.replaceChildren(
      h("div", { class: "tabs", role: "tablist" }, Object.entries(pages).map(([k, [title]]) => h("button", { role: "tab", "aria-selected": String(k === name), onclick: () => { show(k); chosen().focus(); } }, title)),
        h("button", { class: "close", "aria-label": "Close", onclick: () => dialog.close() }, "×")),
      h("article", { role: "tabpanel" }, pages[name][1](model)));
    dialog.scrollTop = 0;
  };
  show(tab);
  if (!dialog.open) dialog.showModal();
  chosen().focus();
}
