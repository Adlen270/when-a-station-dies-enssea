// The replay in the browser: decodes the arrays once, then answers "what was expected and recorded in this window?" for any place.
export const DEPARTURES = 0, ARRIVALS = 1, ALL = 2;
const KEEP = 3, KEEP_DETAILS = 40; // cumulative tables (about 12 MB each) and station details kept in memory

function halfTable() {
  const table = new Float32Array(65536);
  for (let i = 0; i < 65536; i++) {
    const sign = i & 0x8000 ? -1 : 1, exponent = (i >> 10) & 31, fraction = i & 1023;
    table[i] = sign * (exponent === 0 ? fraction * 2 ** -24 : exponent === 31 ? (fraction ? NaN : Infinity) : (1 + fraction / 1024) * 2 ** (exponent - 15));
  }
  return table;
}

// One quiet retry: a browser short of memory sometimes drops a request.
async function fetched(url, kind) {
  for (let again = true; ; again = false) {
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`${url} answered ${response.status}`);
      return await response[kind]();
    } catch (error) {
      if (!again) throw error;
      await new Promise((go) => setTimeout(go, 1000));
    }
  }
}

export async function loadModel() {
  const [meta, expected, recorded, land, around] = await Promise.all([
    fetched("/api/meta", "json"), fetched("/api/expected", "arrayBuffer"), fetched("/api/recorded", "arrayBuffer"),
    fetched("/geo/neighbourhoods.geojson", "json"), fetched("/geo/surroundings.geojson", "json"),
  ]);
  return new Model(meta, new Uint16Array(expected), new Int16Array(recorded), land, around);
}

export class Model {
  constructor(meta, expected, recorded, land, around) {
    Object.assign(this, { meta, land, around, T: meta.bins, N: meta.stations.length, L: meta.leads.length, leads: meta.leads, steps: meta.steps });
    this.stations = meta.stations.map((station, index) => ({ ...station, index }));
    this.half = halfTable();
    this.raw = expected;
    this.count = recorded;
    this.areas = Object.entries(meta.areas).map(([code, p], index) => ({ ...p, code, index, members: [] }));
    const byCode = new Map(this.areas.map((a) => [a.code, a]));
    for (const station of this.stations) {
      station.areaIndex = byCode.get(station.area).index;
      this.areas[station.areaIndex].members.push(station.index);
    }
    for (const a of this.areas) {
      a.lat = a.members.reduce((t, i) => t + this.stations[i].lat, 0) / a.members.length;
      a.lon = a.members.reduce((t, i) => t + this.stations[i].lon, 0) / a.members.length;
    }
    this.silences = meta.silences;
    this.silenceOf = new Map(this.silences.map((e) => [e.station, e]));
    this.everyone = this.stations.map((station) => station.index);
    this.tables = new Map();
    this.seriesCache = new Map();
    this.details = new Map();
    this.asked = new Set();
  }

  // Time of bin edges: bin k runs from edge(k) to edge(k + 1).
  edge(k) { return this.meta.t0 + this.meta.bin * k; }
  issued(k, lead) { return this.edge(k + 1) - 60 * this.leads[lead]; }
  hasForecast(k, lead) { return k >= this.steps[lead] - 1 && k < this.steps[lead] - 1 + this.meta.issues; }

  // Expected movements for one station and bin; NaN when no forecast exists at this lead.
  expected(flow, lead, k, i) {
    const at = (f) => this.half[this.raw[((f * this.L + lead) * this.T + k) * this.N + i]];
    return flow === ALL ? at(0) + at(1) : at(flow);
  }

  // Recorded movements; -1 when the observation is unavailable (never shown as zero).
  recorded(flow, k, i) {
    const at = (f) => this.count[(f * this.T + k) * this.N + i];
    if (flow !== ALL) return at(flow);
    return at(0) < 0 || at(1) < 0 ? -1 : at(0) + at(1);
  }

  // Running totals over matched station-bins (forecast exists AND count recorded), for fast sums over any window.
  table(flow, lead) {
    const key = flow * 10 + lead;
    let t = this.tables.get(key);
    if (!t) {
      const { T, N } = this;
      t = { e: new Float64Array((T + 1) * N), r: new Int32Array((T + 1) * N), u: new Uint16Array((T + 1) * N) };
      for (let k = 0, i = 0; k < T; k++) {
        for (let n = 0; n < N; n++, i++) {
          const e = this.expected(flow, lead, k, n), r = this.recorded(flow, k, n), matched = e === e && r >= 0;
          t.e[i + N] = t.e[i] + (matched ? e : 0);
          t.r[i + N] = t.r[i] + (matched ? r : 0);
          t.u[i + N] = t.u[i] + (e === e && r < 0 ? 1 : 0);
        }
      }
    }
    this.tables.delete(key);
    this.tables.set(key, t);
    if (this.tables.size > KEEP) this.tables.delete(this.tables.keys().next().value);
    return t;
  }

  // Sums for every station over [from, to); fractional edges interpolate, which only smooths the animation between bins.
  stationSums(flow, lead, from, to, out) {
    const { N, T } = this, { e, r, u } = this.table(flow, lead);
    const cut = (x) => { const k = Math.min(T, Math.max(0, x)), low = Math.min(T - 1, Math.floor(k)); return [low * N, k - low]; };
    const [a, fa] = cut(from), [b, fb] = cut(to);
    for (let i = 0; i < N; i++) {
      const sum = (x) => x[b + i] + fb * (x[b + N + i] - x[b + i]) - x[a + i] - fa * (x[a + N + i] - x[a + i]);
      out.e[i] = sum(e); out.r[i] = sum(r); out.u[i] = sum(u);
    }
    return out;
  }

  // Per-bin totals of a place over matched station-bins; e is NaN where this lead has no forecast.
  series(place, flow, lead) {
    const key = `${place.key}|${flow}|${lead}`;
    let out = this.seriesCache.get(key);
    if (!out) {
      const { T } = this;
      out = { e: new Float64Array(T).fill(NaN), r: new Float64Array(T), u: new Uint16Array(T), all: new Float64Array(T) };
      for (let k = 0; k < T; k++) {
        const forecast = this.hasForecast(k, lead);
        let e = 0, r = 0, all = 0, u = 0;
        for (const i of place.members) {
          const y = this.recorded(flow, k, i);
          if (y < 0) { u++; continue; }
          all += y;
          if (forecast) { e += this.expected(flow, lead, k, i); r += y; }
        }
        if (forecast) out.e[k] = e;
        out.r[k] = r; out.u[k] = u; out.all[k] = u === place.members.length ? NaN : all;
      }
      if (this.seriesCache.size > 160) this.seriesCache.clear();
      this.seriesCache.set(key, out);
    }
    return out;
  }

  // Totals of a place over whole bins [a, b).
  total(place, flow, lead, a, b) {
    const x = this.series(place, flow, lead), out = { e: 0, r: 0, matched: 0, unavailable: 0, noForecast: 0, bins: b - a };
    for (let k = a; k < b; k++) {
      if (x.e[k] !== x.e[k]) { out.noForecast++; continue; }
      out.unavailable += x.u[k];
      if (x.u[k] === place.members.length) continue;
      out.matched++; out.e += x.e[k]; out.r += x.r[k];
    }
    return out;
  }

  silentAt(i, k) {
    const e = this.silenceOf.get(i);
    return e && k >= e.start && k < e.end ? e : null;
  }

  // Status forecasts, observed status and feed state of one station, fetched when it is opened. Never asks twice at the same time.
  async detail(i) {
    this.asked.add(i);
    try {
      this.details.set(i, await fetched(`/api/station/${i}`, "json"));
      if (this.details.size > KEEP_DETAILS) this.details.delete(this.details.keys().next().value);
    } finally { this.asked.delete(i); }
  }
}

// Signed Poisson deviance residual, positive when the forecast is above the record. Same rule as app/explorer.py.
export function surprise(e, r) {
  const m = Math.max(e, 1e-9);
  return Math.sign(m - r) * Math.sqrt(Math.max(0, 2 * ((r > 0 ? r * Math.log(r / m) : 0) - (r - m))));
}
