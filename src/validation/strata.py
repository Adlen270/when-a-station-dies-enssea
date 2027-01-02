"""UM-C2-E: evaluation strata (diagnostic subgroups) added to the fixed C0 populations.

Input-safe strata are computable at the origin t; retrospective strata use information after t and are used ONLY to
slice evaluation (never as model inputs). Station-level definitions are fitted on the fold's training rows.

Origin-level codes, (n_origins, N) int8:
  hour_block   (input-safe)   0 night 0-6, 1 am-peak 6-10, 2 midday 10-16, 3 pm-peak 16-20, 4 evening 20-24 (local time)
  day_type     (input-safe)   0 workday, 1 weekend/holiday
  freshness    (input-safe)   C0 populations.origin_strata codes (le1h, 1to6h, 6to24h, gt24h, missing)
  condition    (input-safe)   C0 codes (open, partial, closed, zero_capacity, unknown)
  closure_phase (input-safe)  0 not reported closed, 1 onset (closed at t, not closed at t-4), 2 ongoing
  distance_ring (input-safe)  distance to the nearest station reported closed at t: 0 itself, 1 <=0.25 km, 2 <=0.5,
                              3 <=1, 4 <=2, 5 >2 km or none
  closure_duration (retrospective) duration class of the reported-closed run containing t: 0 none, 1 <1 h, 2 1-4 h,
                              3 4-24 h, 4 >=24 h (run end observed after t)
Station-level (fold-local): activity_quintile, difficulty (0 other, 1 low-activity, 2 empty-prone, 3 full-prone),
geo_community (Louvain on the training-free distance graph).
Target-level (retrospective): status transition (class at t+h != class at t).
"""

import numpy as np

from ..contract import spec
from ..contract.populations import origin_strata

RINGS = (0.25, 0.5, 1.0, 2.0)
CLOSED = spec.REL_BITS["reported_closed"]


def local_hour(origins, cal):
    """Local (America/New_York) hour at the origin from the UTC grid index and the calendar utc_offset_hours column."""
    lm = 15 * np.asarray(origins, np.int64) + np.round(60 * cal[:, 10]).astype(np.int64)
    return (lm % 1440) // 60


def station_groups(fold_state, distance_adj=None, seed=0):
    st = fold_state
    act_q = st["activity_quintile"]
    er, fr = st["empty_rate"], st["full_rate"]
    diff = np.zeros(len(act_q), np.int8)
    diff[act_q == 0] = 1
    diff[er >= np.quantile(er, 0.9)] = 2
    diff[fr >= np.quantile(fr, 0.9)] = 3
    comm = np.zeros(len(act_q), np.int16)
    if distance_adj is not None:
        import networkx as nx
        G = nx.from_numpy_array(np.asarray(distance_adj, np.float64))
        for c, nodes in enumerate(sorted(nx.community.louvain_communities(G, seed=seed), key=lambda s: -len(s))):
            comm[list(nodes)] = c
    return dict(activity_quintile=act_q, difficulty=diff, geo_community=comm)


def closed_runs(rel_closed):
    """Run length (steps) of the reported-closed run containing each cell (0 when open). rel_closed (T, N) bool."""
    T, N = rel_closed.shape
    out = np.zeros((T, N), np.int32)
    for i in range(N):
        c = rel_closed[:, i]
        if not c.any():
            continue
        e = np.diff(np.concatenate([[0], c.astype(np.int8), [0]]))
        s, f = np.flatnonzero(e == 1), np.flatnonzero(e == -1)
        for a, b in zip(s, f):
            out[a:b, i] = b - a
    return out


def origin_level(d, origins, distance_km, run_len=None):
    origins = np.asarray(origins)
    cal = np.asarray(d.calendar[origins])
    hr = local_hour(origins, cal)
    hb = np.digitize(hr, [6, 10, 16, 20]).astype(np.int8)
    dtp = ((cal[:, 7] > 0.5) | (cal[:, 8] > 0.5)).astype(np.int8)
    fresh, cond = origin_strata(d, origins)
    rel = np.asarray(d.reliability[origins])
    closed = ((rel >> CLOSED) & 1).astype(bool)
    prev = ((np.asarray(d.reliability[np.maximum(origins - 4, 0)]) >> CLOSED) & 1).astype(bool)
    phase = np.where(closed, np.where(prev, 2, 1), 0).astype(np.int8)
    D = np.asarray(distance_km, np.float32)
    ring = np.full(closed.shape, len(RINGS) + 1, np.int8)
    for j in range(len(origins)):
        cj = np.flatnonzero(closed[j])
        if len(cj):
            md = D[:, cj].min(1)
            ring[j] = (1 + np.searchsorted(np.asarray(RINGS), md, side="left")).astype(np.int8)
            ring[j, cj] = 0
    N = closed.shape[1]
    out = dict(hour_block=np.broadcast_to(hb[:, None], (len(origins), N)), day_type=np.broadcast_to(dtp[:, None], (len(origins), N)),
               freshness=fresh, condition=cond, closure_phase=phase, distance_ring=ring)
    if run_len is not None:
        rl = run_len[origins]
        out["closure_duration"] = np.select([rl == 0, rl < 4, rl < 16, rl < 96], [0, 1, 2, 3], 4).astype(np.int8)
    return out


def transitions(d, origins, horizons=spec.HORIZONS):
    """(n_origins, H, N) bool: class at t+h differs from class at t (both known)."""
    origins = np.asarray(origins)
    c0 = np.asarray(d.status_class[origins])
    out = []
    for h in horizons:
        c1 = np.asarray(d.status_class[np.minimum(origins + h, d.T - 1)])
        out.append((c0 >= 0) & (c1 >= 0) & (c0 != c1))
    return np.stack(out, 1)
