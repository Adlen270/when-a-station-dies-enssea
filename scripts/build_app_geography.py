"""Rebuild the explorer's bundled geography from official downloads (map orientation only; never used by the models).

    python scripts/build_app_geography.py --download work/geo          # fetches three public files, then builds app/geo/

Outputs
    app/geo/neighbourhoods.geojson          NYC DCP 2020 Neighborhood Tabulation Areas, simplified; shared borders stay shared
    app/geo/surroundings.geojson            land around the city (US Census county outlines), clipped to the map's working area
    app/geo/station_neighbourhoods.csv      station id -> NTA code, decided on the ORIGINAL (unsimplified) polygons
"""

import argparse
import csv
import json
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NTA_URL = "https://data.cityofnewyork.us/resource/9nt8-h7nd.geojson?$limit=500"
COUNTY_URL = "https://tigerweb.geo.census.gov/arcgis/rest/services/Generalized_ACS2023/State_County/MapServer/11/query"
SCALE = np.array([84390.0, 111050.0])               # metres per degree of longitude / latitude at 40.72 N
TOLERANCE_M, MIN_AREA_M2 = 8.0, 4000.0
WORKING_AREA = (-74.60, 40.35, -73.40, 41.10)       # west, south, east, north
KINDS = {"0": "residential", "9": "park", "7": "cemetery", "8": "airport"}
LABELS = {                                          # short map labels where the first part of the official name is ambiguous
    "MN0801": "Lenox Hill", "MN0802": "Carnegie Hill", "MN0803": "Yorkville", "MN0701": "Lincoln Square",
    "MN0702": "Upper West Side", "BK0301": "Bed-Stuy (West)", "BK0302": "Bed-Stuy (East)", "MN0101": "Financial District",
    "MN0604": "Turtle Bay", "MN0603": "Murray Hill", "MN0501": "Flatiron", "QN0101": "Ditmars", "QN0104": "Astoria (East)",
    "MN0601": "Stuyvesant Town", "BK0902": "Prospect Lefferts", "QN0571": "Mount Olivet", "QN0271": "Calvary Cemetery",
}


def fetch(url, path):
    if not path.exists():
        with urllib.request.urlopen(url, timeout=120) as r:
            path.write_bytes(r.read())
    return json.loads(path.read_text(encoding="utf-8"))["features"]


def county_url(state):
    return COUNTY_URL + "?" + urllib.parse.urlencode(dict(where=f"STATE='{state}'", outFields="NAME,STATE,COUNTY", outSR="4326",
                                                          returnGeometry="true", geometryPrecision="5", f="geojson"))


def area(ring):
    x, y = (np.asarray(ring) * SCALE).T
    return 0.5 * abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))


def inside(ring, points):
    """Even-odd rule for many points against one closed ring."""
    x, y = points.T
    hit = np.zeros(len(points), bool)
    for (x0, y0), (x1, y1) in zip(ring[:-1], ring[1:]):
        if y0 != y1:
            hit ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return hit


def owners(multipolygons, points):
    """Index of the multipolygon containing each point; fails unless every point lies in exactly one."""
    owner, count = np.full(len(points), -1), np.zeros(len(points), int)
    for i, polygons in enumerate(multipolygons):
        for polygon in polygons:
            hit = inside(polygon[0], points)
            for hole in polygon[1:]:
                hit &= ~inside(hole, points)
            owner[hit] = i
            count += hit
    if (count != 1).any():
        raise SystemExit(f"STOP: {(count != 1).sum()} stations are not in exactly one neighbourhood")
    return owner


def simplify(line, tolerance):
    """Douglas-Peucker in metres; end points are kept."""
    q = np.asarray(line, float) * SCALE
    keep = np.zeros(len(line), bool)
    keep[[0, -1]] = True
    stack = [(0, len(line) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d, v = q[b] - q[a], q[a + 1:b] - q[a]
        n = d @ d
        t = np.clip(v @ d / n, 0, 1) if n else np.zeros(len(v))
        gap = np.hypot(*(v - t[:, None] * d).T)
        i = int(gap.argmax())
        if gap[i] > tolerance:
            keep[a + 1 + i] = True
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return [line[i] for i in np.flatnonzero(keep)]


def simplify_shared(multipolygons, tolerance, min_area):
    """Split rings where the set of touching neighbourhoods changes and simplify each border once, so outlines still meet."""
    point = lambda p: (round(p[0], 6), round(p[1], 6))
    shapes = [[[[point(p) for p in ring] for ring in polygon] for polygon in polygons] for polygons in multipolygons]
    touching = defaultdict(set)
    for i, polygons in enumerate(shapes):
        for polygon in polygons:
            for ring in polygon:
                for p in ring:
                    touching[p].add(i)
    cache, result = {}, []

    def reduce_ring(ring):
        ring = ring[:-1]
        n = len(ring)
        nodes = [k for k in range(n) if touching[ring[k]] != touching[ring[k - 1]] or touching[ring[k]] != touching[ring[(k + 1) % n]]]
        nodes = nodes or [min(range(n), key=lambda k: ring[k])]
        out = []
        for a, b in zip(nodes, nodes[1:] + [nodes[0] + n]):
            arc = [ring[k % n] for k in range(a, b + 1)]
            forward = arc[0] <= arc[-1] if arc[0] != arc[-1] else arc[1] <= arc[-2]
            key = tuple(arc if forward else arc[::-1])
            if key not in cache:
                cache[key] = simplify(list(key), tolerance)
            out += (cache[key] if forward else cache[key][::-1])[:-1]
        return [[round(x, 5), round(y, 5)] for x, y in out + out[:1]] if len(out) >= 3 else None

    for polygons in shapes:
        kept = []
        for polygon in polygons:
            outer = reduce_ring(polygon[0]) if area(polygon[0]) >= min_area else None
            if outer:
                holes = [reduce_ring(r) for r in polygon[1:] if area(r) >= min_area]
                kept.append([outer] + [h for h in holes if h])
        result.append(kept)
    return result


def clip(ring, box):
    """Sutherland-Hodgman clip of an open ring to a west/south/east/north box."""
    west, south, east, north = box
    for axis, limit, sign in ((0, west, 1), (0, east, -1), (1, south, 1), (1, north, -1)):
        out = []
        for a, b in zip(ring, ring[1:] + ring[:1]):
            a_in, b_in = (a[axis] - limit) * sign >= 0, (b[axis] - limit) * sign >= 0
            if a_in:
                out.append(a)
            if a_in != b_in:
                t = (limit - a[axis]) / (b[axis] - a[axis])
                out.append([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])])
        ring = out
        if not ring:
            break
    return ring


def write_geojson(path, features):
    text = json.dumps(dict(type="FeatureCollection", features=features), separators=(",", ":"), ensure_ascii=False)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"{path.relative_to(ROOT)}: {len(features)} features, {path.stat().st_size:,} bytes")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", type=Path, required=True, help="folder for the raw public downloads (keep it out of Git)")
    ap.add_argument("--stations", type=Path, default=ROOT / "app/assets/stations.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "app/geo")
    args = ap.parse_args()
    args.download.mkdir(parents=True, exist_ok=True)

    nta = fetch(NTA_URL, args.download / "nta2020.geojson")
    shapes = [f["geometry"]["coordinates"] for f in nta]
    with args.stations.open(encoding="utf-8", newline="") as f:
        stations = list(csv.DictReader(f))
    owner = owners(shapes, np.array([[float(s["longitude"]), float(s["latitude"])] for s in stations]))
    counts = np.bincount(owner, minlength=len(nta))

    features = []
    for f, n, coordinates in zip(nta, counts, simplify_shared(shapes, TOLERANCE_M, MIN_AREA_M2)):
        p = f["properties"]
        features.append(dict(type="Feature", properties=dict(
            code=p["nta2020"], name=p["ntaname"], label=LABELS.get(p["nta2020"], p["ntaname"].split("-")[0]), borough=p["boroname"],
            kind=KINDS.get(p["ntatype"], "special"), stations=int(n)), geometry=dict(type="MultiPolygon", coordinates=coordinates)))
    write_geojson(args.out / "neighbourhoods.geojson", features)

    with (args.out / "station_neighbourhoods.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["station_id", "nta2020"])
        w.writerows((s["id"], nta[i]["properties"]["nta2020"]) for s, i in zip(stations, owner))
    print(f"station_neighbourhoods.csv: {len(stations)} stations in {(counts > 0).sum()} neighbourhoods")

    around = []
    for name, state, counties in (("New Jersey", "34", None), ("New York State", "36", {"Nassau County", "Westchester County", "Rockland County"})):
        land = []
        for f in fetch(county_url(state), args.download / f"counties_{state}.geojson"):
            if counties and f["properties"]["NAME"] not in counties:
                continue
            g = f["geometry"]
            for polygon in g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]:
                ring = clip(polygon[0][:-1], WORKING_AREA)
                if len(ring) >= 3 and area(ring + ring[:1]) > 2e4:
                    land.append([[[round(x, 5), round(y, 5)] for x, y in ring + ring[:1]]])
        around.append(dict(type="Feature", properties=dict(name=name), geometry=dict(type="MultiPolygon", coordinates=land)))
    write_geojson(args.out / "surroundings.geojson", around)


if __name__ == "__main__":
    main()
