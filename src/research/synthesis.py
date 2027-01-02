"""UM-C1 synthesis: ranked discovery register (no combined score), dashboard markdown, consolidated review archive."""

import json
import time
import zipfile
from pathlib import Path

import pandas as pd

from .run_c1 import EXPERIMENTS

PRI = {"high": 0, "medium": 1, "low": 2}
STA = {"candidate": 0, "inconclusive": 1, "rejected": 2}
COLS = ["fid", "experiment", "hypothesis", "title", "status", "priority", "evidence", "magnitude", "uncertainty", "stability", "confounding",
        "redundancy", "inference", "interpretation", "intervention", "smallest_test", "cost"]


def register(out):
    out = Path(out)
    rows = []
    for eid, _, title in EXPERIMENTS:
        p = out / eid / "result.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        for f in r.get("findings", []):
            rows.append(dict(f, experiment=eid))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in COLS:
        if c not in df:
            df[c] = ""
    df = df[COLS]
    df["_p"] = df.priority.map(PRI).fillna(3); df["_s"] = df.status.map(STA).fillna(3)
    df = df.sort_values(["_s", "_p", "fid"]).drop(columns=["_p", "_s"]).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    df.to_csv(out / "discovery_register.csv", index=False, encoding="utf-8")
    return df


def dashboard(out, env=None, setup_info=None, units=None):
    out = Path(out)
    df = register(out)
    st = json.loads((out / "status.json").read_text(encoding="utf-8")) if (out / "status.json").exists() else {}
    L = ["# UM-C1 dashboard (automatically generated; descriptive evidence, not model-based confirmation)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}. Training period only; validation and test outcomes not accessed.", ""]
    if env:
        L += [f"Environment: {env.get('gpu')} | torch {env.get('torch')} | CUDA {env.get('cuda')}", ""]
    if units:
        L += [f"Compute units (owner-recorded): {units}", ""]
    L += ["## Execution", "", "| experiment | state | elapsed s | peak GPU GB | figures |", "|---|---|---|---|---|"]
    for eid, _, title in EXPERIMENTS:
        s = st.get(eid, {})
        L.append(f"| {eid} {title} | {s.get('state', 'not run')} | {s.get('elapsed_s', '')} | {s.get('peak_gpu_gb', '')} | {len(s.get('figures', []))} |")
    if not df.empty:
        for lab, key in (("1. Candidate signals (descriptive support; need model-based confirmation)", "candidate"),
                         ("2. Inconclusive (hypotheses kept open)", "inconclusive"), ("3. Negative / rejected", "rejected")):
            sub = df[df.status == key]
            L += ["", f"## {lab}", ""]
            for _, r in sub.iterrows():
                L.append(f"- **{r.fid}** ({r.hypothesis}, priority {r.priority}) {r.title}: {r.evidence}")
                if key == "candidate":
                    L.append(f"  - next: {r.smallest_test}; intervention: {r.intervention}; confounding: {r.confounding}")
    L += ["", "## 4. Unresolved questions / limitations", "",
          "- OD graph is a full-training aggregate (cannot be refit per block from the package).",
          "- Discovery (Nov-May) vs confirmation (May-Aug) confounds chronology with season.",
          "- Linear-information and plug-in entropy measures are diagnostic references, not forecasting models.",
          "- Reported closures are input-visible flags, not verified physical closures; no causal redistribution claim.",
          "", "## 5. Recommendations requiring model-based confirmation", "",
          "See `smallest_test` of each candidate in `discovery_register.csv`; to be planned in C2/C5 after review."]
    (out / "dashboard.md").write_text("\n".join(L), encoding="utf-8")
    return df


def archive(out, dest):
    out, dest = Path(out), Path(dest)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.suffix != ".tmp":
                z.write(p, p.relative_to(out.parent).as_posix())
    return dest
