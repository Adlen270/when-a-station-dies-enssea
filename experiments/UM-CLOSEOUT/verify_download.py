"""Verify the files downloaded from notebooks/UM-CLOSEOUT_drive_export_cell.py on the PC.

    python experiments/UM-CLOSEOUT/verify_download.py "C:/Users/<you>/Downloads/UM-CLOSEOUT"

Checks: every file listed in SHA256SUMS.txt is present with the same SHA-256; every ZIP passes its CRC test; every archived member
recorded in inventory.csv has the inventory SHA-256 (byte-level check of the Drive originals); all backup parts are present.
"""

import csv
import hashlib
import re
import sys
import zipfile
from pathlib import Path


def sha(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main(folder):
    d = Path(folder)
    sums = {}
    for line in (d / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        sums[name] = h
    bad = [n for n, h in sums.items() if not (d / n).exists() or sha(d / n) != h]
    inv = {}
    if (d / "inventory.csv").exists():
        with open(d / "inventory.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                inv[(r["root"], r["path"])] = r["sha256"]
    members = mism = 0
    for n in sorted(sums):
        if not n.endswith(".zip") or n in bad:
            continue
        with zipfile.ZipFile(d / n) as z:
            if z.testzip() is not None:
                bad.append(n + " (CRC)"); continue
            root = n.split("_essential_")[0].split("_full_")[0]
            for m in z.namelist():
                ref = inv.get((root, m))
                if ref:
                    members += 1
                    hh = hashlib.sha256()
                    with z.open(m) as f:
                        for b in iter(lambda: f.read(1 << 22), b""):
                            hh.update(b)
                    mism += hh.hexdigest() != ref
    parts = {}
    for n in sums:
        m = re.search(r"^(.*)_part(\d+)of(\d+)\.zip$", n)
        if m:
            parts.setdefault(m.group(1), (int(m.group(3)), set()))[1].add(int(m.group(2)))
    incomplete = [k for k, (tot, got) in parts.items() if got != set(range(1, tot + 1))]
    print(f"files {len(sums)}: {len(sums) - len(bad)} verified; bad: {bad or 'none'}")
    print(f"archived members checked against the inventory: {members}, mismatches: {mism}; incomplete part sets: {incomplete or 'none'}")
    ok = not bad and not mism and not incomplete
    print("ALL VERIFIED" if ok else "VERIFICATION FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
