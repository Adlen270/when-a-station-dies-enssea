"""Verify compact research evidence without data access, GPU use or training."""

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOT_PUBLISHED = {".npz", ".npy", ".pt", ".gz", ".zip"}  # arrays, weights and archives left out of the public copy
left_out = []


def check(path, expected):
    if not path.is_file():
        if path.suffix in NOT_PUBLISHED:
            left_out.append(path)
            return
        raise AssertionError(f"Missing: {path.relative_to(ROOT)}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise AssertionError(f"Hash mismatch: {path.relative_to(ROOT)}")


def main():
    for rel in ("README.md", "requirements.txt", "data/README.md", "src", "notebooks", "experiments",
                "app/app.py", "report/REPORT.md", "DATASHEET.md", "MODEL_CARD.md"):
        if not (ROOT / rel).exists():
            raise AssertionError(f"Required path missing: {rel}")
    final = ROOT / "results/UM-FINAL"
    n_final = 0
    for line in (final / "SHA256SUMS_repo_copy.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        check(final / name.lstrip("*"), expected)
        n_final += 1
    c7 = final / "c7"
    for name in ("selection_manifest", "freeze_manifest", "c7_plan"):
        check(c7 / f"{name}.json", (c7 / f"{name}.sha256").read_text().split()[0])
    post = ROOT / "results/UM-POST"
    n_post = 0
    with (post / "MANIFEST.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["scope"] == "tracked":
                check(post / row["archive_member"], row["sha256"])
                n_post += 1
    ref = ROOT / "experiments/UM-POST/reference"
    reference = json.loads((ref / "REFERENCE_SHA256.json").read_text(encoding="utf-8"))["files"]
    for name, expected in reference.items():
        check(ref / name, expected)
    states = json.loads((post / "status.json").read_text(encoding="utf-8"))
    assert all(states[f"POST-0{i}"]["state"] == "done" for i in range(1, 6))
    assert states["POST-06"]["state"].startswith("omitted")
    checks = json.loads((post / "checks.json").read_text(encoding="utf-8"))
    assert checks["preflight"]["ok"] and checks["drive_unchanged"]["ok"]
    print(f"PASS: required layout; {n_final} campaign members; 3 sealed manifests; "
          f"{n_post} supplementary members; {len(reference)} historical references; 5 completed POST experiments.")
    print(f"Of these, {len(left_out)} array files are listed but not published, so they were not checked. Everything else matches its fingerprint.")


if __name__ == "__main__":
    main()
