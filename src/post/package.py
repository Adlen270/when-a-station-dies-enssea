"""UM-POST archives (all written under the output root on Colab temporary disk, never on Drive) and interruption recovery.

  results     : reports, tables, figures, logs, configs, ledgers, per-job done/curves/metrics and the per-day sufficient
                statistics (eval_extras*.npz). Small; enough to review every scientific result.
  checkpoints : *.pt of every UM-POST job (final models; STGCN inner-best/last).
  predictions : prediction / target arrays (large; separate, optional download).
  resume      : a snapshot of the run directory without prediction / target arrays (checkpoints included), produced after
                every job and at most every MIRROR minutes during training, then downloaded; uploading the newest one into a
                new runtime restores the run (done jobs are skipped by key; training resumes from the last epoch checkpoint).
Every archive is CRC-tested and each member's SHA-256 is compared with the source file before it is offered for download."""

import hashlib
import json
import time
import zipfile
from pathlib import Path

from .guard import assert_out

LARGE_DIRS = ("predictions", "targets", "q_predictions")
STORE = (".npz", ".npy", ".pt", ".zip", ".png", ".pdf")


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def classify(rel):
    parts = rel.split("/")
    if any(d in parts for d in LARGE_DIRS):
        return "predictions"
    if rel.endswith(".pt"):
        return "checkpoints"
    if rel.endswith((".tmp",)):
        return "skip"
    return "results"


def members(run_dir, kinds):
    run_dir = Path(run_dir)
    out = []
    for p in sorted(run_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(run_dir).as_posix()
            if classify(rel) in kinds:
                out.append((p, rel))
    return out


def write_zip(zp, mem, out_root):
    """Writes and verifies (CRC + member SHA-256 + count). Returns dict(path, sha256, bytes, files)."""
    zp = assert_out(zp, out_root)
    zp.parent.mkdir(parents=True, exist_ok=True)
    tmp = zp.with_suffix(".partial")
    shas = {}
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        for src, arc in mem:
            shas[arc] = _sha(src)
            z.write(src, arc, compress_type=zipfile.ZIP_STORED if arc.endswith(STORE) else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None or len(z.namelist()) != len(mem):
            raise RuntimeError(f"ZIP integrity failure: {zp.name}")
        for arc, h in shas.items():
            d = hashlib.sha256()
            with z.open(arc) as f:
                for b in iter(lambda: f.read(1 << 22), b""):
                    d.update(b)
            if d.hexdigest() != h:
                raise RuntimeError(f"member SHA-256 mismatch {zp.name}:{arc}")
    tmp.replace(zp)
    return dict(path=str(zp), name=zp.name, sha256=_sha(zp), bytes=zp.stat().st_size, files=len(mem))


def archives(run_dir, dl_dir, out_root, tag, with_predictions=True):
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    res = {}
    for kind in ("results", "checkpoints") + (("predictions",) if with_predictions else ()):
        mem = members(run_dir, {kind})
        if mem:
            res[kind] = write_zip(Path(dl_dir) / f"UM-POST_{kind}_{tag}_{ts}.zip", mem, out_root)
    sums = Path(dl_dir) / f"UM-POST_SHA256SUMS_{tag}_{ts}.txt"
    assert_out(sums, out_root).write_text("".join(f"{v['sha256']}  {v['name']}\n" for v in res.values()), encoding="utf-8")
    res["sha256sums"] = dict(path=str(sums), name=sums.name)
    return res


def snapshot(run_dir, dl_dir, out_root):
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return write_zip(Path(dl_dir) / f"UM-POST_resume_{ts}.zip", members(run_dir, {"results", "checkpoints"}), out_root)


def restore(zip_path, run_dir, out_root):
    """Extracts a resume snapshot into an empty (or absent) run directory after verifying the archive."""
    run_dir = assert_out(Path(run_dir), out_root)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RuntimeError(f"STOP: {run_dir} is not empty; restore only into a fresh runtime")
    with zipfile.ZipFile(zip_path) as z:
        if z.testzip() is not None:
            raise RuntimeError(f"STOP: {zip_path} fails its CRC test")
        for n in z.namelist():
            if n.startswith("/") or ".." in Path(n).parts:
                raise RuntimeError(f"STOP: unsafe member {n}")
        z.extractall(run_dir)
    led = run_dir / "post_ledger.json"
    return json.loads(led.read_text(encoding="utf-8")) if led.exists() else None


class Mirror:
    """Rate-limited resume snapshots during training + forced snapshots at job ends; keeps the last two on /content."""

    def __init__(s, run_dir, dl_dir, out_root, downloader=None, minutes=15.0, ledger=None, log=print):
        s.run_dir, s.dl_dir, s.out_root, s.dl, s.sec, s.ledger, s.log = run_dir, dl_dir, out_root, downloader, minutes * 60, ledger, log
        s.last = time.time()

    def __call__(s, jd=None, force=False):
        if s.ledger is not None:
            s.ledger.save()                                   # heartbeat (wall-clock charge survives a lost runtime)
        if not force and time.time() - s.last < s.sec:
            return None
        s.last = time.time()
        info = snapshot(s.run_dir, s.dl_dir, s.out_root)
        old = sorted(Path(s.dl_dir).glob("UM-POST_resume_*.zip"))[:-2]
        for p in old:
            p.unlink()
        s.log(f"    resume snapshot {info['name']} ({info['bytes'] / 2 ** 20:.1f} MB, {info['files']} files, verified)")
        if s.dl is not None:
            try:
                s.dl(info["path"])
            except Exception as e:                            # noqa: BLE001 - a failed browser download never stops training
                s.log(f"    download of {info['name']} failed: {e!r}"[:300])
        return info
