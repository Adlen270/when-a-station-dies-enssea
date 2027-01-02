"""Google Drive is READ-ONLY for UM-POST: every output path must lie under the UM-POST output root (Colab /content/UM-POST),
the Drive mount must be read-only, and the Drive folders that are read are fingerprinted before and after the run."""

import os
from pathlib import Path

DRIVE = Path("/content/drive")


class DriveWriteError(RuntimeError):
    pass


def _under(p, root):
    p, root = Path(os.path.abspath(p)), Path(os.path.abspath(root))
    return p == root or root in p.parents


def assert_out(path, out_root, drive=DRIVE):
    """Fails closed unless `path` is inside out_root and outside the Drive mount."""
    if _under(path, drive):
        raise DriveWriteError(f"refusing to write under Google Drive: {path}")
    if not _under(path, out_root):
        raise DriveWriteError(f"refusing to write outside the UM-POST output root {out_root}: {path}")
    return Path(path)


def mount_options(mount=DRIVE, mounts_file="/proc/mounts"):
    """Mount options of `mount` from /proc/mounts (None if not mounted)."""
    try:
        lines = Path(mounts_file).read_text().splitlines()
    except OSError:
        return None
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 4 and os.path.abspath(parts[1].replace("\\040", " ")) == os.path.abspath(str(mount)):
            return parts[3].split(",")
    return None


def drive_is_readonly(mount=DRIVE, mounts_file="/proc/mounts"):
    opts = mount_options(mount, mounts_file)
    return opts is not None and "ro" in opts


def tree_state(roots):
    """{root/relpath: (size, mtime_ns)} of every file under the given roots (stat only; nothing is opened)."""
    st = {}
    for r in roots:
        r = Path(r)
        if not r.exists():
            st[str(r)] = None
            continue
        for dp, _, fs in os.walk(r):
            for f in fs:
                p = Path(dp) / f
                s = p.stat()
                st[p.as_posix()] = (s.st_size, s.st_mtime_ns)
    return st


def diff_state(a, b):
    keys = set(a) | set(b)
    return sorted(k for k in keys if a.get(k) != b.get(k))
