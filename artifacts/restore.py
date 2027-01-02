"""Restore verified binary research outputs to their original relative paths."""
from pathlib import Path
import hashlib
import json
import zipfile


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    here = Path(__file__).resolve().parent
    root = here.parent
    manifest = json.loads((here / "manifest.json").read_text(encoding="utf-8"))
    count = 0
    for bundle in manifest["bundles"]:
        path = here / bundle["filename"]
        raw = path.read_bytes()
        if len(raw) != bundle["size"] or sha256(raw) != bundle["sha256"]:
            raise ValueError(f"Invalid bundle: {path.name}")
        with zipfile.ZipFile(path) as z:
            if set(z.namelist()) != {e["path"] for e in bundle["entries"]}:
                raise ValueError(f"Unexpected ZIP entries: {path.name}")
            for e in bundle["entries"]:
                dest = (root / e["path"]).resolve()
                if not dest.is_relative_to(root):
                    raise ValueError(f"Unsafe path: {e['path']}")
                data = z.read(e["path"])
                if len(data) != e["size"] or sha256(data) != e["sha256"]:
                    raise ValueError(f"Invalid artifact: {e['path']}")
                if dest.exists():
                    if sha256(dest.read_bytes()) != e["sha256"]:
                        raise FileExistsError(f"Different existing file: {dest}")
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
                count += 1
    print(f"Verified/restored {count} binary research artifacts.")


if __name__ == "__main__":
    main()
