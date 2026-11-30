"""Run manifest and output hash helpers."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256_paths(paths):
    out = []
    for p in paths:
        p = Path(p); digest = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        out.append({"path": str(p), "sha256": digest.hexdigest()})
    return out


def build_manifest(**fields):
    manifest = {"created_at": datetime.now(timezone.utc).isoformat(), **fields}
    return manifest


def write_manifest(path, **fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_manifest(**fields), indent=2, sort_keys=True) + "\n")
    return path
