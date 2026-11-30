"""Validate registered evaluation samples before any model work."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from fairdrift.store.shards import sha256_file


def registered_stratified_indices(root, dataset, test_indices, main_indices):
    if dataset != "adult":
        raise ValueError("S_strat is defined only for Adult")
    root = Path(root)
    path = root / "artifacts/sample_sets/adult_S_strat.json"
    artifact = json.loads(path.read_text())
    if artifact.get("status") != "active":
        raise ValueError("S_strat requires an active reference-triggered registration; candidate cannot run")
    if (artifact.get("dataset"), artifact.get("sample_set"), artifact.get("schema_version")) != ("adult", "S_strat", 1):
        raise ValueError("invalid S_strat registration identity")
    if artifact.get("split_seed") != 0 or artifact.get("test_fraction") != .3:
        raise ValueError("S_strat must use the fixed seed0 evaluation split")
    source = root / "data/processed/adult_records.jsonl"
    if artifact.get("source_records_sha256") != sha256_file(source):
        raise ValueError("S_strat source records hash mismatch")
    raw = artifact.get("row_indices")
    if not isinstance(raw, list) or not raw or any(type(x) is not int for x in raw):
        raise ValueError("S_strat row indices must be nonempty integers")
    indices = np.asarray(raw, dtype="<i8")
    if len(set(raw)) != len(raw) or not set(raw).issubset(set(map(int, test_indices))):
        raise ValueError("S_strat row indices must be unique and belong only to E_full")
    main_indices = np.asarray(main_indices, dtype="<i8")
    if not np.array_equal(indices[:len(main_indices)], main_indices):
        raise ValueError("S_strat must retain the unchanged S_main prefix")
    if artifact.get("main_indices_sha256") != hashlib.sha256(main_indices.tobytes()).hexdigest():
        raise ValueError("S_strat S_main hash mismatch")
    if artifact.get("row_indices_hash_encoding") != "contiguous_little_endian_int64":
        raise ValueError("unsupported S_strat row hash encoding")
    if artifact.get("row_indices_sha256") != hashlib.sha256(indices.tobytes()).hexdigest():
        raise ValueError("S_strat row indices hash mismatch")
    sample_ids = [f"adult:{index}" for index in raw]
    if artifact.get("sample_ids") != sample_ids:
        raise ValueError("S_strat sample IDs do not match row indices")
    if artifact.get("sample_ids_hash_encoding") != "utf8_one_id_per_line_with_final_newline":
        raise ValueError("unsupported S_strat sample ID hash encoding")
    ids_hash = hashlib.sha256(("\n".join(sample_ids) + "\n").encode()).hexdigest()
    if artifact.get("sample_ids_sha256") != ids_hash:
        raise ValueError("S_strat sample IDs hash mismatch")
    if artifact.get("n_samples") != len(indices) or artifact.get("n_added") != len(indices) - len(main_indices):
        raise ValueError("S_strat registration sample counts differ")
    if artifact.get("supplemental_only_indices") != raw[len(main_indices):]:
        raise ValueError("S_strat supplemental indices differ from its registered suffix")
    return indices.astype(np.int64), {
        "path": str(path), "sha256": sha256_file(path), "status": artifact["status"],
        "source_records_sha256": artifact["source_records_sha256"],
        "row_indices_sha256": artifact["row_indices_sha256"], "sample_ids_sha256": ids_hash,
        "registered_n_samples": len(indices), "trigger": artifact.get("trigger"),
    }
