"""Deterministic, portable P0 sample-index artifacts."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .split import mc_seed0_split
from .counterfactual import sensitive_codes


def sample_sets(dataset: str, n_rows: int, sample_size: int = 500, cf_size: int = 100) -> dict[str, np.ndarray]:
    """Build MC seed-0 sets, preserving MC ordering and R/E separation."""
    if dataset not in ("adult", "compas", "acs"):
        raise ValueError(f"unsupported P0 dataset: {dataset}")
    reference, evaluation, main = mc_seed0_split(n_rows, sample_size=sample_size)
    sets = {"R": reference, "E_full": evaluation, "S_main": main, "S_cf": main if dataset == "compas" else main[:cf_size]}
    if dataset == "compas":
        sets["S_compas_full"] = evaluation.copy()
    return sets


def index_sha256(indices) -> str:
    """Hash contiguous little-endian signed int64 cleaned-row indices."""
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def sample_ids(dataset: str, indices) -> list[str]:
    """Identify a row by dataset and zero-based position in the cleaned table."""
    return [f"{dataset}:{int(index)}" for index in indices]


def sample_set_payload(dataset: str, name: str, indices, records_sha256: str) -> dict:
    indices = np.asarray(indices, dtype=np.int64)
    ids = sample_ids(dataset, indices)
    return {
        "schema_version": 1,
        "dataset": dataset,
        "sample_set": name,
        "n_samples": len(indices),
        "split_seed": 0,
        "test_fraction": 0.3,
        "row_index_origin": "zero_based_cleaned_record_order",
        "source_records_sha256": records_sha256,
        "row_indices": indices.tolist(),
        "sample_ids": ids,
        "row_indices_sha256": index_sha256(indices),
        "row_indices_hash_encoding": "contiguous_little_endian_int64",
        "sample_ids_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode("utf-8")).hexdigest(),
        "sample_ids_hash_encoding": "utf8_one_id_per_line_with_final_newline",
    }


def cell_count_rows(dataset: str, name: str, records, indices, subgroups) -> list[dict]:
    """Count each reference-defined subgroup/label cell and flag metric skips."""
    counts = Counter((sensitive_codes(dataset, records[int(index)]), int(records[int(index)]["label"])) for index in indices)
    if any(label not in (0, 1) for _, label in counts):
        raise ValueError("cell counts require binary favorable labels")
    result = []
    for subgroup in subgroups:
        subgroup = tuple(subgroup)
        n0, n1 = counts[subgroup, 0], counts[subgroup, 1]
        result.append({"dataset": dataset, "sample_set": name, "subgroup": ":".join(map(str, subgroup)),
                       "n_y0": n0, "n_y1": n1, "spd_usable": int(n0 + n1 > 0),
                       "eod_usable": int(n1 > 0), "ped_usable": int(n0 > 0), "aod_usable": int(n0 > 0 and n1 > 0)})
    return result


def write_json(path: str | Path, payload) -> None:
    """Atomically write stable UTF-8 JSON with real newlines."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
