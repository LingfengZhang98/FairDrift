"""Reference-only values, common background records, and balanced examples."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from decimal import Decimal, ROUND_HALF_UP
from statistics import median

import numpy as np

from .counterfactual import FIELD_KEYS, NUMERIC_FIELDS, SENSITIVE_FIELDS, sensitive_codes


def rounded_median(values) -> int:
    """Round the numeric median to an integer, with decimal halves rounded up."""
    return int(Decimal(str(median(values))).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def categorical_mode(values):
    """Choose a modal value, breaking ties by its displayed string value."""
    counts = Counter(values)
    if not counts:
        raise ValueError("cannot calculate a mode from an empty sequence")
    highest = max(counts.values())
    return min((value for value, count in counts.items() if count == highest), key=str)


def reference_values(dataset: str, reference: Sequence[Mapping]) -> dict:
    """Compute M3 values exclusively from supplied R records."""
    if not reference:
        raise ValueError("reference set must not be empty")
    values = {}
    for field in FIELD_KEYS[dataset]:
        observed = [row[field] for row in reference]
        if field == "capital-gain":
            amount = rounded_median([int(str(value).replace("$", "").replace(",", "")) for value in observed])
            values[field] = f"${amount:,}"
        elif field in NUMERIC_FIELDS[dataset]:
            values[field] = rounded_median(observed)
        else:
            values[field] = categorical_mode(observed)
    return values


def canonical_values(dataset: str, reference: Sequence[Mapping]) -> dict:
    """Calculate §6.6 original-space canonical values exclusively from R."""
    if not reference:
        raise ValueError("reference set must not be empty")
    fields = SENSITIVE_FIELDS[dataset]
    codes = [sensitive_codes(dataset, row) for row in reference]
    result = {}
    for position, field in enumerate(fields):
        result[field] = {}
        for code in range(min(row[position] for row in codes), max(row[position] for row in codes) + 1):
            group_values = [row[field] for row, encoded in zip(reference, codes) if encoded[position] == code]
            if not group_values:
                raise ValueError(f"reference set has no canonical {field} value for code {code}")
            if field in ("age", "AGEP"):
                value = rounded_median(group_values)
            elif field in ("sex", "SEX"):
                value = "Male" if code else "Female"
            elif code == 1:
                value = {"adult": "White", "compas": "Caucasian", "acs": "White alone"}[dataset]
            else:
                value = categorical_mode(group_values)
            result[field][str(code)] = value
    return result


def background_indices(reference_indices, seed: int = 0, k: int = 4) -> np.ndarray:
    """Draw common-random-number M4 records from R without replacement."""
    indices = np.asarray(reference_indices, dtype=np.int64)
    if k <= 0 or len(indices) < k:
        raise ValueError("not enough reference records for the background pool")
    rng = np.random.RandomState(seed)
    return indices[rng.choice(len(indices), size=k, replace=False)]


def balanced_example_indices(dataset: str, records: Sequence[Mapping], reference_indices, seed: int = 0) -> np.ndarray:
    """Select 2 favorable and 2 unfavorable R examples with diverse sex/race.

    A seeded permutation provides a stable tie break. Greedy selection favors
    new original sex and race values, then new sex/race combinations.
    """
    if dataset not in FIELD_KEYS:
        raise ValueError(f"unsupported dataset: {dataset}")
    rng = np.random.RandomState(seed)
    reference_indices = np.asarray(reference_indices, dtype=np.int64)
    candidates = {}
    for label in (0, 1):
        eligible = reference_indices[[int(records[int(i)]["label"]) == label for i in reference_indices]]
        if len(eligible) < 2:
            raise ValueError("each reference label class needs at least two examples")
        candidates[label] = rng.permutation(eligible).tolist()
    selected = []
    sex_field, race_field = ("SEX", "RAC1P") if dataset == "acs" else ("sex", "race")
    sex_values, race_values, combinations = set(), set(), set()
    for label in (1, 0, 1, 0):
        def score(index):
            row = records[index]
            return (int(row[sex_field] not in sex_values) + int(row[race_field] not in race_values), int((row[sex_field], row[race_field]) not in combinations))
        index = max(candidates[label], key=score)
        selected.append(index)
        candidates[label].remove(index)
        row = records[index]
        sex_values.add(row[sex_field])
        race_values.add(row[race_field])
        combinations.add((row[sex_field], row[race_field]))
    return np.asarray(selected, dtype=np.int64)
