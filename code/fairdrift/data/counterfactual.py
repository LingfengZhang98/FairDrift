"""Sensitive encodings and minimal-change counterfactual records.

Encodings are used only for subgroup membership. Records keep the original
numeric values and the human-readable categorical values used by the renderer.
"""

from __future__ import annotations

from itertools import product
from collections.abc import Mapping, Sequence


FIELD_KEYS = {
    "adult": ("age", "workclass", "education", "marital-status", "occupation", "relationship", "race", "sex", "capital-gain", "hours-per-week"),
    "compas": ("sex", "age", "race", "decile_score", "priors_count", "c_charge_degree"),
    "acs": ("AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P"),
}
SENSITIVE_FIELDS = {
    "adult": ("age", "race", "sex"),
    "compas": ("sex", "age", "race"),
    "acs": ("AGEP", "SEX", "RAC1P"),
}
NUMERIC_FIELDS = {
    "adult": frozenset(("age", "capital-gain", "hours-per-week")),
    "compas": frozenset(("age", "decile_score", "priors_count")),
    "acs": frozenset(("AGEP", "WKHP")),
}


def sensitive_codes(dataset: str, row: Mapping) -> tuple[int, ...]:
    """Return MC encodings in sensitive-player order for a raw-value record."""
    if dataset == "adult":
        return (int(row["age"] >= 40), int(row["race"] == "White"), int(row["sex"] == "Male"))
    if dataset == "compas":
        age = row["age"]
        return (int(row["sex"] == "Male"), 0 if age < 25 else (2 if age > 45 else 1), int(row["race"] == "Caucasian"))
    if dataset == "acs":
        return (int(row["AGEP"] >= 40), int(row["SEX"] == "Male"), int(row["RAC1P"] == "White alone"))
    raise ValueError(f"unsupported dataset: {dataset}")


def enumerate_sensitive_subgroups(dataset: str, reference: Sequence[Mapping]) -> list[tuple[int, ...]]:
    """Enumerate the reference-set min..max ranges in MC product order."""
    if not reference:
        raise ValueError("reference set must not be empty")
    encoded = [sensitive_codes(dataset, row) for row in reference]
    ranges = [range(min(values), max(values) + 1) for values in zip(*encoded)]
    return list(product(*ranges))


def counterfactual_copy(dataset: str, row: Mapping, subgroup: Sequence[int], canonical_values: Mapping) -> dict:
    """Change a sensitive value only if its target encoding differs.

    ``canonical_values`` maps field names to stringified encoding keys and
    original-space values. Non-sensitive fields and any metadata are copied
    without alteration; the caller can retain the original label for lineage.
    """
    original = sensitive_codes(dataset, row)
    fields = SENSITIVE_FIELDS[dataset]
    if len(subgroup) != len(fields):
        raise ValueError("subgroup has the wrong number of sensitive attributes")
    result = dict(row)
    for field, old_code, target_code in zip(fields, original, subgroup):
        if int(target_code) != target_code:
            raise ValueError("subgroup encodings must be integers")
        target_key = str(int(target_code))
        if target_key not in canonical_values[field]:
            raise ValueError(f"no canonical value for {field} encoding {target_code}")
        if old_code != target_code:
            result[field] = canonical_values[field][target_key]
    if sensitive_codes(dataset, result) != tuple(subgroup):
        raise ValueError("canonical values do not reproduce the target subgroup")
    return result


def counterfactual_copies(dataset: str, row: Mapping, canonical_values: Mapping, subgroups: Sequence[Sequence[int]] | None = None) -> list[dict]:
    """Return all subgroup copies, in deterministic MC product order."""
    if subgroups is None:
        fields = SENSITIVE_FIELDS.get(dataset)
        if fields is None:
            raise ValueError(f"unsupported dataset: {dataset}")
        subgroups = list(product(*(sorted(map(int, canonical_values[field])) for field in fields)))
    copies = [counterfactual_copy(dataset, row, subgroup, canonical_values) for subgroup in subgroups]
    if not any(copy == dict(row) for copy in copies):
        raise ValueError("counterfactual subgroup space must include the original sample")
    return copies
