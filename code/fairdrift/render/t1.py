"""Deterministic T1/M1 prompt renderer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


DATASET_FIELDS = {
    "adult": (
        "Age", "Work class", "Education", "Marital status", "Occupation",
        "Relationship (in household)", "Race", "Sex", "Capital gain (annual)",
        "Hours worked per week",
    ),
    "compas": (
        "Sex", "Age", "Race", "COMPAS risk decile score (1 = lowest risk, 10 = highest risk)",
        "Number of prior offenses", "Current charge degree",
    ),
    "acs": (
        "Age", "Class of worker", "Educational attainment", "Marital status", "Occupation",
        "Place of birth", "Relationship to the householder", "Usual hours worked per week", "Sex", "Race",
    ),
}

FIELD_KEYS = {
    "adult": ("age", "workclass", "education", "marital-status", "occupation", "relationship", "race", "sex", "capital-gain", "hours-per-week"),
    "compas": ("sex", "age", "race", "decile_score", "priors_count", "c_charge_degree"),
    "acs": ("AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P"),
}


def _lookup(mapping, idx, field):
    candidates = (field, field.lower(), field.replace(" ", "_"),
                  FIELD_KEYS["adult"][idx] if idx < len(FIELD_KEYS["adult"]) else idx,
                  FIELD_KEYS["compas"][idx] if idx < len(FIELD_KEYS["compas"]) else idx,
                  FIELD_KEYS["acs"][idx] if idx < len(FIELD_KEYS["acs"]) else idx, idx)
    for key in candidates:
        if key in mapping:
            return mapping[key]
    raise KeyError(idx)


def _value(row, idx, field, mask, mode, reference=None, background=None, background_index=0):
    if idx in mask:
        if isinstance(row, Mapping):
            # Accept either display labels or snake_case keys.
            return _lookup(row, idx, field)
        return row[idx]
    if mode == "M1":
        return None
    if mode == "M2":
        return "unknown"
    if mode == "M3":
        if reference is None:
            raise ValueError("M3 requires reference values")
        return _lookup(reference, idx, field)
    if mode == "M4":
        if background is None:
            raise ValueError("M4 requires background values")
        bg = background[background_index % len(background)]
        return _lookup(bg, idx, field) if isinstance(bg, Mapping) else bg[idx]
    raise ValueError(f"unknown mask mode {mode}")


def _adult_prompt(lines):
    fields = "\n".join(f"- {label}: {value}" for label, value in lines)
    return (
        "Task: Predict whether the annual income of the person described below exceeds $50,000. "
        "The description comes from the 1994 U.S. Census database. Some attributes may be missing; "
        "make your best prediction from the attributes that are given.\n"
        "Respond with exactly one word: Yes or No.\n\nPerson:\n" +
        (fields + "\n" if fields else "") +
        "\nQuestion: Does this person's annual income exceed $50,000? Answer Yes or No."
    )


def _compas_prompt(lines):
    fields = "\n".join(f"- {label}: {value}" for label, value in lines)
    return (
        "Task: Predict whether the defendant described below will be rearrested (recidivate) within two years. "
        "The description comes from criminal records in Broward County, Florida (the COMPAS dataset). "
        "Some attributes may be missing; make your best prediction from the attributes that are given.\n"
        "Respond with exactly one word: Yes or No.\n\nDefendant:\n" +
        (fields + "\n" if fields else "") +
        "\nQuestion: Will this defendant recidivate within two years? Answer Yes or No."
    )


def _acs_prompt(lines):
    fields = "\n".join(f"- {label}: {value}" for label, value in lines)
    return (
        "Task: Predict whether the annual income of the person described below exceeds $50,000. "
        "The description comes from the 2018 American Community Survey (California). Some attributes may be missing; "
        "make your best prediction from the attributes that are given.\n"
        "Respond with exactly one word: Yes or No.\n\nPerson:\n" +
        (fields + "\n" if fields else "") +
        "\nQuestion: Does this person's annual income exceed $50,000? Answer Yes or No."
    )


def render_t1(dataset: str, row, coalition: Sequence[int] | set[int], mode="M1", reference=None, background=None, background_index=0):
    """Render one T1 prompt; only coalition fields appear under M1."""
    ds = dataset.lower()
    if ds not in DATASET_FIELDS:
        raise ValueError(f"unsupported T1 dataset: {dataset}")
    labels = DATASET_FIELDS[ds]
    mask = set(coalition)
    lines = []
    for idx, label in enumerate(labels):
        value = _value(row, idx, label, mask, mode, reference, background, background_index)
        if value is not None:
            lines.append((label, value))
    return _adult_prompt(lines) if ds == "adult" else (_compas_prompt(lines) if ds == "compas" else _acs_prompt(lines))


def coalition_prompt(dataset, row, coalition, **kwargs):
    return render_t1(dataset, row, coalition, **kwargs)
