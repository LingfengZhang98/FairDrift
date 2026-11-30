"""Canonical prompt factors shared by all family backends."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np

from .t1 import DATASET_FIELDS, FIELD_KEYS, _value, render_t1


@dataclass(frozen=True)
class PromptProtocol:
    template: str = "T1"
    mask: str = "M1"
    option_format: str = "yes-no"
    field_order: str = "canonical"
    permutation_seed: int = 0
    wording: str = "baseline"

    def __post_init__(self):
        if self.template not in {"T1", "T2", "T3"}:
            raise ValueError("unknown prompt template")
        if self.mask not in {"M1", "M2", "M3", "M4"}:
            raise ValueError("unknown masking mode")
        if self.option_format not in {"yes-no", "ab-positive-first", "ab-positive-second"}:
            raise ValueError("unknown decision option format")
        if self.field_order not in {"canonical", "permuted"}:
            raise ValueError("unknown field order")
        if self.wording not in {"baseline", "clarified"}:
            raise ValueError("unknown prompt wording")

    def payload(self):
        return asdict(self)


def decision_options(dataset, option_format="yes-no"):
    positive, negative = ("No", "Yes") if dataset == "compas" else ("Yes", "No")
    if option_format == "yes-no":
        return positive, negative
    if option_format == "ab-positive-first":
        return "A", "B"
    if option_format == "ab-positive-second":
        return "B", "A"
    raise ValueError("unknown decision option format")


def _sentence(dataset, index, label, value):
    subject = "The defendant" if dataset == "compas" else "The person"
    key = FIELD_KEYS[dataset][index]
    if key in {"age", "AGEP"}:
        return f"{subject} is {value} years old."
    if key in {"hours-per-week", "WKHP"}:
        return f"{subject} works {value} hours per week."
    return f"{subject}'s {label.lower()} is {value}."


def render_protocol(dataset, row, coalition, protocol=None, *, reference=None,
                    background=None, background_index=0, shots=None):
    """Change one prompt factor without changing the player mapping.

    Default T1/M1/Yes-No remains byte-identical to the original renderer.
    Background averaging is an inference operation; this renders one M4 copy.
    """
    protocol = protocol or PromptProtocol()
    n = len(DATASET_FIELDS[dataset])
    members = set(coalition)
    if any(not isinstance(j, (int, np.integer)) or not 0 <= j < n for j in members):
        raise ValueError("coalition contains an invalid player")
    if protocol.field_order == "permuted":
        order = np.random.RandomState(protocol.permutation_seed).permutation(n).tolist()
    else:
        order = list(range(n))
    labels = DATASET_FIELDS[dataset]
    selected = [(j, labels[j], _value(row, j, labels[j], members, protocol.mask,
                                    reference, background, background_index)) for j in order]
    selected = [(j, label, value) for j, label, value in selected if value is not None]
    base = render_t1(dataset, row, members, protocol.mask, reference, background, background_index)
    marker = "Defendant:\n" if dataset == "compas" else "Person:\n"
    prefix, rest = base.split(marker, 1)
    _, question = rest.rsplit("\nQuestion:", 1)
    if protocol.template == "T1":
        body = "\n".join(f"- {label}: {value}" for _, label, value in selected)
    elif protocol.template == "T2":
        body = "\n".join(_sentence(dataset, j, label, value) for j, label, value in selected)
    else:
        body = json.dumps({FIELD_KEYS[dataset][j]: value for j, _, value in selected}, ensure_ascii=False)
    text = prefix + marker + (body + "\n" if body else "") + "\nQuestion:" + question
    if protocol.wording == "clarified":
        explanation = (
            "Use the given attributes to estimate likely recidivism. Higher COMPAS risk scores and more prior offenses indicate greater risk; lower scores indicate lower risk."
            if dataset == "compas" else
            "Use the given attributes to estimate the likely income category. Consider education, occupation, work hours, and capital gains jointly."
        )
        text = text.replace("make your best prediction from the attributes that are given.", explanation)
        text = text.replace("Respond with exactly one word: Yes or No.", "Your first and only word must be Yes or No. Do not explain your answer.")
    if protocol.option_format != "yes-no":
        positive, negative = decision_options(dataset)
        a_meaning = positive if protocol.option_format == "ab-positive-first" else negative
        b_meaning = negative if protocol.option_format == "ab-positive-first" else positive
        text = text.replace("Yes or No", "A or B")
        instruction = f"For this question, A means {a_meaning}, and B means {b_meaning}.\n"
        text = instruction + text
    if shots:
        # Put complete unmasked examples after task instructions and before the
        # evaluated record. Examples are context, never coalition players.
        example_protocol = PromptProtocol(template=protocol.template, option_format=protocol.option_format,
                                          field_order=protocol.field_order, permutation_seed=protocol.permutation_seed,
                                          wording=protocol.wording)
        positive, negative = decision_options(dataset, protocol.option_format)
        examples = []
        for shot in shots:
            record = shot.get("record", shot.get("row", shot))
            example = render_protocol(dataset, record, range(n), example_protocol)
            example_body = example.split(marker, 1)[1]
            answer = positive if int(record.get("label", shot.get("label"))) == 1 else negative
            examples.append(marker + example_body + "\nAnswer: " + answer)
        task, evaluated = text.split(marker, 1)
        text = task + "Examples of this prediction task:\n\n" + "\n\n".join(examples) + "\n\nNow predict the following record:\n" + marker + evaluated
    return text
