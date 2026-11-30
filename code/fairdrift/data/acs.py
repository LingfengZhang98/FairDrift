"""2018 California ACSIncome records with original-space PUMS labels."""
from __future__ import annotations

import csv
import re
from pathlib import Path

FEATURES = ("AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P")
NUMERIC = {"AGEP", "WKHP"}


def category_maps(definitions, official_variables):
    """Cross-check codes and archive wording differences in the current official API."""
    maps = {field: {} for field in FEATURES if field not in NUMERIC}
    with Path(definitions).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.reader(stream):
            if len(row) >= 7 and row[0] == "VAL" and row[1] in maps and row[4].strip().isdigit():
                maps[row[1]][int(row[4])] = row[6].strip()
    comparisons = {}
    normalize = lambda text: re.sub(r"\s+", " ", text).strip().casefold()
    for field, mapping in maps.items():
        if not mapping:
            raise ValueError(f"missing categorical definitions: {field}")
        official = {int(code): label for code, label in official_variables["variables"][field]["values"]["item"].items()
                    if code.lstrip("-").isdigit()}
        disagreements = {code: {"dictionary": label, "api": official.get(code)} for code, label in mapping.items()
                         if code not in official or normalize(label) != normalize(official[code])}
        absent = set(mapping) - set(official)
        if absent:
            raise ValueError(f"official API lacks dictionary codes for {field}: {sorted(absent)}")
        comparisons[field] = {"n_codes": len(mapping), "all_dictionary_codes_present_in_official_api": True,
                              "n_exact_label_matches_ignoring_case_whitespace": len(mapping) - len(disagreements),
                              "label_differences": disagreements,
                              "display_label_source": "pinned_2018_PUMS_dictionary"}
    return maps, comparisons


def display_value(field, code, maps):
    if field in NUMERIC:
        return code
    if code == -1:
        return "N/A"
    if code not in maps[field]:
        raise ValueError(f"PUMS dictionary lacks {field} code {code}")
    value = maps[field][code]
    if field == "OCCP":
        value = re.sub(r"^[A-Z]+-", "", value)
        if value.isupper():
            value = value.capitalize()
    if field == "POBP":
        value = re.sub(r"/[A-Z]{2}$", "", value)
    return value


def acs_records(path, maps):
    """Apply exactly the four ACSIncome filters, retaining original CSV order."""
    records, raw_numeric, source_positions = [], [], []
    required = set(FEATURES) | {"PINCP", "PWGTP", "SERIALNO", "SPORDER", "ST"}
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not required <= set(reader.fieldnames or []):
            raise ValueError("ACS source lacks required raw person variables")
        for position, row in enumerate(reader):
            if int(row["ST"]) != 6:
                raise ValueError("ACS source includes a state other than California")
            def number(field):
                value = row[field].strip()
                return float(value) if value else float("nan")
            if not (number("AGEP") > 16 and number("PINCP") > 100 and number("WKHP") > 0 and number("PWGTP") >= 1):
                continue
            codes = {field: int(number(field)) if row[field].strip() else -1 for field in FEATURES}
            label = int(number("PINCP") > 50000)
            displayed = {field: display_value(field, code, maps) for field, code in codes.items()}
            records.append({**displayed, "label": label, "source_csv_row": position,
                            "source_person_id": f"{row['SERIALNO']}:{row['SPORDER']}", "source_features": codes})
            encoded = [codes[field] for field in FEATURES]
            encoded[0], encoded[8], encoded[9] = int(codes["AGEP"] >= 40), int(codes["SEX"] == 1), int(codes["RAC1P"] == 1)
            raw_numeric.append(encoded + [label])
            source_positions.append(position)
    if len({record["source_person_id"] for record in records}) != len(records):
        raise ValueError("ACS source person identities are duplicated")
    return records, raw_numeric, source_positions
