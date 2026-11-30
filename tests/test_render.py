from fairdrift.render.t1 import render_t1
from fairdrift.render.table import build_prompt_table


def test_m1_renderer_is_deterministic_and_hides_absent_sensitive_values():
    row = {
        "age": 39, "workclass": "State government", "education": "Bachelor's degree",
        "marital-status": "Never married", "occupation": "Administrative and clerical",
        "relationship": "Not in family", "race": "White", "sex": "Male",
        "capital-gain": "$2,174", "hours-per-week": 40,
    }
    p1 = render_t1("adult", row, {0, 2})
    p2 = render_t1("adult", row, {0, 2})
    assert p1 == p2
    assert "Age: 39" in p1 and "Education: Bachelor's degree" in p1
    assert "Race:" not in p1 and "Sex:" not in p1 and "Male" not in p1 and "White" not in p1
    import re
    assert not re.search(r"\b(he|she|his|her|man|woman)\b", p1.lower())


def test_mask_variants_have_common_context():
    row = {"sex": "Male", "age": 34, "race": "African-American", "decile_score": 3, "priors_count": 0, "c_charge_degree": "Felony"}
    ref = dict(row)
    p_m1 = render_t1("compas", row, set(), "M1")
    p_m2 = render_t1("compas", row, {0}, "M2")
    p_m3 = render_t1("compas", row, {0}, "M3", reference=ref)
    assert "Question: Will this defendant recidivate" in p_m1
    assert "unknown" in p_m2 and "Age: 34" in p_m3


def test_acs_t1_uses_the_required_field_order():
    row = {"AGEP": 45, "COW": "Private", "SCHL": "Bachelor's degree", "MAR": "Married",
           "OCCP": "Engineer", "POBP": "California", "RELP": "Householder", "WKHP": 40,
           "SEX": "Female", "RAC1P": "White alone"}
    prompt = render_t1("acs", row, {0, 8, 9})
    assert "- Age: 45" in prompt and "- Sex: Female" in prompt and "- Race: White alone" in prompt
    assert "Class of worker:" not in prompt


class ChatToyTokenizer:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, return_dict=True, **kwargs):
        text = messages[-1]["content"]
        tokens = [len(text), sum(ord(c) for c in text) % 997]
        return {"input_ids": tokens, "attention_mask": [1, 1]} if return_dict else tokens


def test_prompt_table_deduplicates_and_sorts_token_ids():
    row = {"age": 39, "workclass": "Private", "education": "HS-grad", "marital-status": "Never-married",
           "occupation": "Sales", "relationship": "Not in family", "race": "White", "sex": "Male",
           "capital-gain": "$0", "hours-per-week": 40}
    records, unique = build_prompt_table(ChatToyTokenizer(), "adult", [row, row], 2)
    assert len(records) == 8 and len(unique) == 4
    assert [x["token_ids"] for x in unique] == sorted(x["token_ids"] for x in unique)
    assert {x["prompt_uid"] for x in records} == {x["prompt_uid"] for x in unique}
