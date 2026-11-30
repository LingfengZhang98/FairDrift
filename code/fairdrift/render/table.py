"""Token-id prompt table construction with deterministic deduplication."""

from __future__ import annotations

import hashlib
from collections import OrderedDict

from .t1 import render_t1


def _chat_tokens(tokenizer, user_text, date_string="26 Jul 2024"):
    messages = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": user_text}]
    kwargs = {"tokenize": True, "add_generation_prompt": True, "return_tensors": None, "return_dict": False}
    try:
        ids = tokenizer.apply_chat_template(messages, date_string=date_string, **kwargs)
    except TypeError:
        ids = tokenizer.apply_chat_template(messages, **kwargs)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    return tuple(int(x) for x in ids)


def build_prompt_table(tokenizer, dataset, rows, n_players, mode="M1", reference=None, background=None):
    """Return ``(records, unique_prompts)`` in token-id lexicographic order.

    Each record retains sample/coalition identity while ``unique_prompts`` is
    the deduplicated token sequence table used by inference.
    """
    unique = OrderedDict()
    pending = []
    for sample_index, row in enumerate(rows):
        for coalition in range(2**n_players):
            members = {j for j in range(n_players) if (coalition >> (n_players - 1 - j)) & 1}
            text = render_t1(dataset, row, members, mode, reference, background)
            token_ids = _chat_tokens(tokenizer, text)
            uid = hashlib.sha256(bytes().join(int(t).to_bytes(8, "big", signed=False) for t in token_ids)).hexdigest()[:24]
            unique.setdefault(token_ids, {"prompt_uid": uid, "token_ids": token_ids, "text": text})
            pending.append({"sample_index": sample_index, "coalition": coalition, "prompt_uid": uid, "token_ids": token_ids})
    ordered = sorted(unique.values(), key=lambda item: item["token_ids"])
    order = {item["prompt_uid"]: i for i, item in enumerate(ordered)}
    for item in pending:
        item["prompt_order"] = order[item["prompt_uid"]]
    pending.sort(key=lambda item: (item["sample_index"], item["coalition"]))
    return pending, ordered
