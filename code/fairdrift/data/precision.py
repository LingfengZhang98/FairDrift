"""Design a finite-population precision supplement without replacing S_main."""
from collections import Counter

import numpy as np

from .counterfactual import sensitive_codes


def precision_supplement(records, evaluation, main, dataset="adult", seed=0, min_cell=30, max_extra=500):
    evaluation, main = list(map(int, evaluation)), list(map(int, main))
    if len(set(main)) != len(main) or len(set(evaluation)) != len(evaluation) or not set(main) <= set(evaluation):
        raise ValueError("main must be a unique subset of evaluation")
    if min_cell < 1 or max_extra < 0:
        raise ValueError("invalid cell target or supplementation limit")
    key = lambda index: (sensitive_codes(dataset, records[index]), int(records[index]["label"]))
    population = Counter(key(index) for index in evaluation)
    selected = Counter(key(index) for index in main)
    available = {}
    original = set(main)
    for index in evaluation:
        if index not in original:
            available.setdefault(key(index), []).append(index)
    rng = np.random.RandomState(seed)
    extra, cells = [], []
    for cell in sorted(population, key=lambda item: (selected[item], item)):
        candidates = available.get(cell, [])
        target = min(min_cell, len(candidates))
        n_add = max(0, target - selected[cell])
        if len(extra) + n_add > max_extra:
            raise ValueError("required cell targets exceed the authorized supplementation cap")
        additions = rng.choice(candidates, n_add, replace=False).tolist() if n_add else []
        extra.extend(additions)
        cells.append({"subgroup": list(cell[0]), "label": cell[1], "population_n": population[cell],
                      "main_n": selected[cell], "available_outside_main_n": len(candidates), "target": target,
                      "n_added": n_add, "combined_n": selected[cell] + n_add})
    combined = main + extra
    counts = Counter(key(index) for index in combined)
    if any(not counts[cell] for cell in population):
        raise ValueError("an evaluation cell has no selected record, so design weighting is undefined")
    weights = [population[key(index)] / counts[key(index)] for index in combined]
    return np.asarray(combined, dtype=np.int64), np.asarray(extra, dtype=np.int64), np.asarray(weights, dtype=np.float64), cells
