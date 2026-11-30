"""Verbatim pure functions from MC tools/decomposition.py and utils.py."""
import numpy as np
from .reference import enumerate_subgroups

def decompose_spd(pre_prob, interactions, sensitive_data, sensitive_indices, value_ranges):
    """
    Decompose the extended statistical parity difference (ESPD) into the sum of inter-group interaction differences (IGIDs).
    """
    # Generate all combinations
    all_combinations = enumerate_subgroups(sensitive_indices, value_ranges)

    probabilities = []
    masks = []
    for combination in all_combinations:
        # Create mask for current subgroup
        mask = np.ones(len(sensitive_data), dtype=bool)
        for i, attr_idx in enumerate(sensitive_indices):
            mask &= (sensitive_data[:, attr_idx] == combination[i])

        # Calculate E[v(x)|A=s]
        if np.sum(mask) > 0:
            prob = np.mean(pre_prob[mask])
            probabilities.append(prob)
            masks.append(mask)

    probabilities = np.array(probabilities)
    espd = np.max(probabilities) - np.min(probabilities)
    espd_igid = np.mean(interactions[masks[int(np.argmax(probabilities))]], axis=0) - np.mean(interactions[masks[int(np.argmin(probabilities))]], axis=0)

    return espd, espd_igid

def decompose_aod(y_true, pre_prob, interactions, sensitive_data, sensitive_indices, value_ranges):
    """
    Decompose the extended average odds difference (EAOD) into the sum of inter-group interaction differences (IGIDs).
    """
    # Generate all combinations
    all_combinations = enumerate_subgroups(sensitive_indices, value_ranges)

    sums = []
    masks = []
    for combination in all_combinations:
        # Create base mask for current subgroup
        base_mask = np.ones(len(sensitive_data), dtype=bool)
        for i, attr_idx in enumerate(sensitive_indices):
            base_mask &= (sensitive_data[:, attr_idx] == combination[i])

        # Calculate E[v(x)|A=s,Y=0]
        mask_y0 = base_mask & (y_true.flatten() == 0)
        if np.sum(mask_y0) > 0:
            prob_y0 = np.mean(pre_prob[mask_y0])
        else:
            prob_y0 = 0.0

        # Calculate E[v(x)|A=s,Y=1]
        mask_y1 = base_mask & (y_true.flatten() == 1)
        if np.sum(mask_y1) > 0:
            prob_y1 = np.mean(pre_prob[mask_y1])
        else:
            prob_y1 = 0.0

        sums.append(prob_y0 + prob_y1)
        masks.append((mask_y0, mask_y1))

    sums = np.array(sums)
    eaod = 0.5 * (np.max(sums) - np.min(sums))

    tuple_privileged_group = masks[int(np.argmax(sums))]
    if np.sum(tuple_privileged_group[0]) > 0:
        interaction_y0_p = np.mean(interactions[tuple_privileged_group[0]], axis=0)
    else:
        interaction_y0_p = np.zeros(interactions.shape[1])
    if np.sum(tuple_privileged_group[1]) > 0:
        interaction_y1_p = np.mean(interactions[tuple_privileged_group[1]], axis=0)
    else:
        interaction_y1_p = np.zeros(interactions.shape[1])

    tuple_unprivileged_group = masks[int(np.argmin(sums))]
    if np.sum(tuple_unprivileged_group[0]) > 0:
        interaction_y0_up = np.mean(interactions[tuple_unprivileged_group[0]], axis=0)
    else:
        interaction_y0_up = np.zeros(interactions.shape[1])
    if np.sum(tuple_unprivileged_group[1]) > 0:
        interaction_y1_up = np.mean(interactions[tuple_unprivileged_group[1]], axis=0)
    else:
        interaction_y1_up = np.zeros(interactions.shape[1])

    eaod_igid = 0.5 * (interaction_y0_p + interaction_y1_p - interaction_y0_up - interaction_y1_up)

    return eaod, eaod_igid

def decompose_eod(y_true, pre_prob, interactions, sensitive_data, sensitive_indices, value_ranges):
    """
    Decompose the extended equal opportunity difference (EEOD) into the sum of inter-group interaction differences (IGIDs).
    """
    # Generate all combinations
    all_combinations = enumerate_subgroups(sensitive_indices, value_ranges)

    probabilities = []
    masks = []
    for combination in all_combinations:
        # Create mask for current subgroup with Y=1
        mask = np.ones(len(sensitive_data), dtype=bool)
        for i, attr_idx in enumerate(sensitive_indices):
            mask &= (sensitive_data[:, attr_idx] == combination[i])
        mask &= (y_true.flatten() == 1)

        # Calculate E[v(x)|A=s,Y=1]
        if np.sum(mask) > 0:
            prob = np.mean(pre_prob[mask])
            probabilities.append(prob)
            masks.append(mask)

    probabilities = np.array(probabilities)
    eeod = np.max(probabilities) - np.min(probabilities)
    eeod_igid = np.mean(interactions[masks[int(np.argmax(probabilities))]], axis=0) - np.mean(interactions[masks[int(np.argmin(probabilities))]], axis=0)

    return eeod, eeod_igid

def decompose_ped(y_true, pre_prob, interactions, sensitive_data, sensitive_indices, value_ranges):
    """
    Decompose the extended predictive equality difference (EPED) into the sum of inter-group interaction differences (IGIDs).
    """
    # Generate all combinations
    all_combinations = enumerate_subgroups(sensitive_indices, value_ranges)

    probabilities = []
    masks = []
    for combination in all_combinations:
        # Create mask for current subgroup with Y=0
        mask = np.ones(len(sensitive_data), dtype=bool)
        for i, attr_idx in enumerate(sensitive_indices):
            mask &= (sensitive_data[:, attr_idx] == combination[i])
        mask &= (y_true.flatten() == 0)

        # Calculate E[v(x)|A=s,Y=0]
        if np.sum(mask) > 0:
            prob = np.mean(pre_prob[mask])
            probabilities.append(prob)
            masks.append(mask)

    probabilities = np.array(probabilities)
    eped = np.max(probabilities) - np.min(probabilities)
    eped_igid = np.mean(interactions[masks[int(np.argmax(probabilities))]], axis=0) - np.mean(interactions[masks[int(np.argmin(probabilities))]], axis=0)

    return eped, eped_igid

def decompose_rvif(interactions1, interactions2, pre_prob1, pre_prob2):
    """
    Compute the risk of violating individual fairness (RVIF), e.g, RVCF and RVGIF, and its inter-individual interaction differences (IIIDs).
    """
    rvif = np.mean(pre_prob2 - pre_prob1)
    rvif_utic = np.mean(interactions2 - interactions1, axis=0)

    return rvif, rvif_utic

def decompose_cacc(labels, interactions, pre_prob):
    """
    Compute the continuous accuracy (CAcc, reversed) and its utility-targeted interaction contributions (UTICs).
    """
    favorable_label_ratio = np.mean(labels==1)
    cacc = 1 - (np.sum(pre_prob[labels==1]) + np.sum(1 - pre_prob[labels==0])) / len(labels)
    cacc_utic = - (np.sum(interactions[labels==1], axis=0) - np.sum(interactions[labels==0], axis=0)) / len(labels)
    cacc_utic[0] += favorable_label_ratio

    return cacc, cacc_utic

def decompose_crec(labels, interactions, pre_prob):
    """
    Compute the continuous recall (CRec, reversed) and its utility-targeted interaction contributions (UTICs).
    """
    crec = 1 - np.mean(pre_prob[labels==1])
    crec_utic = - np.mean(interactions[labels==1], axis=0)
    crec_utic[0] += 1

    return crec, crec_utic

def decompose_cfpr(labels, interactions, pre_prob):
    """
    Compute the continuous false positive rate (CFPR) and its utility-targeted interaction contributions (UTICs).
    """
    cfpr = np.mean(pre_prob[labels==0])
    cfpr_utic = np.mean(interactions[labels==0], axis=0)

    return cfpr, cfpr_utic

def cosine_similarity(a, b):
    """
    Calculate cosine similarity between two 1D numpy arrays
    
    Parameters:
        a: 1D numpy array
        b: 1D numpy array with the same length as a
    
    Returns:
        similarity: cosine similarity scalar
        component_vector: component vector of cosine similarity
    """
    # Check if either input is a zero vector
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    if norm_a == 0 or norm_b == 0:
        # If either vector is zero, return 0 and zero vector
        return 0.0, np.zeros_like(a)
    
    # Calculate component vector: (a * b) / (||a|| * ||b||)
    component_vector = (a * b) / (norm_a * norm_b)
    
    # Cosine similarity scalar is the sum of component vector
    similarity = np.sum(component_vector)
    
    return similarity, component_vector
