"""Small, dependency-free reference functions derived from MC (MIT).

These functions are intentionally kept separate from the FairDrift main
implementation and are used only by the §14 golden tests.
"""

from .reference import (
    generate_all_masks,
    get_reward2Iand_mat,
    enumerate_subgroups,
    decompose_aod_zero_fill,
)

__all__ = ["generate_all_masks", "get_reward2Iand_mat", "enumerate_subgroups", "decompose_aod_zero_fill"]
