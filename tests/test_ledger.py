import numpy as np

from fairdrift.ledger.drift import channel_masks, channel_sums, drift_statistics


def test_channels_partition_and_sums():
    masks = channel_masks(4, [0, 2])
    stacked = np.stack(list(masks.values()))
    assert np.all(stacked.sum(axis=0) == 1)
    d = np.arange(16, dtype=float) - 7
    sums = channel_sums(d, 4, [0, 2])
    assert abs(sum(sums.values()) - d.sum()) < 1e-12
    stats = drift_statistics(d, 4, [0, 2])
    assert stats["l1"] == np.abs(d).sum()
    assert 0 <= stats["cancellation_ratio"] <= 1
