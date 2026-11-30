import numpy as np
import pytest

from fairdrift.store.shards import atomic_save_npz, load_shards


def test_atomic_shards_roundtrip(tmp_path):
    atomic_save_npz(tmp_path / "shards" / "000.npz", prompt_uid=np.array(["a", "b"]), value=np.array([1., 2.]))
    atomic_save_npz(tmp_path / "shards" / "001.npz", prompt_uid=np.array(["c"]), value=np.array([3.]))
    got = load_shards(tmp_path / "shards")
    np.testing.assert_array_equal(got["prompt_uid"], ["a", "b", "c"])
    np.testing.assert_array_equal(got["value"], [1., 2., 3.])


def test_shards_do_not_silently_drop_new_raw_fields(tmp_path):
    atomic_save_npz(tmp_path / "000.npz", values=np.array([[.5]]))
    atomic_save_npz(tmp_path / "001.npz", values=np.array([[.6]]), L=np.array([[.4]]))
    with pytest.raises(ValueError, match="schemas differ"):
        load_shards(tmp_path)
