import numpy as np
import pytest
import torch

from verl import DataProto
from verl.trainer.ppo.joint_update import split_joint_batches


def _batch(size):
    values = torch.arange(size, dtype=torch.long).unsqueeze(-1)
    return DataProto.from_dict(
        tensors={"values": values},
        non_tensors={"row_id": np.arange(size, dtype=np.int64)},
    )


def test_split_joint_batches_preserves_order_and_equal_chunk_count():
    a_chunks, w_chunks, plan = split_joint_batches(
        _batch(16), _batch(25),
        alfworld_max_mini_batch=8,
        webshop_max_mini_batch=4,
        alfworld_alignment=2,
        webshop_alignment=2,
    )
    assert plan.num_joint_batches == 7
    assert len(a_chunks) == len(w_chunks) == 7
    assert all(len(chunk) <= 8 for chunk in a_chunks)
    assert all(len(chunk) <= 4 for chunk in w_chunks)
    assert all(len(chunk) % 2 == 0 for chunk in a_chunks + w_chunks)
    assert plan.padded_sizes == (16, 26)
    assert plan.chunk_sizes == tuple((len(a), len(w)) for a, w in zip(a_chunks, w_chunks))
    assert np.concatenate([chunk.non_tensor_batch["row_id"] for chunk in a_chunks]).tolist() == list(range(16))
    assert np.concatenate([chunk.non_tensor_batch["row_id"] for chunk in w_chunks]).tolist() == list(range(25)) + [24]


def test_training_sized_batches_need_no_repeated_webshop_rows():
    alfworld, webshop, plan = split_joint_batches(
        _batch(2624), _batch(384), alfworld_alignment=2, webshop_alignment=2,
    )
    assert plan.num_joint_batches == 11
    assert plan.padded_sizes == plan.original_sizes == (2624, 384)
    assert list(map(len, alfworld)) == [240] * 3 + [238] * 8
    assert list(map(len, webshop)) == [36] * 5 + [34] * 6
    for chunks, size in ((alfworld, 2624), (webshop, 384)):
        assert np.concatenate([c.non_tensor_batch["row_id"] for c in chunks]).tolist() == list(range(size))


@pytest.mark.parametrize("ranks", [2, 4])
def test_only_rank_alignment_can_add_rows(ranks):
    alfworld, webshop, plan = split_joint_batches(
        _batch(32), _batch(35), alfworld_alignment=ranks, webshop_alignment=ranks,
    )
    assert len(alfworld) == len(webshop) == 1
    assert plan.padded_sizes == (32, 36)
    assert webshop[0].non_tensor_batch["row_id"].tolist() == list(range(35)) + [34]


def test_rejects_impossible_nonempty_pairing_instead_of_repeating_whole_batches():
    with pytest.raises(ValueError, match="without repeating whole batches"):
        split_joint_batches(_batch(10), _batch(25), 8, 4, 2, 2)


def test_split_joint_batches_rejects_empty_task():
    try:
        split_joint_batches(_batch(0), _batch(2))
    except ValueError as exc:
        assert "non-empty" in str(exc)
    else:
        raise AssertionError("empty joint task batch must fail")
