"""Utilities for synchronized multi-task PPO updates."""

import math
from dataclasses import dataclass

from verl import DataProto


@dataclass(frozen=True)
class JointBatchPlan:
    num_joint_batches: int
    original_sizes: tuple[int, ...]
    padded_sizes: tuple[int, ...]
    chunk_sizes: tuple[tuple[int, ...], ...]


def _pad_to_size(data: DataProto, target_size: int) -> DataProto:
    """Pad by repeating the last row while preserving the original order."""
    if len(data) >= target_size:
        return data
    if len(data) == 0:
        raise ValueError("Cannot pad an empty DataProto.")
    extra = target_size - len(data)
    indices = [len(data) - 1] * extra
    return DataProto.concat([data, data.select_idxs(indices)])


def _split_balanced(data: DataProto, chunks: int, alignment: int) -> list[DataProto]:
    """Balance rank-aligned rows, padding only to the next DP multiple."""
    padded_size = math.ceil(len(data) / alignment) * alignment
    units, remainder = divmod(padded_size // alignment, chunks)
    if units == 0:
        raise ValueError(
            f"Cannot form {chunks} non-empty joint mini batches from {len(data)} rows "
            f"with alignment={alignment} without repeating whole batches. "
            "Increase the other task's mini-batch limit or collect more task data."
        )
    padded = _pad_to_size(data, padded_size)
    result, offset = [], 0
    for index in range(chunks):
        size = (units + int(index < remainder)) * alignment
        result.append(padded.slice(offset, offset + size))
        offset += size
    return result


def split_joint_batches(
    alfworld: DataProto,
    webshop: DataProto,
    alfworld_max_mini_batch: int = 256,
    webshop_max_mini_batch: int = 64,
    alfworld_alignment: int = 1,
    webshop_alignment: int = 1,
) -> tuple[list[DataProto], list[DataProto], JointBatchPlan]:
    """Keep the original two-task interface for callers with separate limits."""
    chunks, plan = split_task_batches(
        (alfworld, webshop),
        (alfworld_max_mini_batch, webshop_max_mini_batch),
        (alfworld_alignment, webshop_alignment),
    )
    return chunks[0], chunks[1], plan


def split_task_batches(batches, limits, alignments):
    """Use the smallest common chunk count that respects every task's limit."""
    if len(batches) < 2 or not len(batches) == len(limits) == len(alignments):
        raise ValueError("Expected a limit and alignment for each joint task.")
    sizes = tuple(map(len, batches))
    if min(sizes) <= 0:
        raise ValueError("Joint updates require non-empty task batches.")
    if min(limits) <= 0 or min(alignments) <= 0:
        raise ValueError("Joint mini-batch limits and alignments must be positive.")
    if any(limit % alignment for limit, alignment in zip(limits, alignments)):
        raise ValueError("Each mini-batch limit must be divisible by its alignment.")

    count = max(math.ceil(size / limit) for size, limit in zip(sizes, limits))
    chunks = [_split_balanced(batch, count, alignment) for batch, alignment in zip(batches, alignments)]
    return chunks, JointBatchPlan(
        num_joint_batches=count,
        original_sizes=sizes,
        padded_sizes=tuple(sum(map(len, group)) for group in chunks),
        chunk_sizes=tuple(tuple(map(len, group)) for group in zip(*chunks)),
    )
