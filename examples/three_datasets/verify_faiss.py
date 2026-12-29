"""Exercise the same FP16 GPU cloning and search path as DenseRetriever."""

import os
import sys
from pathlib import Path

import faiss
import numpy as np


def main():
    module = Path(faiss.__file__).resolve()
    print(f"FAISS: {module}, CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES')}", flush=True)
    if not module.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("FAISS is outside the active environment. Check PYTHONPATH.")
    count = faiss.get_num_gpus()
    if count < 1:
        raise RuntimeError("FAISS cannot see a GPU.")
    rng = np.random.default_rng(5)
    vectors = rng.standard_normal((1024, 768), dtype=np.float32)
    faiss.normalize_L2(vectors)
    cpu = faiss.IndexFlatIP(768)
    cpu.add(vectors)
    options = faiss.GpuMultipleClonerOptions()
    options.useFloat16 = True
    options.shard = True
    gpu = faiss.index_cpu_to_all_gpus(cpu, co=options)
    # Query across shard boundaries and verify the original global IDs.
    ids = np.linspace(0, len(vectors) - 1, 16, dtype=np.int64)
    scores, hits = gpu.search(vectors[ids], 3)
    np.testing.assert_array_equal(hits[:, 0], ids)
    np.testing.assert_allclose(scores[:, 0], 1.0, atol=0.005)
    print(f"FAISS FP16 search passed on {count} GPU(s)")


if __name__ == "__main__":
    main()
