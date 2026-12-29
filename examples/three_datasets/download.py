"""Download pinned Search-R1 data and prepare local model snapshots."""
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import tarfile
from contextlib import ExitStack

from huggingface_hub import HfApi, hf_hub_download, snapshot_download


def path(name):
    return Path(os.environ[name])


def assemble(parts, dest, size, compressed=False):
    if dest.exists():
        if dest.stat().st_size != size:
            raise ValueError(f"Unexpected file size: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as out:
        for part in parts:
            with ExitStack() as stack:
                if compressed and tarfile.is_tarfile(part):
                    tar = stack.enter_context(tarfile.open(part))
                    member = next(m for m in tar if m.isfile() and Path(m.name).name == dest.name)
                    src = stack.enter_context(tar.extractfile(member))
                elif compressed:
                    src = stack.enter_context(gzip.open(part))
                else:
                    src = stack.enter_context(open(part, "rb"))
                shutil.copyfileobj(src, out, 8 << 20)
    if tmp.stat().st_size != size:
        raise ValueError(f"Incomplete download: {tmp}")
    tmp.replace(dest)


def snapshot(repo, dest, files):
    revision = dest / ".revision"
    if (dest / "model.safetensors").is_file() and (dest / "config.json").is_file() and revision.exists():
        return
    sha = revision.read_text().strip() if revision.exists() else HfApi().model_info(repo).sha
    snapshot_download(repo, revision=sha, local_dir=dest, allow_patterns=files, max_workers=2)
    revision.write_text(sha)


def dataset(repo, revision, filename):
    repo = "PeterJinGo/" + repo
    info = HfApi().dataset_info(repo, revision=revision, files_metadata=True)
    entry = next(item for item in info.siblings if item.rfilename == filename)
    local = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=info.sha))
    if entry.lfs:
        digest = hashlib.sha256()
        with local.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != entry.lfs.sha256:
            raise ValueError(f"Checksum mismatch: {local}")
    return local


def questions():
    import pandas as pd
    from examples.data_preprocess import preprocess_search_r1_dataset as prep

    prep.system_content = prep.DEFAULT_SYSTEM_CONTENT
    prep.user_content_prefix = prep.DEFAULT_USER_CONTENT_PREFIX
    for split, dest in [("train", path("SEARCH_TRAIN_DATA")), ("test", path("SEARCH_VAL_DATA"))]:
        if dest.exists():
            continue
        source = dataset("nq_hotpotqa_train", "b7d80ab", split + ".parquet")
        frame = pd.read_parquet(source)
        result = frame.apply(lambda row: prep.process_single_row(row, split, row.name), axis=1)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".partial")
        result.to_parquet(tmp, index=False)
        tmp.replace(dest)


def main():
    snapshot("Qwen/Qwen2.5-1.5B-Instruct", path("MODEL_PATH"), ["*.json", "*.safetensors", "merges.txt"])
    questions()
    assets = path("SEARCH_ASSETS_DIR")
    snapshot("intfloat/e5-base-v2", assets / "e5-base-v2", ["*.json", "model.safetensors", "vocab.txt"])
    index = path("SEARCH_INDEX_PATH")
    parts = (dataset("wiki-18-e5-index", "a4d3116", name) for name in ("part_aa", "part_ab"))
    assemble(parts, index, 64559075373)
    corpus = assets / "wiki-18.jsonl"
    parts = (dataset("wiki-18-corpus", "69c1c00", name) for name in ["wiki-18.jsonl.gz"])
    assemble(parts, corpus, 14393573105, compressed=True)


if __name__ == "__main__":
    main()
