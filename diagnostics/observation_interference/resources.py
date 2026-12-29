"""Keep diagnostic temporary files and runtime caches inside the workspace."""
import contextlib
import os
from pathlib import Path
import shutil
import tempfile

from .progress import emit

ROOT = Path(__file__).resolve().parents[2]
TEMP_ROOT = ROOT / "tmp"


@contextlib.contextmanager
def workspace_runtime():
    TEMP_ROOT.mkdir(exist_ok=True)
    previous_tempdir = tempfile.tempdir
    with tempfile.TemporaryDirectory(prefix="observation-", dir=TEMP_ROOT) as directory:
        paths = dict(TMPDIR=directory, TMP=directory, TEMP=directory,
                     RAY_TMPDIR=str(TEMP_ROOT), XDG_CACHE_HOME=f"{directory}/cache",
                     XDG_CONFIG_HOME=f"{directory}/config", VLLM_CONFIG_ROOT=f"{directory}/config/vllm",
                     MPLCONFIGDIR=f"{directory}/matplotlib", TRITON_CACHE_DIR=f"{directory}/triton",
                     TORCHINDUCTOR_CACHE_DIR=f"{directory}/inductor", HF_MODULES_CACHE=f"{directory}/hf_modules",
                     VLLM_CACHE_ROOT=f"{directory}/vllm")
        previous = {key: os.environ.get(key) for key in paths}
        os.environ.update(paths)
        tempfile.tempdir = directory
        try:
            yield Path(directory)
        finally:
            tempfile.tempdir = previous_tempdir
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def ray_options(kwargs):
    # A short shared root keeps Ray's generated Unix socket paths below 108 bytes.
    # Each local Ray instance still has its own timestamp/PID session directory.
    options = dict(kwargs)
    # Plasma is shared memory; keep its mmap backing files off the network filesystem.
    options.setdefault("object_store_memory", 16 * 1024**3)
    return dict(options, address="local", _temp_dir=str(TEMP_ROOT),
                _plasma_directory="/dev/shm")


def clean_ray_session(directory):
    if directory is None:
        return
    path = Path(directory)
    if path.parent != TEMP_ROOT or not path.name.startswith("session_"):
        raise ValueError(f"Refusing to clean an unrelated Ray directory: {path}")
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        pass
    except OSError as error:
        emit("ray/cleanup_pending", path=path, reason=str(error))
