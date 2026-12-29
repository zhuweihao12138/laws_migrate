"""Select an idle physical GPU pair without assuming device indices."""
import contextlib
import csv
import fcntl
import io
import itertools
import os
import subprocess

from .progress import emit
from .resources import TEMP_ROOT


def inventory():
    def query(args):
        return subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                                       text=True, stderr=subprocess.STDOUT, timeout=20)

    rows = csv.reader(io.StringIO(query(["--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu"])))
    devices = []
    for row in rows:
        idx, uuid, name, total, used, util = [v.strip() for v in row]
        devices.append(dict(index=idx, uuid=uuid, name=name, total=int(total), used=int(used), util=int(util)))
    processes = query(["--query-compute-apps=gpu_uuid,pid"])
    busy = {row[0].strip() for row in csv.reader(io.StringIO(processes)) if row}
    for gpu in devices:
        gpu["idle"] = gpu["uuid"] not in busy and gpu["used"] <= 1024 and gpu["util"] <= 5
    return devices


@contextlib.contextmanager
def selected_pair(explicit=None):
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    devices = inventory()
    override = explicit if explicit is not None else os.environ.get("CUDA_VISIBLE_DEVICES")
    if override is not None:
        requested = [item.strip() for item in override.split(",") if item.strip()]
        if len(requested) != 2 or len(set(requested)) != 2:
            raise ValueError("Two distinct GPUs are required (checkpoint world size = 2).")
        pair = []
        for item in requested:
            matches = [g for g in devices if item in (g["index"], g["uuid"])]
            if len(matches) != 1:
                raise ValueError(f"Unknown physical GPU: {item}")
            pair.append(matches[0])
        candidates = [pair]
    else:
        candidates = list(itertools.combinations([g for g in devices if g["idle"]], 2))
        candidates.sort(key=lambda p: (p[0]["name"] == p[1]["name"], min(g["total"] - g["used"] for g in p)), reverse=True)
    locks, chosen = [], None
    lock_dir = TEMP_ROOT / "observation_gpu_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    try:
        for candidate in candidates:
            current = []
            try:
                for gpu in sorted(candidate, key=lambda g: g["uuid"]):
                    path = lock_dir / f"{gpu['uuid']}.lock"
                    stream = path.open("a")
                    current.append(stream)
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                refreshed = {g["uuid"]: g for g in inventory()}
                if override is None and not all(refreshed[g["uuid"]]["idle"] for g in candidate):
                    raise BlockingIOError("GPU became busy")
                chosen, locks = candidate, current
                break
            except BlockingIOError:
                for stream in current:
                    stream.close()
        if chosen is None:
            raise RuntimeError("No idle, unlocked GPU pair. Set --gpus i,j to select devices explicitly.")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(g["index"] for g in chosen)
        for logical, gpu in enumerate(chosen):
            emit("gpu", logical=logical, physical=gpu["index"], name=gpu["name"], free_mb=gpu["total"] - gpu["used"])
        yield list(chosen)
    finally:
        for stream in locks:
            stream.close()
