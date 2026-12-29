"""Hold local CUDA memory through launcher setup and release it by Ray GPU ID."""

import os
import select
import signal
import socket
import struct
import subprocess
import sys
from contextlib import suppress
from uuid import uuid4

SOCKET_ENV = "VERL_GPU_RESERVATION_SOCKET"


def release_gpu_reservation(address, gpu_id):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(30)
        client.connect("\0" + address)
        client.sendall(f"{gpu_id}\n".encode())
        with client.makefile("rb") as response:
            if response.readline(256) != b"released\n":
                raise RuntimeError(f"GPU {gpu_id} did not acknowledge its startup reservation release")


def _hold(percent):
    import torch

    free, _ = torch.cuda.mem_get_info()
    size = free * percent // 100
    if not size:
        raise RuntimeError("No free CUDA memory to reserve")
    allocation = torch.empty(size, dtype=torch.uint8, device="cuda:0")
    print(f"ready {size // (1 << 20)}", flush=True)
    # EOF also releases memory if the launcher is killed without running cleanup.
    sys.stdin.buffer.read()
    del allocation
    torch.cuda.empty_cache()


def _stop_holder(holder):
    try:
        holder.stdin.close()
        return holder.wait(timeout=5)
    except subprocess.TimeoutExpired:
        holder.kill()
        return holder.wait()
    finally:
        holder.stdout.close()


def _reserve_and_run(percent, command):
    gpu_ids = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if not all(gpu_ids) or len(set(gpu_ids)) != len(gpu_ids) or any(any(c.isspace() for c in gpu_id) for gpu_id in gpu_ids):
        raise ValueError("CUDA_VISIBLE_DEVICES must list distinct GPU IDs with no spaces")

    holders = {}
    released = set()
    training = None

    def interrupt(signum, frame):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        for gpu_id in gpu_ids:
            holders[gpu_id] = subprocess.Popen(
                [sys.executable, __file__, "hold", str(percent)],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu_id},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                start_new_session=True,
            )
        for gpu_id, holder in holders.items():
            if not select.select([holder.stdout], [], [], 120)[0]:
                raise RuntimeError(f"Timed out reserving memory on GPU {gpu_id}")
            ready = holder.stdout.readline()
            if not ready.startswith(b"ready "):
                raise RuntimeError(f"Could not reserve memory on GPU {gpu_id}")
            print(f"[gpu reservation] GPU {gpu_id}: reserved {int(ready.split()[1])} MiB", flush=True)

        # An abstract Unix socket needs no shared directory or cleanup on disk.
        address = "verl-gpu-" + uuid4().hex
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind("\0" + address)
            server.listen()
            server.settimeout(0.2)
            training = subprocess.Popen(command, env={**os.environ, SOCKET_ENV: address}, start_new_session=True)
            while training.poll() is None:
                for gpu_id, holder in holders.items():
                    if holder.poll() is not None:
                        raise RuntimeError(f"Reservation process exited early for GPU {gpu_id}")
                try:
                    client, _ = server.accept()
                except TimeoutError:
                    continue
                with client:
                    _, uid, _ = struct.unpack("3i", client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
                    if uid != os.getuid():
                        continue
                    client.settimeout(2)
                    try:
                        with client.makefile("rb") as request:
                            gpu_id = request.readline(256).rstrip(b"\n").decode()
                        if gpu_id in holders:
                            _stop_holder(holders[gpu_id])
                            del holders[gpu_id]
                            released.add(gpu_id)
                            print(f"[gpu reservation] GPU {gpu_id}: released for training", flush=True)
                        client.sendall(b"released\n" if gpu_id in released else b"unknown GPU\n")
                    except (OSError, UnicodeError):
                        continue
            return training.returncode if training.returncode >= 0 else 128 - training.returncode
    finally:
        for holder in holders.values():
            _stop_holder(holder)
        if training is not None and training.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(training.pid, signal.SIGTERM)
            try:
                training.wait(timeout=5)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(training.pid, signal.SIGKILL)
                training.wait()


if __name__ == "__main__":
    mode, percent_arg, *command = sys.argv[1:]
    if not percent_arg.isascii() or not percent_arg.isdecimal() or not 1 <= (percent := int(percent_arg)) <= 100:
        sys.exit("GPU_RESERVE_PERCENT must be an integer from 0 (disabled) to 100")
    if mode == "hold":
        _hold(percent)
    else:
        try:
            sys.exit(_reserve_and_run(percent, command))
        except (OSError, RuntimeError, ValueError) as exc:
            sys.exit(f"[gpu reservation] {exc}")
