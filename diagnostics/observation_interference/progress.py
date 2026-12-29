"""Stdlib-only console progress, also useful before importing CUDA or Ray."""
import contextlib
import datetime
import re
import shutil
import threading
import time
import unicodedata


def emit(event, **fields):
    stamp = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    details = " ".join(f"{key}={value}" for key, value in fields.items())
    print(f"[{stamp}] {event} {details}", flush=True)


@contextlib.contextmanager
def heartbeat(event, seconds=15, **fields):
    # Keep stage timing in the log without periodic waiting messages or threads.
    start = time.monotonic()
    emit(event + "/start", **fields)
    try:
        yield
    except BaseException:
        emit(event + "/failed", elapsed_s=round(time.monotonic() - start, 1), **fields)
        raise
    else:
        emit(event + "/done", elapsed_s=round(time.monotonic() - start, 1), **fields)


def result_units(spec):
    """Count committed result units, including resumed work, not elapsed time."""
    from pathlib import Path
    root = Path(spec["output_dir"])
    units = []
    stage = spec["stage"]
    layouts = tuple(spec.get("layouts", ("native", "equal64")))
    collect_probe = bool(spec.get("collect_probe", True))
    for model in spec["selected_models"]:
        if stage in {"all", "smoke", "collect"}:
            for task in ("alfworld", "webshop"):
                names = [f"compute_{i:03d}" for i in range(spec["replicates"])]
                if collect_probe:
                    names.append("probe")
                for name in names:
                    path = root / "batches" / model / task / f"{name}.pkl"
                    units.append((path, path.with_suffix(".complete.json")))
        for repeat in range(spec["replicates"]):
            prefix = root / "parts" / model
            if stage in {"all", "smoke", "gradients"}:
                units.extend((prefix / f"gradients_{repeat:03d}_{layout}.json",) for layout in layouts)
            if stage in {"all", "smoke", "interventions"}:
                branches = [("native", f"{task}-action{suffix}") for task in ("alfworld", "webshop") for suffix in ("", "+obs")]
                branches += [("equal_norm", f"{task}-{component}") for task in ("alfworld", "webshop") for component in ("grpo", "obs_ce")]
                units.extend((prefix / f"intervention_{repeat:03d}_{mode}_{branch}.json",) for mode, branch in branches)
    return units


class ConsoleProgress:
    """One terminal line; verbose driver and Ray output remains in the log."""
    def __init__(self, stream, spec):
        self.stream = stream
        self.units = result_units(spec)
        self.status = "准备运行"
        self.tty = stream.isatty()
        self.last_draw = 0.
        self.started = time.monotonic()
        self.closed = False
        self.lock = threading.RLock()

    def consume(self, line):
        clean = re.sub(r"\x1b\[[0-9;]*m", "", line)
        match = re.search(r"\[\d{4}-\d{2}-\d{2}T[^\]]+\] ([\w/]+)\s*(.*)", clean)
        if match is None:
            return
        event, details = match.groups()
        fields = dict(re.findall(r"(\w+)=([^\s]+)", details))
        if event.endswith("/start") or event in {"worker/microbatch", "collect/step", "baseline/compute", "baseline/reuse", "intervention/branch", "report/written"}:
            context = " ".join(fields[k] for k in ("model", "task", "batch", "branch", "label") if fields.get(k))
            detail = ""
            if "rows_per_rank" in fields:
                detail = " 每卡行数 " + fields["rows_per_rank"]
            elif event == "collect/step":
                detail = f" 交互步 {fields.get('step')}/{fields.get('max_steps')}"
            with self.lock:
                self.status = f"{event.removesuffix('/start')}{detail} {context}".strip()
                self.draw(force=event.endswith("/start"))

    def draw(self, force=False):
        with self.lock:
            if self.closed or not self.tty:
                return
            now = time.monotonic()
            if not force and now - self.last_draw < .25:
                return
            self.last_draw = now
            done = sum(all(path.is_file() for path in unit) for unit in self.units)
            total = len(self.units)
            filled = int(18 * done / total) if total else 0
            count = f"{done}/{total} 单元" if total else "处理中"
            elapsed = int(now - self.started)
            text = f"[{'#' * filled}{'-' * (18-filled)}] {count} {elapsed//60:02d}:{elapsed%60:02d} | {self.status}"
            width = shutil.get_terminal_size(fallback=(120, 24)).columns
            # The escape sequence erases any remaining characters from the old line.
            visible, used = [], 0
            for char in text:
                size = 0 if unicodedata.combining(char) else (2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1)
                if used + size > max(1, width - 1):
                    break
                visible.append(char)
                used += size
            self.stream.write("\r\x1b[2K" + "".join(visible))
            self.stream.flush()

    def finish(self, message):
        with self.lock:
            if self.closed:
                return
            self.status = message
            self.draw(force=True)
            self.stream.write("\n" if self.tty else message + "\n")
            self.stream.flush()
            self.closed = True
