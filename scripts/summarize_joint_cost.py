"""Summarize five-step ALFWorld/WebShop joint training runs."""

import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean


def measure(directory):
    steps = [json.loads(line) for line in (directory / "steps.jsonl").read_text().splitlines()]
    if [step["step"] for step in steps] != [1, 2, 3, 4, 5]:
        raise ValueError(f"{directory}: expected exactly steps 1-5")
    measured = steps[1:]
    peaks = {}
    with (directory / "gpu.csv").open(newline="") as stream:
        for stamp, gpu, memory in csv.reader(stream, skipinitialspace=True):
            timestamp = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp()
            for step in measured:
                if step["start"] <= timestamp < step["end"]:
                    key = (step["step"], int(gpu))
                    peaks[key] = max(peaks.get(key, 0), int(memory))
    for step in measured:
        for gpu in (0, 1):
            if (step["step"], gpu) not in peaks:
                raise ValueError(f"{directory}: missing GPU {gpu} samples for step {step['step']}")
    seconds = mean(step["timing_s/step"] for step in measured)
    return seconds, seconds * 320 / 3600, max(peaks.values()) / 1024


def delta(value, baseline):
    diff = value - baseline
    return f"{diff:+.2f}（{diff / baseline:+.1%}）"


def summarize(root):
    print("每组运行 5 步，取第 2 至 5 步的平均耗时估算 320 步耗时。显存取这四步内两张卡的单卡最大采样值。\n")
    print("| 算法 | 指标 | 纯 Agent | w/ WM | **w/ ours** | 相对纯 Agent 增量（%） | 相对 w/ WM 增量（%） |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for algo in ("GRPO", "GiGPO"):
        runs = [measure(root / f"{algo.lower()}_{method}") for method in ("agent", "wm", "ours")]
        for metric, (agent, wm, ours) in zip(("平均单步耗时（秒）", "320 步估算耗时（小时）", "单卡峰值显存（GiB）"), zip(*runs)):
            print(f"| {algo} | {metric} | {agent:.2f} | {wm:.2f} | **{ours:.2f}** | "
                  f"{delta(ours, agent)} | {delta(ours, wm)} |")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
