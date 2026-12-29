"""Read local results without models, GPUs, or online tracking access."""
import argparse
import csv
import json
from pathlib import Path

from .recording import TASKS


def analyze(root):
    root = Path(root)
    output = root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    scores = {}
    for mode in ("grpo", "grpo_obs"):
        scores[mode] = {}
        for path in (root / mode / "observation_diagnostics/evaluation").glob("step_*.json"):
            record = json.loads(path.read_text())
            scores[mode][record["step"]] = record["scores"]
    rows = []
    for step in sorted(scores["grpo"].keys() & scores["grpo_obs"].keys()):
        for task in TASKS:
            a, b = scores["grpo"][step][task], scores["grpo_obs"][step][task]
            rows.append(dict(step=step, task=task, grpo_success=a, grpo_obs_success=b, gap=a-b))
    with (output / "onset_timeline.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["step", "task", "grpo_success", "grpo_obs_success", "gap"])
        writer.writeheader()
        writer.writerows(rows)
    state_path = root / "grpo_obs/observation_diagnostics/window_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    lines = ["# GRPO / GRPO+obs 训练诊断", "", "这里只汇总已记录的结果，不根据曲线自动认定根因。", "",
             f"共同评估记录：{len(rows)}；首次差距窗口：{json.dumps(state, ensure_ascii=False)}。", "",
             "查看顺序：测试成功率 → 两任务固定动作 NLL 的变化 → GRPO/CE 梯度 → 参数移动和裁剪 → 失败轨迹。", "",
             "同一窗口的有/无 CE 和等长度位移对照见 replay.py；成功动作 NLL 是局部代理，不能代替真实成功率。"]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    analyze(parser.parse_args().output_dir)
