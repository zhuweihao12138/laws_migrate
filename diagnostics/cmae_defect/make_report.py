"""Analyze saved transitions and render tables, plots, and a Chinese report."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from .analyze_cmae import analyze_file, analyze_occlusion
from .load_models import prepare_models
from .read_wandb import fetch_history


def _write_csv(path: Path, rows: list[dict]):
    if not rows: return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def _flatten(results):
    token_rows = []; group_rows = []
    for result in results:
        for row in result["token_stats"]:
            token_rows.append({"model": result["model"], "task_type": result["task_type"], **row})
        for row in result["group_stats"]:
            group_rows.append({"model": result["model"], "task_type": result["task_type"], **row})
    return token_rows, group_rows


def _aggregate(rows, keys, value):
    grouped = defaultdict(list)
    for row in rows: grouped[tuple(row[k] for k in keys)].append(float(row[value]))
    return [{**dict(zip(keys, key)), "mean": sum(values)/len(values), "count": len(values)}
            for key, values in grouped.items()]


def _plot_probability(token_rows, out):
    models = sorted({r["model"] for r in token_rows}); bins = ["p<=0.01", "0.01<p<=0.05", "0.05<p<=0.2", "0.2<p<=0.5", "p>0.5"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for model in models:
        subset = [r for r in token_rows if r["model"] == model]
        by_bin = {}
        for bin_name in bins:
            values = [r for r in subset if r["bin"] == bin_name]
            by_bin[bin_name] = {key: sum(float(r[key]) for r in values) / len(values) for key in ("token_ratio", "gradient_ratio")} if values else {}
        axes[0].plot(bins, [by_bin.get(b, {}).get("token_ratio", 0) for b in bins], marker="o", label=model)
        axes[1].plot(bins, [by_bin.get(b, {}).get("gradient_ratio", 0) for b in bins], marker="o", label=model)
    axes[0].set_title("Token 概率分布"); axes[1].set_title("CMAE 学习力量分布")
    for ax in axes: ax.tick_params(axis="x", rotation=35); ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def _plot_groups(group_rows, out):
    models = sorted({r["model"] for r in group_rows}); groups = ["key", "ordinary"]
    fig, ax = plt.subplots(figsize=(10, 5)); width = .8 / max(1, len(models))
    for index, model in enumerate(models):
        vals = []
        for group in groups:
            subset = [r["gradient_ratio"] for r in group_rows if r["model"] == model and r["group"] == group]
            vals.append(sum(subset)/len(subset) if subset else 0)
        ax.bar([i + index*width for i in range(len(groups))], vals, width, label=model)
    ax.set_xticks([i + width for i in range(len(groups))], groups); ax.set_ylabel("gradient ratio")
    ax.set_title("关键片段与普通片段的 CMAE 学习力量"); ax.legend(); fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


def render_report(output_dir: Path, wandb_rows: int = 0):
    analysis_files = sorted(output_dir.glob("analysis_*.jsonl")); results = []
    for path in analysis_files:
        with path.open() as handle:
            results.extend(json.loads(line) for line in handle if line.strip())
    token_rows, group_rows = _flatten(results)
    _write_csv(output_dir / "token_statistics.csv", token_rows); _write_csv(output_dir / "segment_statistics.csv", group_rows)
    if token_rows: _plot_probability(token_rows, output_dir / "probability_distribution.png")
    if token_rows:
        # Keep the explicit name from the experiment plan as an alias.
        _plot_probability(token_rows, output_dir / "cmae_gradient_distribution.png")
    if group_rows: _plot_groups(group_rows, output_dir / "key_vs_nonkey_gradient.png")
    occlusion_rows = []
    for path in sorted(output_dir.glob("action_occlusion_*.jsonl")):
        with path.open() as handle:
            occlusion_rows.extend(json.loads(line) for line in handle if line.strip())
    _write_csv(output_dir / "action_occlusion.csv", occlusion_rows)
    models = sorted({r["model"] for r in results})
    report = ["# CMAE 缺陷诊断报告", "", f"分析模型：{', '.join(models) or '无'}。", f"WandB 记录行数：{wandb_rows}。", ""]
    report += ["## 看什么", "", "CMAE 只对模型认为难预测的 token（p ≤ 0.2）继续训练。报告比较动作相关片段和普通片段得到的学习力量。", ""]
    for model in models:
        rows = [r for r in group_rows if r["model"] == model]
        def combined(group):
            selected = [r for r in rows if r["group"] == group]
            tokens = sum(int(r["token_count"]) for r in selected)
            active = sum(float(r["active_ratio"]) * int(r["token_count"]) for r in selected)
            gradient = sum(float(r["gradient_sum"]) for r in selected)
            total_gradient = sum(float(r["gradient_sum"]) for r in rows)
            all_tokens = sum(int(r["token_count"]) for r in rows)
            return {"token_ratio": tokens / all_tokens if all_tokens else 0.0,
                    "active_ratio": active / tokens if tokens else 0.0,
                    "gradient_ratio": gradient / total_gradient if total_gradient else 0.0}
        key = combined("key"); ordinary = combined("ordinary")
        report.append(f"### {model}")
        report.append(f"- 关键片段：{key['token_ratio']:.1%} token，{key['active_ratio']:.1%} 仍被 CMAE 保留，获得 {key['gradient_ratio']:.1%} 学习力量。")
        report.append(f"- 普通片段：{ordinary['token_ratio']:.1%} token，{ordinary['active_ratio']:.1%} 仍被 CMAE 保留，获得 {ordinary['gradient_ratio']:.1%} 学习力量。")
        occluded = [float(r["log_probability_delta"]) for r in occlusion_rows if r.get("model") == model]
        report.append(f"- 遮挡片段后动作 log 概率平均下降：{sum(occluded)/len(occluded):.4f}（{len(occluded)} 次）。" if occluded else "- 没有遮挡结果。")
        report.append("")
    report += ["## 当前结论", "", "如果关键片段的 token 已经较容易预测、但普通片段中的低概率 token 持续获得大部分学习力量，同时遮挡关键片段会明显改变动作概率，那么 CMAE 存在可观察的学习力量分配问题。", "", "本报告只诊断 CMAE，不等同于 PAW_USE_WEIGHT 的最终训练效果证明。"]
    (output_dir / "cmae_defect_report.md").write_text("\n".join(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-cache", type=Path, default=Path(__file__).parent / "model_cache")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "outputs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-wandb", action="store_true")
    parser.add_argument("--project", default="verl_agent_alfworld_qwen2.5_1.5b")
    args = parser.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = prepare_models(args.model_cache, merge=False)
    wandb_rows = 0 if args.skip_wandb else fetch_history(args.output_dir / "wandb_summary.csv", args.project)
    for name in ("base", "step120", "step160"):
        transition = args.output_dir / f"transitions_{name}.jsonl"
        if not transition.exists(): continue
        if not Path(paths[name]).exists():
            print(f"[analysis] model path missing for {name}: {paths[name]}")
            continue
        analysis = args.output_dir / f"analysis_{name}.jsonl"
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        tokenizer = AutoTokenizer.from_pretrained(paths[name], trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(paths[name], torch_dtype=torch.bfloat16 if args.device.startswith("cuda") else torch.float32, trust_remote_code=True, low_cpu_mem_usage=True).to(args.device).eval()
        analyze_file(model, tokenizer, transition, analysis, args.device)
        analyze_occlusion(model, tokenizer, transition, args.output_dir / f"action_occlusion_{name}.jsonl", args.device)
        del model
    render_report(args.output_dir, wandb_rows)


if __name__ == "__main__": main()
