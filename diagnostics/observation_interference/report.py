"""CPU-only CSV/PNG/Chinese report generation from atomic result units."""
import csv
import itertools
import json
import math
from pathlib import Path
import statistics

from .progress import emit
from .storage import atomic_json

METRICS = ("grpo", "obs_ce", "reply_nll", "action_nll")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys or ["status"])
        writer.writeheader()
        writer.writerows(rows)


def mean_summary(rows, group_keys, value_key):
    groups = {}
    for row in rows:
        value = row.get(value_key)
        if row.get("valid", True) and isinstance(value, (int, float)) and math.isfinite(value):
            groups.setdefault(tuple(row[k] for k in group_keys), []).append(value)
    return [dict(zip(group_keys, key), n=len(values), mean=statistics.mean(values),
                 minimum=min(values), maximum=max(values), negative_fraction=sum(v < 0 for v in values) / len(values))
            for key, values in sorted(groups.items())]


def collect_rows(out):
    norms, cosines, scores, checks, effects, examples = [], [], [], [], [], []
    interventions = {}
    for path in sorted((out / "parts").glob("*/gradients_*.json")):
        unit = json.loads(path.read_text())
        tag = {k: unit[k] for k in ("model", "repeat", "layout")}
        norms.extend(dict(tag, **row) for row in unit["norms"])
        cosines.extend(dict(tag, **row) for row in unit["cosines"])
    for path in sorted((out / "parts").glob("*/intervention_*.json")):
        unit = json.loads(path.read_text())
        tag = {k: unit[k] for k in ("model", "repeat", "mode", "branch", "task")}
        interventions[(unit["model"], unit["repeat"], unit["mode"], unit["branch"])] = unit
        check = dict(tag, **unit.get("update", {}))
        check.update(valid=unit["valid"], reason=unit.get("reason", ""))
        for timing in ("before", "after"):
            for key, value in unit.get("restore_" + timing, {}).items():
                check[f"restore_{timing}_{key}"] = value
        checks.append(check)
        if not unit["valid"]:
            continue
        for probe, after in unit.get("after", {}).items():
            before = unit["before"][probe]
            for metric in METRICS:
                a, b = before.get(metric), after.get(metric)
                valid = isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isfinite(a) and math.isfinite(b)
                scores.append(dict(tag, probe=probe, metric=metric, before=a, after=b,
                                   delta=b-a if valid else None, valid=valid,
                                   reason="" if valid else "metric_unavailable_or_nonfinite"))
            prior = {(x["rank"], x["row_per_rank"]): x for x in before.get("examples", [])}
            for row in after.get("examples", []):
                old = prior.get((row["rank"], row["row_per_rank"]), {})
                a, b = old.get("action_nll"), row.get("action_nll")
                examples.append(dict(tag, probe=probe, **row, before_action_nll=a,
                                     delta_action_nll=b-a if a is not None and b is not None else None))
    for (model, repeat, mode, branch), obs in interventions.items():
        if mode != "native" or not branch.endswith("+obs"):
            continue
        action = interventions.get((model, repeat, mode, branch[:-4]))
        if action is None or not action["valid"] or not obs["valid"]:
            continue
        for probe, with_obs in obs["after"].items():
            without = action["after"].get(probe, {})
            for metric in METRICS:
                a, b = without.get(metric), with_obs.get(metric)
                valid = isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isfinite(a) and math.isfinite(b)
                effects.append(dict(model=model, repeat=repeat, source_task=obs["task"], probe=probe, metric=metric,
                                    action_only=a, action_plus_obs=b, extra_effect=b-a if valid else None,
                                    cross_task=probe.split("/")[-1] != obs["task"], valid=valid,
                                    reason="" if valid else "metric_unavailable_or_nonfinite"))
    return norms, cosines, scores, checks, effects, examples


def figures(out, cosines, scores, effects, norms):
    if not cosines and not scores:
        return []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as error:
        emit("report/figures_unavailable", reason=str(error))
        return []
    paths = []
    components = [f"{t}/{c}" for t in ("alfworld", "webshop") for c in ("grpo", "obs_ce")]
    models = sorted({r["model"] for r in cosines + scores})
    for model in models:
        folder = out / "figures" / model
        folder.mkdir(parents=True, exist_ok=True)
        layouts = sorted({r["layout"] for r in cosines if r["model"] == model})
        for layout in layouts:
            if not any(r["model"] == model and r["layout"] == layout for r in cosines):
                continue
            matrix = np.full((4, 4), np.nan)
            for i, key in enumerate(components):
                if any(r["model"] == model and r["layout"] == layout and r["component"] == key
                       and r["layer"] == "all" and r["valid"] for r in norms):
                    matrix[i, i] = 1
            for row in cosines:
                if row["model"] == model and row["layout"] == layout and row["layer"] == "all" and row["valid"]:
                    i, j = components.index(row["left"]), components.index(row["right"])
                    vals = [r["cosine"] for r in cosines if r["model"] == model and r["layout"] == layout
                            and r["layer"] == "all" and r["left"] == row["left"] and r["right"] == row["right"] and r["valid"]]
                    matrix[i, j] = matrix[j, i] = statistics.mean(vals)
            fig, ax = plt.subplots(figsize=(8, 7))
            im = ax.imshow(np.ma.masked_invalid(matrix), vmin=-1, vmax=1, cmap="coolwarm")
            ax.set_xticks(range(4), components, rotation=35, ha="right")
            ax.set_yticks(range(4), components)
            for i, j in itertools.product(range(4), repeat=2):
                ax.text(j, i, f"{matrix[i,j]:.3f}" if np.isfinite(matrix[i,j]) else "N/A", ha="center", va="center")
            ax.set_title(f"{model}: {layout}; mean of valid repeats")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            path = folder / f"gradient_cosines_{layout}.png"
            fig.savefig(path, dpi=180)
            plt.close(fig)
            paths.append(path)
        layer_rows = [r for r in cosines if r["model"] == model and r["layout"] == "native"
                      and r["layer"].startswith("layer_") and r["left"].split("/")[0] != r["right"].split("/")[0]]
        if layer_rows:
            fig, ax = plt.subplots(figsize=(10, 5))
            for left, right in sorted({(r["left"], r["right"]) for r in layer_rows}):
                layers = sorted({r["layer"] for r in layer_rows})
                vals = [[r["cosine"] for r in layer_rows if r["layer"] == layer and r["left"] == left and r["right"] == right and r["valid"]] for layer in layers]
                ax.plot(range(len(layers)), [statistics.mean(v) if v else np.nan for v in vals], label=f"{left} vs {right}")
            ax.axhline(0, color="black", lw=.7)
            ax.set(xlabel="Decoder layer", ylabel="Gradient cosine", title=model)
            ax.legend(fontsize=7)
            fig.tight_layout()
            path = folder / "layer_cross_task_cosines.png"
            fig.savefig(path, dpi=180)
            plt.close(fig)
            paths.append(path)
        for mode in ("native", "equal_norm"):
            rows = [r for r in (effects if mode == "native" else scores) if r["model"] == model and r["valid"]
                    and r["metric"] == "action_nll" and r["probe"].startswith("common_success/")
                    and (mode == "native" or r["mode"] == mode)]
            if not rows:
                continue
            key = "extra_effect" if mode == "native" else "delta"
            grouped = mean_summary(rows, ["source_task" if mode == "native" else "branch", "probe"], key)
            labels = [f"{r.get('source_task', r.get('branch'))} → {r['probe'].split('/')[-1]}" for r in grouped]
            fig, ax = plt.subplots(figsize=(10, 5))
            x = np.arange(len(grouped))
            means = [r["mean"] for r in grouped]
            ax.bar(x, means)
            ax.errorbar(x, means, yerr=[[r["mean"]-r["minimum"] for r in grouped], [r["maximum"]-r["mean"] for r in grouped]], fmt="none", color="black")
            ax.axhline(0, color="black", lw=.7)
            ax.set_xticks(x, labels, rotation=30, ha="right")
            ax.set(ylabel="Action-content NLL change (+ = worse)", title=f"{model}: {mode}; bars=mean, whiskers=range")
            fig.tight_layout()
            path = folder / ("observation_effects_native.png" if mode == "native" else "equal_norm_effects.png")
            fig.savefig(path, dpi=180)
            plt.close(fig)
            paths.append(path)
    return paths


def generate_report(directory):
    out = Path(directory)
    manifest = json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}
    is_smoke = bool(manifest.get("config", {}).get("smoke", False))
    norms, cosines, scores, checks, effects, examples = collect_rows(out)
    tables = out / "tables"
    for name, rows in (("gradient_norms", norms), ("gradient_cosines", cosines), ("intervention_scores", scores),
                       ("observation_effects", effects), ("update_checks", checks)):
        write_csv(tables / f"{name}.csv", rows)
    tables.mkdir(parents=True, exist_ok=True)
    with (tables / "probe_examples.jsonl").open("w") as file:
        for row in examples:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    # A zero norm is a defined magnitude, though its cosine direction is undefined.
    norm_rows = [dict(row, valid=row["norm_left"] is not None) for row in norms]
    summary = dict(norm_summary=mean_summary(norm_rows, ["model", "layout", "layer", "component"], "norm_left"),
                   gradient_summary=mean_summary(cosines, ["model", "layout", "layer", "left", "right"], "cosine"),
                   observation_extra_effects=mean_summary(effects, ["model", "source_task", "probe", "metric"], "extra_effect"),
                   equal_norm_effects=mean_summary([r for r in scores if r["mode"] == "equal_norm"], ["model", "branch", "probe", "metric"], "delta"),
                   completed_intervention_units=len(checks), invalid_intervention_units=sum(not r["valid"] for r in checks),
                   completed_gradient_units=len(list((out / "parts").glob("*/gradients_*.json"))),
                   repetitions_are_training_seeds=False, smoke=is_smoke)
    if manifest:
        planned = manifest["config"]
        model_count = len(planned.get("selected_models", planned["models"]))
        layouts = planned.get("layouts", ("native", "equal64"))
        summary["expected_gradient_units"] = model_count * planned["replicates"] * len(layouts)
        summary["expected_intervention_units"] = (model_count * planned["replicates"] * 8
                                                   if planned.get("run_interventions", True) else 0)
        summary["all_requested_units_present"] = (summary["completed_gradient_units"] == summary["expected_gradient_units"]
                                                   and len(checks) == summary["expected_intervention_units"])
    paths = figures(out, cosines, scores, effects, norms)
    summary["figures"] = [str(p.relative_to(out)) for p in paths]
    atomic_json(out / "summary.json", summary)
    text = ["# Observation 持续学习失败机制诊断", "",
            ("**这是 smoke 连通性检查：2 目标×8、最多 2 步、mini=16、micro=4；equal64 文件名在此运行中也使用 16。不能作为机制实验结论。**"
             if is_smoke else "正式实验；有效重复数以各行实际记录为准。"), "",
            f"已完成梯度单元：{summary['completed_gradient_units']}；独立干预单元：{len(checks)}；无效干预：{summary['invalid_intervention_units']}。",
            "",
            "这是离线梯度与一步干预，未进行完整训练，也未重新验证用户已经确认的成功率现象。重复是不同采样批次，不是不同训练种子。",
            "",
            "## 先看这三处", "",
            "1. [更新和恢复检查](tables/update_checks.csv)：native 每个分支 attempts=1、updates=1；两次 restored=True；equal_norm 的相对误差≤1%。无效单元不进入均值。",
            "2. [四类梯度](tables/gradient_cosines.csv)：同任务 grpo/obs_ce 与跨任务组合同时看；负余弦表示局部更新方向冲突。空监督、零范数、非有限值保留为空并附原因，不记成 0。",
            "3. [额外 observation 影响](tables/observation_effects.csv)：extra_effect = 同批 action+obs 更新后损失 − action-only 更新后损失。正值表示加入 observation 带来额外损害。",
            "",
            "## 数值摘要", "",
            "下表只列健康成功轨迹上的 action 内容 NLL；其他指标、有效重复数、范围与负值比例见 [summary.json](summary.json)。", "",
            "| 模型 | 更新任务 | 被测任务 | 有效重复 | 额外 NLL 均值 | 最小～最大 |", "|---|---|---|---:|---:|---:|"]
    if manifest and not summary["all_requested_units_present"]:
        text.insert(6, f"**结果不完整：梯度 {summary['completed_gradient_units']}/{summary['expected_gradient_units']}，干预 {len(checks)}/{summary['expected_intervention_units']}。只汇总已有单元，不代表整套实验完成。**\n")
    common_path = out / "common_probe/manifest.json"
    if common_path.exists():
        common = json.loads(common_path.read_text())
        unavailable = [f"{task}: {value['reason']}" for task, value in common.items() if not value["available"]]
        if unavailable:
            text.insert(6, "公共成功动作 probe 不可用（" + "；".join(unavailable) + "）。相关 NLL 表/图不生成有效结论。\n")
    for row in summary["observation_extra_effects"]:
        if row["metric"] == "action_nll" and row["probe"].startswith("common_success/"):
            text.append(f"| {row['model']} | {row['source_task']} | {row['probe'].split('/')[-1]} | {row['n']} | {row['mean']:.6g} | {row['minimum']:.6g}～{row['maximum']:.6g} |")
    if not checks and not cosines:
        text += ["", "尚无 GPU 实验结果；本报告只创建了可检查的空表，不能据此解释失败原因。"]
    text += ["", "## 如何解释", "",
             "若 observation 梯度与本任务 GRPO 一致，却与另一任务 GRPO 冲突，且配对一步干预确实损害另一任务 action NLL，就支持‘单任务有用的监督，在切换后破坏另一任务’这一局部机制。",
             "",
             "若 native 损害明显而相同参数移动长度的 observation 方向不再更差，更新量、裁剪或 Adam 预条件可能参与放大；这两个实验不能单独区分 Adam 动量、二阶矩和权重衰减。若相同移动长度下仍损害，则更支持方向本身存在问题。",
             "",
             "本实验没有单独操纵任务切换后的 Adam 状态，也没有检验失败轨迹的额外监督反馈链；不能将这两点写成已证实原因。GRPO280 与 OBS280 的状态比较还混有历史与采样分布差异，应与同一 checkpoint 内的成对干预一起解释。",
             "",
             "成功轨迹 NLL 是能力保持的局部代理；一步代理变化不能直接等同于多步训练崩溃或成功率变化。完整操作和实验边界见仓库中的 diagnostics/observation_interference/README.md 与 EXPERIMENTS.md。", "",
             "## 图片", ""]
    text.extend(f"![{p.stem}]({p.relative_to(out)})\n" for p in paths)
    (out / "report.md").write_text("\n".join(text) + "\n")
    emit("report/written", report=out / "report.md", gradient_units=summary["completed_gradient_units"], intervention_units=len(checks))
    return summary
