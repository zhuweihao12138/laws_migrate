#!/usr/bin/env python3
"""Read-only Conda/Python inventories, including local installation references."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from zoneinfo import ZoneInfo


REPO = Path(__file__).resolve().parents[1]
KEY_PACKAGES = ("pip", "torch", "vllm", "ray", "verl", "flash-attn")
PROBE = r'''
import importlib.metadata as m
import json, platform, sys
sources = []
for d in m.distributions():
    raw = d.read_text("direct_url.json")
    if raw:
        sources.append({"name": d.metadata.get("Name"), "version": d.version,
                        "source": json.loads(raw)})
print(json.dumps({"python_version": platform.python_version(),
                  "python_full_version": sys.version,
                  "executable": sys.executable, "prefix": sys.prefix,
                  "system": platform.system(), "machine": platform.machine(),
                  "platform": platform.platform(), "install_sources": sources}))
'''


def redact_url(match):
    url = match.group(0)
    parts = urlsplit(url)
    netloc = parts.netloc.rsplit("@", 1)[-1]
    path = re.sub(r"/t/[^/]+", "/t/REDACTED", parts.path)
    query = [(key, "REDACTED" if re.search(
        r"token|password|secret|credential|signature|auth|api.?key", key, re.I
    ) else value) for key, value in parse_qsl(parts.query, keep_blank_values=True)]
    return urlunsplit((parts.scheme, netloc, path, urlencode(query), parts.fragment))


def sanitize(value):
    if isinstance(value, str):
        return re.sub(r"(?:https?|ftp|file|ssh)://[^\s\"'<>]+", redact_url, value)
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    return value


def run(command, environment=None):
    # No activation or importing training packages; disable Python bytecode writes.
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                env=env, timeout=180, cwd=REPO)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"{environment or 'discovery'}: {shlex_join(command)}: {exc}") from exc
    if result.returncode:
        raise RuntimeError(
            f"{environment or 'discovery'}: {shlex_join(command)} "
            f"(exit {result.returncode})\n{result.stderr.strip()}"
        )
    return result.stdout


def shlex_join(command):
    import shlex
    return shlex.join([str(item) for item in command])


def write_json(path, value):
    path.write_text(json.dumps(sanitize(value), indent=2, ensure_ascii=False) + "\n")


def normalized(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def versions(packages):
    return {normalized(p["name"]): p["version"] for p in packages}


def collect(conda, name, prefix, dest, timestamp, git_info, conda_info):
    dest.mkdir()
    python = prefix / ("python.exe" if os.name == "nt" else "bin/python")
    probe = json.loads(run([str(python), "-B", "-c", PROBE], name))
    sources = probe.pop("install_sources")
    pip_packages = json.loads(run([str(python), "-m", "pip", "list", "--format=json"], name))
    pip_freeze = run([str(python), "-m", "pip", "freeze", "--all"], name)
    packages = json.loads(run([conda, "list", "-p", str(prefix), "--json"], name))
    explicit = run([conda, "list", "-p", str(prefix), "--explicit"], name)
    yaml = run([conda, "env", "export", "-p", str(prefix)], name)
    yaml = re.sub(r"^prefix:.*(?:\n|$)", "", yaml, flags=re.M)
    metadata = dict(probe, environment_name=name, exported_at=timestamp,
                    conda_version=conda_info["conda_version"],
                    conda_platform=conda_info["platform"], git=git_info,
                    python_package_count=len(pip_packages),
                    conda_list_record_count=len(packages))
    write_json(dest / "metadata.json", metadata)
    write_json(dest / "conda-packages.json", packages)
    write_json(dest / "pip-packages.json", pip_packages)
    write_json(dest / "install-sources.json", sources)
    for filename, content in (("environment.yml", yaml),
                              ("conda-explicit.txt", explicit),
                              ("pip-freeze.txt", pip_freeze)):
        (dest / filename).write_text(sanitize(content))
    return metadata, versions(pip_packages)


def readme(dest, results):
    lines = ["# Conda 环境快照", "", "本目录记录导出时的安装状态；未打包环境、wheel、源码、模型或数据。", "",
             "## 关键版本", "", "| 环境 | Python | " + " | ".join(KEY_PACKAGES) + " |",
             "|---|---|" + "---|" * len(KEY_PACKAGES)]
    for name, (metadata, packages) in results.items():
        lines.append("| " + " | ".join([name, metadata["python_version"]] +
                     [packages.get(key, "未安装") for key in KEY_PACKAGES]) + " |")
    if len(results) == 2:
        left, right = results
        a, b = results[left][1], results[right][1]
        lines.extend(["", "## Python 包差异", "", "包名统一大小写及 `-`/`_`/`.`；未列出的包版本相同。", "",
                      f"| 包 | {left} | {right} |", "|---|---|---|"])
        for package in sorted(a.keys() | b.keys()):
            if a.get(package) != b.get(package):
                lines.append(f"| {package} | {a.get(package, '未安装')} | {b.get(package, '未安装')} |")
    lines.extend(["", "## 文件说明", "",
                  "- `metadata.json`：Python、平台、导出时间和仓库 Git 状态。未提交源码内容不包含在快照中。",
                  "- `environment.yml`：含 build、channels 和 pip 依赖的环境描述，已移除顶层 prefix。",
                  "- `conda-packages.json`：Conda list 全部记录，可能包含标记为 pypi 的 Python 包。",
                  "- `conda-explicit.txt`：Conda 精确包 URL，只覆盖 Conda 管理的包。",
                  "- `pip-packages.json`：Python 包名和版本；`pip-freeze.txt`：含直接安装引用的完整清单。",
                  "- `install-sources.json`：安装元数据提供的来源路径、URL、哈希和 editable 标记；不推测未知来源。",
                  "", "## 辅助重建", "",
                  "先检查 `install-sources.json` 和 YAML 中的本地路径，准备对应 wheel 与源码，",
                  "并在另存的 YAML 副本中调整失效路径。然后为新环境使用不同的名字：", "",
                  "```bash", "conda env create -n paw-restored -f paw/environment.yml", "```", "",
                  "同平台也可先用 `conda create -n paw-restored --file paw/conda-explicit.txt`",
                  "恢复 Conda 包，再按 YAML 的 pip 部分和来源清单补齐 Python 依赖。",
                  "`pip-freeze.txt` 用于核对，不应直接作为完整重建流程：它可能含 Conda 包、本地 wheel 和 editable 路径。",
                  "`paw310` 同理，替换文件目录和新环境名称。GPU 驱动、系统 CUDA、编译工具及外部数据需另行准备；",
                  "包文件可能不再可下载，认证信息已脱敏，版本快照不保证跨平台或离线重建。", "",
                  "## 再次导出", "", "在仓库根目录运行：", "", "```bash",
                  "python scripts/export_conda_snapshots.py",
                  "python scripts/export_conda_snapshots.py --envs paw paw310 --output-dir environment_snapshots",
                  "```", "", "每次创建独立上海时区时间戳目录，不覆盖历史快照。"])
    (dest / "README.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", nargs="+", default=["paw", "paw310"])
    parser.add_argument("--output-dir", type=Path, default=REPO / "environment_snapshots")
    parser.add_argument("--conda", default=os.environ.get("CONDA_EXE") or shutil.which("conda"))
    args = parser.parse_args()
    dest = None
    try:
        if not args.conda:
            raise RuntimeError("Conda executable not found; use --conda /path/to/conda")
        if len(set(args.envs)) != len(args.envs) or any(
            not re.fullmatch(r"[\w.-]+", n) or n in (".", "..") for n in args.envs
        ):
            raise RuntimeError("Environment names must be unique, simple names without path separators")
        info = json.loads(run([args.conda, "info", "--json"]))
        env_list = json.loads(run([args.conda, "env", "list", "--json"]))
        paths = {}
        for name in args.envs:
            candidates = [Path(p) for p in env_list["envs"] if Path(p).name == name]
            if name == "base":
                candidates = [Path(info["root_prefix"])]
            if len(candidates) != 1:
                raise RuntimeError(f"Environment {name!r}: expected one matching prefix, found {len(candidates)}")
            paths[name] = candidates[0]
        git_info = {"commit": run(["git", "rev-parse", "HEAD"]).strip(),
                    "dirty": bool(run(["git", "status", "--porcelain"]).strip())}
        now = datetime.now(ZoneInfo("Asia/Shanghai"))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        candidate = args.output_dir / now.strftime("%Y%m%dT%H%M%S_%f%z")
        candidate.mkdir(exist_ok=False)
        dest = candidate
        write_json(dest / "status.json", {"status": "incomplete", "environments": args.envs})
        results = {}
        for name, prefix in paths.items():
            print(f"Exporting {name}...", flush=True)
            results[name] = collect(args.conda, name, prefix, dest / name,
                                    now.isoformat(), git_info, info)
        readme(dest, results)
        write_json(dest / "status.json", {"status": "complete", "environments": args.envs})
        print(f"Snapshot saved: {dest}")
        return 0
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        error = sanitize(str(exc))
        if dest is not None:
            write_json(dest / "status.json", {"status": "failed", "error": error})
        print(f"Export failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
