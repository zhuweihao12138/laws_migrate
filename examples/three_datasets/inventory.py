"""Read package names and builds without copying channel credentials."""
import json
import sys
from importlib.metadata import distributions
from pathlib import Path

print(sys.version.split()[0])
urls = []
for path in sorted((Path(sys.prefix) / "conda-meta").glob("*.json")):
    item = json.loads(path.read_text())
    print("conda", item["name"], item["version"], item["build"])
    url = item["url"]
    if url.startswith("file:"):
        url = "https://conda.anaconda.org/conda-forge/linux-64/" + item["fn"]
    if not url.startswith(("https://repo.anaconda.com/pkgs/", "https://conda.anaconda.org/conda-forge/")):
        raise ValueError(f"Unknown channel for {item['name']}")
    urls.append(url + "#" + item["md5"])
packages = set()
for dist in distributions():
    name = dist.metadata["Name"]
    if name:
        packages.add((name, dist.version))
for name, version in sorted(packages):
    print("python", name, version)
if len(sys.argv) == 2:
    Path(sys.argv[1]).write_text("@EXPLICIT\n" + "\n".join(urls) + "\n")
