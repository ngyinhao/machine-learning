import hashlib
import json
from mimetypes import guess_type
from pathlib import Path
from shutil import copyfile, copytree


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SITE_ROOT = PROJECT_ROOT / "sites" / "warehouse-rl-lab"
SIMULATOR_FILES = ("agents.py", "warehouse.py", "fleet.py", "fulfillment.py", "dashboard_api.py", "study_evaluation.py")


def simulator_provenance():
    source_hash = hashlib.sha256()
    for filename in SIMULATOR_FILES:
        contents = (PROJECT_ROOT / filename).read_text(encoding="utf-8")
        source_hash.update(filename.encode() + b"\0" + contents.encode() + b"\0")
    return {"simulator_sha256": source_hash.hexdigest()}


def main():
    output = SITE_ROOT / "dist"
    output.mkdir(parents=True, exist_ok=True)
    for filename in (
        "site.css", "styles.css", "dashboard.js", "episode-grid.js", "warehouse-map.js", "training-metrics.js",
        "runs.css", "runs.js",
    ):
        copyfile(PROJECT_ROOT / "web" / filename, output / filename)
    for filename in SIMULATOR_FILES:
        copyfile(PROJECT_ROOT / filename, output / filename)
    for filename in ("browser-api.js", "training-worker.mjs", "site_bridge.py"):
        copyfile(PROJECT_ROOT / "web" / "hosted" / filename, output / filename)

    html = (PROJECT_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    html = html.replace(
        '  <script src="/episode-grid.js" defer></script>',
        '  <script src="/browser-api.js" defer></script>\n  <script src="/episode-grid.js" defer></script>',
    )
    (output / "train").mkdir(exist_ok=True)
    (output / "train" / "index.html").write_text(html, encoding="utf-8")
    (output / "provenance.json").write_text(json.dumps(simulator_provenance()), encoding="utf-8")
    copyfile(PROJECT_ROOT / "web" / "runs.html", output / "runs.html")
    copytree(
        PROJECT_ROOT / "web" / "factory",
        output / "factory",
        dirs_exist_ok=True,
        ignore=lambda _directory, names: ["vendor"] if "vendor" in names else [],
    )
    floor = (PROJECT_ROOT / "web" / "factory" / "floor.html").read_text(encoding="utf-8")
    floor = floor.replace(
        '  <script type="module" src="/factory/factory.js"></script>',
        '  <script src="/browser-api.js" defer></script>\n  <script type="module" src="/factory/factory.js"></script>',
    )
    (output / "factory" / "floor.html").write_text(floor, encoding="utf-8")
    (output / "index.html").write_text(floor, encoding="utf-8")

    worker_output = SITE_ROOT / "worker-dist"
    (worker_output / "server").mkdir(parents=True, exist_ok=True)
    hosted = PROJECT_ROOT / "web" / "hosted"
    copytree(hosted / "drizzle", worker_output / "drizzle", dirs_exist_ok=True)
    assets = {}
    for asset in sorted(output.rglob("*")):
        if not asset.is_file():
            continue
        media_type = {".js": "text/javascript", ".mjs": "text/javascript", ".py": "text/x-python"}.get(
            asset.suffix, guess_type(asset.name)[0]
        )
        assets[f"/{asset.relative_to(output).as_posix()}"] = {
            "type": f"{media_type}; charset=utf-8",
            "content": asset.read_text(encoding="utf-8"),
        }
    worker = (hosted / "run-worker.js").read_text(encoding="utf-8")
    (worker_output / "server" / "index.js").write_text(
        worker.replace("__STATIC_ASSETS__", json.dumps(assets), 1), encoding="utf-8"
    )
    print(f"Built ChatGPT Site Worker in {worker_output}")


if __name__ == "__main__":
    main()
