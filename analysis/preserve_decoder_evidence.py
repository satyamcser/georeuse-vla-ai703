"""Read-only SSH evidence verification and immutable local source preservation."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
from pathlib import Path

REMOTE = Path("/rhome/satyam/projects/georeuse-vla")
SSH = [
    "ssh",
    "-i",
    "/home/satyam/.ssh/mlxp_satyam",
    "-o",
    "IdentitiesOnly=yes",
    "-o",
    "IdentityAgent=none",
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "UpdateHostKeys=no",
    "-o",
    "ConnectTimeout=6",
    "satyam@143.248.201.81",
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def collect_pins(root):
    pins = {}

    def visit(value):
        if isinstance(value, dict):
            if "path" in value and "sha256" in value:
                path = Path(value["path"])
                if not path.is_relative_to(REMOTE) or ".." in path.parts:
                    raise ValueError("Source path outside authorized project")
                if str(path) in pins and pins[str(path)] != value["sha256"]:
                    raise ValueError("Conflicting captured source pins")
                pins[str(path)] = value["sha256"]
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for path in root.glob("*.jsonl"):
        for line in path.open():
            visit(json.loads(line))
    visit(json.loads((root / "logs/joint_renderer_device.json").read_text()))
    return pins


def preserve(root, archive, output):
    if output.exists() or archive.exists():
        raise ValueError("Never overwrite an evidence report or source archive")
    root = root.resolve()
    remote_root = REMOTE / "runs" / root.name
    code = (
        "import pathlib,hashlib,json; "
        f"r=pathlib.Path({str(remote_root)!r}); "
        "print(json.dumps({str(p.relative_to(r)):{'bytes':p.stat().st_size,"
        "'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} "
        "for p in r.rglob('*') if p.is_file()}))"
    )
    remote_manifest = json.loads(
        subprocess.run(
            SSH
            + [
                "PYTHONDONTWRITEBYTECODE=1 /rhome/satyam/projects/georeuse-vla/envs/"
                "micromamba/envs/openvla-oft-vla-cache/bin/python -c " + shlex.quote(code)
            ],
            check=True,
            capture_output=True,
            timeout=180,
        ).stdout
    )
    local_names = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if local_names != set(remote_manifest):
        raise ValueError("Local and remote mirror file sets differ")
    for name, witness in remote_manifest.items():
        data = (root / name).read_bytes()
        if len(data) != witness["bytes"] or sha(data) != witness["sha256"]:
            raise ValueError(f"Mirror content mismatch: {name}")
    pins = collect_pins(root)
    launch = {}
    for line in (root / "source_sha256.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = Path(name)
        if not path.is_relative_to(REMOTE) or ".." in path.parts:
            raise ValueError("Launch source outside authorized project")
        launch[str(path)] = digest
    all_sources = dict(pins)
    for name, digest in launch.items():
        if name in all_sources and all_sources[name] != digest:
            raise ValueError("Launch and loaded source pins differ")
        all_sources[name] = digest
    archive.mkdir(parents=True)
    for name, digest in sorted(all_sources.items()):
        data = subprocess.run(
            SSH + ["cat -- " + shlex.quote(name)], check=True, capture_output=True, timeout=30
        ).stdout
        if sha(data) != digest:
            raise ValueError(f"Current remote source no longer matches capture: {name}")
        target = archive / Path(name).relative_to(REMOTE)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as sink:
            sink.write(data)
    report = {
        "remote_root": str(remote_root),
        "local_root": str(root),
        "mirror": remote_manifest,
        "mirror_files": len(remote_manifest),
        "mirror_bytes": sum(r["bytes"] for r in remote_manifest.values()),
        "loaded_source_pins": pins,
        "launch_source_pins": launch,
        "archive_files": len(all_sources),
        "archive": str(archive.resolve()),
        "verification_scope": "Current remote files match recorded hashes; read-only SSH",
        "analyzer_sha256": sha(Path(__file__).read_bytes()),
    }
    with output.open("x") as sink:
        json.dump(report, sink, indent=2, sort_keys=True)
        sink.write("\n")
    print(json.dumps({k: report[k] for k in ("mirror_files", "mirror_bytes", "archive_files")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-root", "source-archive", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    preserve(args.run_root, args.source_archive, args.output)


if __name__ == "__main__":
    main()
