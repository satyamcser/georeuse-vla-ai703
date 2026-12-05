"""Create a fresh private-copy plan and path-bound references from pinned inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from georeuse.experiments.baseline_checkpoint_layout import checkpoint_plan  # noqa: E402

REMOTE = Path("/rhome/satyam/projects/georeuse-vla")


def load(path: Path, expected: str):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Pinned input changed: {path}")
    return json.loads(raw)


def rebase_paths(value, old: str, new: str):
    if type(value) is dict:
        return {
            rebase_paths(key, old, new): rebase_paths(item, old, new) for key, item in value.items()
        }
    if type(value) is list:
        return [rebase_paths(item, old, new) for item in value]
    if type(value) is str and (value == old or value.startswith(old + "/")):
        return new + value[len(old) :]
    return value


def write(path: Path, value) -> None:
    output = path.resolve()
    if not output.is_relative_to(REPO / "analysis") or output.exists():
        raise ValueError("Fresh contained analysis output required")
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with output.open("x") as sink:
        sink.write(payload)
    print(json.dumps({"path": str(output), "sha256": hashlib.sha256(payload.encode()).hexdigest()}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--requirements-sha256", required=True)
    parser.add_argument("--consumption", type=Path, required=True)
    parser.add_argument("--consumption-sha256", required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--output-plan", type=Path, required=True)
    parser.add_argument("--output-requirements", type=Path, required=True)
    parser.add_argument("--output-consumption", type=Path, required=True)
    args = parser.parse_args()

    prior = load(args.plan.resolve(), args.plan_sha256)
    requirements = load(args.requirements.resolve(), args.requirements_sha256)
    consumption = load(args.consumption.resolve(), args.consumption_sha256)
    stage = args.staging_root.resolve()
    if stage.parent != REMOTE / "runs" or stage == Path(prior["staging_root"]):
        raise ValueError("Fresh direct remote run root required")
    plan = checkpoint_plan(prior["source"], prior["source_files"], stage, prior["root"])
    if plan["copy_bytes"] != prior["copy_bytes"] or plan["active_files"] != prior["active_files"]:
        raise ValueError("Rebased private-copy denominator changed")
    old_checkpoint, new_checkpoint = prior["checkpoint"], plan["checkpoint"]
    rebased_requirements = rebase_paths(requirements, old_checkpoint, new_checkpoint)
    rebased_consumption = rebase_paths(consumption, old_checkpoint, new_checkpoint)
    if (
        set(rebased_requirements) != {"model", "components"}
        or set(rebased_consumption) != {"schema", "loader_counts", "installed_weights"}
        or rebased_consumption["schema"] != "georeuse-checkpoint-consumption-reference-v1"
    ):
        raise ValueError("Rebased path-bound reference shape changed")

    write(args.output_plan, plan)
    write(args.output_requirements, rebased_requirements)
    write(args.output_consumption, rebased_consumption)


if __name__ == "__main__":
    main()
