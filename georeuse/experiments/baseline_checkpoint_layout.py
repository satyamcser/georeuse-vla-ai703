"""Opt-in private checkpoint copies and fail-closed setup-write accounting."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path, PurePosixPath

from analysis.stage1_baseline_input_audit import contained, file_pin, identity

ROOTS = (
    Path("/home/satyam/Documents/AI.703"),
    Path("/rhome/satyam/projects/georeuse-vla"),
)
MODEL_SOURCES = ("modeling_prismatic.py", "configuration_prismatic.py")


def write_json(path, value):
    with path.open("x") as sink:
        json.dump(value, sink, indent=2, sort_keys=True, allow_nan=False)
        sink.write("\n")


def validated_manifest(source, files, root):
    if Path(root).resolve() not in ROOTS:
        raise ValueError("Unauthorized checkpoint root")
    source = contained(source, root)
    if not isinstance(files, dict) or not files:
        raise ValueError("Complete independent checkpoint manifest required")
    for name, pin in files.items():
        if not isinstance(name, str):
            raise ValueError("Checkpoint names must be strings")
        relative = PurePosixPath(name)
        if (
            not name
            or relative.is_absolute()
            or ".." in relative.parts
            or str(relative) != name
            or not isinstance(pin, dict)
            or set(pin) != {"path", "bytes", "sha256"}
            or pin["path"] != str(source / name)
            or type(pin["bytes"]) is not int
            or pin["bytes"] < 0
            or not isinstance(pin["sha256"], str)
            or re.fullmatch("[0-9a-f]{64}", pin["sha256"]) is None
        ):
            raise ValueError("Malformed checkpoint pin/path")
    return source


def checkpoint_plan(source, files, staging_root, root):
    """Plan only; no input hashing, model imports or staging writes."""
    source = validated_manifest(source, files, root)
    stage = contained(staging_root, root)
    if stage == source or stage.is_relative_to(source) or source.is_relative_to(stage):
        raise ValueError("Staging must be separate from the original checkpoint")
    omitted, active = {}, {}
    for name, pin in files.items():
        if name.startswith(".cache/"):
            omitted[name] = "historical download cache; not copied or deleted"
        elif any(name.startswith(base + ".back.") for base in ("config.json", *MODEL_SOURCES)):
            omitted[name] = "historical loader backup; not copied or deleted"
        elif ".back." in name:
            raise ValueError("Unrecognized backup may affect original checkpoint discovery")
        else:
            active[name] = dict(pin)
    if not {"config.json", *MODEL_SOURCES} <= set(active):
        raise ValueError("Required mutable config/model sources missing")
    return {
        "root": str(Path(root).resolve()),
        "source": str(source),
        "staging_root": str(stage),
        "checkpoint": str(stage / source.name),
        "source_files": files,
        "active_files": active,
        "omitted_files": omitted,
        "copy_bytes": sum(pin["bytes"] for pin in active.values()),
        "strategy": "independent byte copies only; no symlinks/hardlinks/reflinks",
        "actual_model_loader_validated": False,
        "launch_ready": False,
    }


def checked_source_tree(plan):
    source, root = Path(plan["source"]), Path(plan["root"])
    paths = list(source.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise ValueError("Source checkpoint symlinks are unsupported")
    names = {str(path.relative_to(source)) for path in paths if path.is_file()}
    if names != set(plan["source_files"]):
        raise ValueError("Source checkpoint membership changed")
    metadata = {}
    for name, pin in plan["source_files"].items():
        path = source / name
        if file_pin(path, root) != pin:
            raise ValueError(f"Source content changed: {name}")
        metadata[name] = identity(path.stat())
    return metadata


def materialize_checkpoint(plan=None, *, enabled=False, max_copy_bytes=None):
    if enabled is False:
        return None
    if enabled is not True:
        raise ValueError("Preparation requires explicit boolean opt-in")
    expected = checkpoint_plan(
        plan["source"], plan["source_files"], plan["staging_root"], plan["root"]
    )
    if expected != plan:
        raise ValueError("Checkpoint preparation plan changed")
    if type(max_copy_bytes) is not int or max_copy_bytes < plan["copy_bytes"]:
        raise ValueError("Explicit copy-byte budget is required")
    stage, checkpoint = Path(plan["staging_root"]), Path(plan["checkpoint"])
    if stage.exists():
        raise ValueError("Never overwrite a staging root")
    before = checked_source_tree(plan)
    started = time.monotonic()
    stage.mkdir(parents=True, exist_ok=False)
    checkpoint.mkdir()
    write_json(stage / "preparation-intent.json", plan)
    copied = {}
    try:
        for name, pin in plan["active_files"].items():
            original, target = Path(pin["path"]), checkpoint / name
            target.parent.mkdir(parents=True, exist_ok=True)
            digest, count = hashlib.sha256(), 0
            with original.open("rb") as source, target.open("xb") as sink:
                while chunk := source.read(8 * 1024 * 1024):
                    if count + len(chunk) > pin["bytes"]:
                        raise ValueError(f"Source grew beyond the declared copy budget: {name}")
                    sink.write(chunk)
                    digest.update(chunk)
                    count += len(chunk)
            if (
                count != pin["bytes"]
                or digest.hexdigest() != pin["sha256"]
                or identity(original.stat()) != before[name]
                or (original.stat().st_dev, original.stat().st_ino)
                == (target.stat().st_dev, target.stat().st_ino)
                or target.is_symlink()
            ):
                raise ValueError(f"Independent copy failed: {name}")
            actual = file_pin(target, Path(plan["root"]))
            if actual["sha256"] != pin["sha256"] or actual["bytes"] != pin["bytes"]:
                raise ValueError(f"Copied file changed: {name}")
            copied[name] = actual
        names = {
            str(path.relative_to(Path(plan["source"])))
            for path in Path(plan["source"]).rglob("*")
            if path.is_file()
        }
        if names != set(before) or any(
            identity((Path(plan["source"]) / name).stat()) != saved
            for name, saved in before.items()
        ):
            raise ValueError("Source changed during preparation")
    except BaseException as error:
        try:
            write_json(
                stage / "preparation-status.json",
                {
                    "valid": False,
                    "error_type": type(error).__name__,
                    "copied": copied,
                    "partial_data_preserved": True,
                },
            )
        except OSError:
            pass
        raise
    result = {
        "valid": True,
        "plan": plan,
        "copied": copied,
        "elapsed_seconds": time.monotonic() - started,
        "actual_model_loader_validated": False,
        "launch_ready": False,
    }
    write_json(stage / "preparation-status.json", result)
    return result


def setup_effect_report(prepared=None, model_source_pins=None, *, enabled=False):
    """Verify declared setup effects after setup; never fix a mismatched file."""
    if enabled is False:
        return None
    if enabled is not True:
        raise ValueError("Setup verification requires explicit boolean opt-in")
    if not isinstance(prepared, dict) or prepared.get("valid") is not True:
        raise ValueError("Valid independent-copy evidence required")
    plan, copied = prepared["plan"], prepared["copied"]
    if (
        checkpoint_plan(plan["source"], plan["source_files"], plan["staging_root"], plan["root"])
        != plan
    ):
        raise ValueError("Preparation plan changed")
    root, checkpoint = Path(plan["root"]), Path(plan["checkpoint"])
    if set(copied) != set(plan["active_files"]):
        raise ValueError("Incomplete prepared checkpoint")
    expected_copies = {
        name: {**pin, "path": str(checkpoint / name)} for name, pin in plan["active_files"].items()
    }
    if copied != expected_copies:
        raise ValueError("Prepared copy pins differ from the independent plan")
    if not isinstance(model_source_pins, dict) or set(model_source_pins) != set(MODEL_SOURCES):
        raise ValueError("Independent model source roles required")
    for name, pin in model_source_pins.items():
        path = Path(pin["path"]).resolve()
        if (
            path.name != name
            or path.is_relative_to(checkpoint)
            or path.is_relative_to(Path(plan["source"]))
        ):
            raise ValueError("Model source role must be independently bound outside checkpoints")
        if file_pin(pin["path"], root) != pin:
            raise ValueError(f"Current model source changed: {name}")
    config_original = (Path(plan["source"]) / "config.json").read_bytes()
    if hashlib.sha256(config_original).hexdigest() != plan["active_files"]["config.json"]["sha256"]:
        raise ValueError("Original config changed")
    config = json.loads(config_original)
    config["auto_map"] = {
        "AutoConfig": "configuration_prismatic.OpenVLAConfig",
        "AutoModelForVision2Seq": "modeling_prismatic.OpenVLAForActionPrediction",
    }
    expected_config = json.dumps(config, indent=2).encode()
    expected = {name: dict(pin) for name, pin in copied.items()}
    expected["config.json"].update(
        {
            "sha256": hashlib.sha256(expected_config).hexdigest(),
            "bytes": len(expected_config),
        }
    )
    for name, pin in model_source_pins.items():
        expected[name].update({"sha256": pin["sha256"], "bytes": pin["bytes"]})
    paths = list(checkpoint.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise ValueError("Prepared checkpoint acquired a symlink")
    names = {str(path.relative_to(checkpoint)) for path in paths if path.is_file()}
    additions = names - set(expected)
    backup_counts = {
        "config.json": 1,
        **{
            name: int(copied[name]["sha256"] != model_source_pins[name]["sha256"])
            for name in MODEL_SOURCES
        },
    }
    backup_pins = {}
    for name in additions:
        matches = [
            base
            for base in backup_counts
            if re.fullmatch(re.escape(base) + r"\.back\.\d{8}_\d{6}", name)
        ]
        if len(matches) != 1:
            raise ValueError("Unexpected setup output")
        base = matches[0]
        backup = checkpoint / name
        pin = file_pin(backup, root)
        if pin["sha256"] != copied[base]["sha256"] or pin["bytes"] != copied[base]["bytes"]:
            raise ValueError("Setup backup content mismatch")
        if backup.stat().st_nlink != 1:
            raise ValueError("Setup backup acquired a shared storage inode")
        backup_counts[base] -= 1
        backup_pins[name] = pin
    if any(backup_counts.values()) or not set(expected) <= names:
        raise ValueError("Setup backup/file coverage mismatch")
    actual = {name: file_pin(checkpoint / name, root) for name in expected}
    for name, pin in expected.items():
        if actual[name] != pin:
            raise ValueError(f"Unexpected setup mutation: {name}")
        target, original = checkpoint / name, Path(plan["source"]) / name
        if target.stat().st_nlink != 1 or (target.stat().st_dev, target.stat().st_ino) == (
            original.stat().st_dev,
            original.stat().st_ino,
        ):
            raise ValueError("Setup acquired a shared storage inode")
    checked_source_tree(plan)
    return {
        "valid": True,
        "prepared_file_pins": actual,
        "setup_backup_pins": backup_pins,
        "original_source_pins_unchanged": True,
        "scope": "file effects only, not loaded model/backend consumption proof",
        "actual_model_loader_validated": False,
        "launch_ready": False,
    }
