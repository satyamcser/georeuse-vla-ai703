"""Run manifest and artifact writing utilities."""

from __future__ import annotations

import hashlib
import json
import platform
import re
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from typing import TypeAlias
except ImportError:  # Python 3.8 simulator environments
    from typing_extensions import TypeAlias  # noqa: UP035

import numpy as np

JsonValue: TypeAlias = Any

_RUN_COMPONENT_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class MetricRecord:
    """One scalar or structured metric event emitted during a run."""

    step: int
    name: str
    value: JsonValue
    split: str = "default"

    def __post_init__(self) -> None:
        if self.step < 0:
            raise ValueError("step must be non-negative")
        if not self.name:
            raise ValueError("metric name must be non-empty")
        if not self.split:
            raise ValueError("metric split must be non-empty")


@dataclass(frozen=True)
class RunManifest:
    """Immutable manifest describing one run directory."""

    run_id: str
    experiment: str
    created_utc: str
    status: str
    config_sha256: str
    python_version: str
    platform: str
    metadata: dict[str, str]
    finished_utc: str | None = None


@dataclass(frozen=True)
class RunPaths:
    """Canonical files and directories for a run."""

    root: Path
    config_json: Path
    manifest_json: Path
    metrics_jsonl: Path
    artifacts_dir: Path


def utc_now_iso() -> str:
    """Return a timezone-explicit UTC timestamp."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_run_component(value: str) -> str:
    """Normalize an experiment or run-id component for filesystem use."""

    stripped = value.strip()
    if not stripped:
        raise ValueError("run component must be non-empty")
    safe = _RUN_COMPONENT_PATTERN.sub("-", stripped).strip(".-")
    if not safe:
        raise ValueError("run component must contain at least one safe character")
    return safe


def build_run_id(experiment: str, *, created_utc: str | None = None) -> str:
    """Build a stable human-readable run id from an experiment name and timestamp."""

    timestamp = created_utc or utc_now_iso()
    compact_time = (
        timestamp.replace("+00:00", "Z")
        .replace(":", "")
        .replace("-", "")
        .replace(".", "")
    )
    return f"{safe_run_component(experiment)}-{safe_run_component(compact_time)}"


def canonical_json_bytes(value: JsonValue) -> bytes:
    """Serialize JSON deterministically for hashing and snapshots."""

    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_json(value: object) -> JsonValue:
    """Convert common numeric containers into strict JSON-compatible values."""

    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError("JSON float values must be finite")
        return value
    if isinstance(value, np.generic):
        return normalize_json(value.item())
    if isinstance(value, np.ndarray):
        return normalize_json(value.tolist())
    if isinstance(value, (list, tuple)):
        return [normalize_json(item) for item in value]
    if isinstance(value, dict):
        normalized: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("JSON object keys must be strings")
            normalized[key] = normalize_json(item)
        return normalized
    raise TypeError(f"unsupported JSON value type: {type(value).__name__}")


def write_json(path: Path, payload: JsonValue) -> None:
    """Write JSON via a same-directory temporary file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def append_jsonl(path: Path, payload: JsonValue) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, ensure_ascii=True))
        handle.write("\n")


class RunArtifactWriter:
    """Writer that owns one reproducible run directory."""

    def __init__(
        self,
        *,
        run_root: Path,
        experiment: str,
        config: object,
        metadata: dict[str, str] | None = None,
        run_id: str | None = None,
        created_utc: str | None = None,
    ) -> None:
        self.experiment = safe_run_component(experiment)
        self.created_utc = created_utc or utc_now_iso()
        self.run_id = safe_run_component(run_id) if run_id is not None else build_run_id(
            self.experiment,
            created_utc=self.created_utc,
        )
        self.config = normalize_json(config)
        self.metadata = dict(metadata or {})
        run_dir = Path(run_root) / self.experiment / self.run_id
        self.paths = RunPaths(
            root=run_dir,
            config_json=run_dir / "config.json",
            manifest_json=run_dir / "manifest.json",
            metrics_jsonl=run_dir / "metrics.jsonl",
            artifacts_dir=run_dir / "artifacts",
        )
        config_hash = sha256_bytes(canonical_json_bytes(self.config))
        self.manifest = RunManifest(
            run_id=self.run_id,
            experiment=self.experiment,
            created_utc=self.created_utc,
            status="created",
            config_sha256=config_hash,
            python_version=platform.python_version(),
            platform=platform.platform(),
            metadata=self.metadata,
        )

    def start(self) -> RunManifest:
        self.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.paths.config_json, self.config)
        self._write_manifest()
        return self.manifest

    def write_artifact_json(self, relative_path: str, payload: object) -> Path:
        path = self.artifact_path(relative_path)
        write_json(path, normalize_json(payload))
        return path

    def append_metric(self, record: MetricRecord) -> None:
        append_jsonl(self.paths.metrics_jsonl, normalize_json(asdict(record)))

    def finalize(
        self,
        *,
        status: str = "completed",
        finished_utc: str | None = None,
    ) -> RunManifest:
        if not status:
            raise ValueError("status must be non-empty")
        self.manifest = replace(
            self.manifest,
            status=status,
            finished_utc=finished_utc or utc_now_iso(),
        )
        self._write_manifest()
        return self.manifest

    def artifact_path(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError("artifact path must be relative and stay inside artifacts_dir")
        path = self.paths.artifacts_dir / candidate
        resolved_parent = path.parent.resolve(strict=False)
        artifacts_root = self.paths.artifacts_dir.resolve(strict=False)
        if resolved_parent != artifacts_root and artifacts_root not in resolved_parent.parents:
            raise ValueError("artifact path escapes artifacts_dir")
        return path

    def _write_manifest(self) -> None:
        write_json(self.paths.manifest_json, normalize_json(asdict(self.manifest)))
