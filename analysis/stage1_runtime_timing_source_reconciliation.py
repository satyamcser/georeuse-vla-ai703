"""Pin the one observed full-policy timing helper through exact imports.

This is deliberately narrower than a manifest union.  The timing helper is
admitted only when the two already-declared consumers import the exact module
and its bytes match the pinned digest.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path


TIMING_HELPER_REMOTE = (
    "/rhome/satyam/projects/georeuse-vla/repo/"
    "analysis/stage1_baseline_timing_report.py"
)
TIMING_HELPER_SHA256 = "8fe470a0c47f02024f655bec83a2cf6745021a2a8198fce57b9edd62ee302740"
CONSUMER_REMOTE_PATHS = (
    "/rhome/satyam/projects/georeuse-vla/repo/baselines/vla_cache/"
    "run_libero_baseline_timing.py",
    "/rhome/satyam/projects/georeuse-vla/repo/georeuse/experiments/"
    "baseline_tokenizer_state.py",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def imports_exact_module(source: bytes, module: str) -> bool:
    """Return true only for an explicit import of *module* in source."""

    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == module:
            return True
        if isinstance(node, ast.Import) and any(
            alias.name == module for alias in node.names
        ):
            return True
    return False


def reconcile(
    *,
    helper: Path,
    consumers: tuple[Path, ...],
    expected_helper_sha256: str = TIMING_HELPER_SHA256,
) -> dict[str, str]:
    """Return the exact helper pin or fail closed.

    The returned key uses the remote evidence path so it can be compared with
    the remote witness source ledger.  Local mirrors are used only to verify
    bytes before a launch is considered.
    """

    helper = helper.resolve()
    if not helper.is_file() or sha256(helper) != expected_helper_sha256:
        raise ValueError("Pinned timing helper changed")
    if len(consumers) != len(CONSUMER_REMOTE_PATHS):
        raise ValueError("Exact timing-helper consumer denominator required")
    for consumer in consumers:
        if not consumer.is_file() or not imports_exact_module(
            consumer.read_bytes(), "analysis.stage1_baseline_timing_report"
        ):
            raise ValueError("Timing helper import association changed")
    return {TIMING_HELPER_REMOTE: expected_helper_sha256}


def add_to_expected_sources(expected: dict[str, str], helper_pin: dict[str, str]) -> dict[str, str]:
    """Add only the independently pinned timing helper to a source set."""

    if type(expected) is not dict or not expected:
        raise ValueError("Complete expected source set required")
    if set(helper_pin) != {TIMING_HELPER_REMOTE}:
        raise ValueError("Only the timing helper may be added")
    if TIMING_HELPER_REMOTE in expected:
        raise ValueError("Timing helper must be absent before reconciliation")
    return dict(sorted({**expected, **helper_pin}.items()))
