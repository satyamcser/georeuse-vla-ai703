"""Paired full-join CPU benchmark with the preceding NumPy finite-check reference."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from georeuse.experiments.vla_cache_geometry_join import join_post_attention_tokens_with_geometry
from georeuse.geometry import TokenCorrespondence
from georeuse.transport import geometric_plan


def reference_pair(values):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (2,) or not np.all(np.isfinite(values)):
        return None
    return (float(values[0]), float(values[1]))


def reference_triple(values):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        return None
    return (float(values[0]), float(values[1]), float(values[2]))


@contextmanager
def finite_reference(enabled):
    pair, triple = geometric_plan._finite_pair, geometric_plan._finite_triple
    if enabled:
        geometric_plan._finite_pair = reference_pair
        geometric_plan._finite_triple = reference_triple
    try:
        yield
    finally:
        geometric_plan._finite_pair, geometric_plan._finite_triple = pair, triple


def make_correspondence(kind):
    rng = np.random.default_rng(703)
    size = 256
    targets = np.arange(size)
    valid = np.ones(size, dtype=np.bool_)
    pixels = rng.normal(size=(size, 2))
    points = rng.normal(size=(size, 3))
    if kind != "same":
        targets = np.roll(targets, 3)
    if kind == "mixed":
        valid[::5] = False
        targets[::7] = 0
    if kind == "nonfinite":
        pixels[::7, 0] = np.nan
        points[::11, 1] = np.inf
    return TokenCorrespondence(
        source_token_indices=np.arange(size), target_token_indices=targets,
        source_pixels=np.zeros((size, 2)), target_pixels=pixels,
        world_points_m=points, valid_mask=valid,
    )


def verify_equivalence():
    checked = 0
    for kind in ("same", "moved", "mixed", "nonfinite"):
        correspondence = make_correspondence(kind)
        for count in (0, 32, 128, 256):
            for transport in (False, True):
                for collisions in (False, True):
                    kwargs = dict(
                        stream="wrist", remaining_token_ids=tuple(range(257, 257 + count)),
                        token_offset=257, correspondence=correspondence,
                        allow_transport=transport, drop_target_collisions=collisions,
                    )
                    actual = join_post_attention_tokens_with_geometry(**kwargs)
                    with finite_reference(True):
                        expected = join_post_attention_tokens_with_geometry(**kwargs)
                    if actual != expected:
                        raise AssertionError(
                            f"Join mismatch: {kind}, {count}, {transport}, {collisions}"
                        )
                    checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = verify_equivalence()
    correspondence = make_correspondence("mixed")
    rows = []
    for count in (32, 128, 256):
        kwargs = dict(
            stream="wrist", remaining_token_ids=tuple(range(257, 257 + count)),
            token_offset=257, correspondence=correspondence,
        )
        samples = {"numpy_reference": [], "scalar_checks": []}
        for reference in (True, False):
            with finite_reference(reference):
                for _ in range(30):
                    join_post_attention_tokens_with_geometry(**kwargs)
        for repeat in range(21):
            order = (True, False) if repeat % 2 == 0 else (False, True)
            for reference in order:
                with finite_reference(reference):
                    started = time.perf_counter_ns()
                    for _ in range(50):
                        join_post_attention_tokens_with_geometry(**kwargs)
                    elapsed_us = (time.perf_counter_ns() - started) / 50 / 1000
                samples["numpy_reference" if reference else "scalar_checks"].append(elapsed_us)
        rows.append({
            "candidate_count": count, "samples_us": samples,
            "median_us": {name: statistics.median(values) for name, values in samples.items()},
            "median_paired_delta_us": statistics.median([
                new - old for new, old in zip(samples["scalar_checks"],
                                              samples["numpy_reference"], strict=True)
            ]),
        })
    payload = {
        "equivalence_configurations": checked, "python": platform.python_version(),
        "numpy": np.__version__, "rows": rows,
        "source_sha256": hashlib.sha256(Path(geometric_plan.__file__).read_bytes()).hexdigest(),
        "reference": "Only finite helpers replaced with preceding NumPy implementation; "
                     "all production joining, validation, decisions and collision logic retained.",
        "limitation": "Synthetic CPU workload; not GPU/rollout speedup evidence.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"equivalence_configurations": checked, "rows": [
        {key: value for key, value in row.items() if key != "samples_us"} for row in rows
    ]}, indent=2))


if __name__ == "__main__":
    main()
