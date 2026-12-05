"""CPU-only dependency-stubbed execution of the pinned rollout's image bookkeeping."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class AuditEnv:
    def reset(self):
        self.step_count = 0

    def get_observation(self):
        return {"primary": np.full((4, 4, 3), self.step_count, dtype=np.uint8),
                "wrist": np.full((4, 4, 3), 100 + self.step_count, dtype=np.uint8)}

    def step(self, action):
        self.step_count += 1
        return self.get_observation(), 0, self.step_count == 20, {}


def audit_source(source: str):
    module = ast.parse(source)
    functions = [node for node in module.body
                 if isinstance(node, ast.FunctionDef) and node.name == "run_episode"]
    if len(functions) != 1:
        raise ValueError("Expected exactly one pinned run_episode function")
    rows = []

    def prepare_observation(observation, resize_size):
        return {"full_image": observation["primary"], "wrist_image": observation["wrist"]}, (
            observation["primary"]
        )

    def get_action(cfg, model, observation, task_description, **kwargs):
        previous_cache = kwargs["last_caches"]
        rows.append({
            "query_index": len(rows),
            "current_primary": int(observation["full_image"][0, 0, 0]),
            "previous_primary": int(observation["prev_images"][0][0, 0, 0]),
            "current_wrist": int(observation["wrist_image"][0, 0, 0]),
            "previous_wrist": int(observation["prev_images"][1][0, 0, 0]),
            "cached_primary": previous_cache["primary"] if previous_cache else None,
            "cached_wrist": previous_cache["wrist"] if previous_cache else None,
        })
        cache = {"primary": rows[-1]["current_primary"], "wrist": rows[-1]["current_wrist"]}
        return ([np.zeros(7) for _ in range(8)], cache,
                [observation["full_image"], observation["wrist_image"]],
                {"time_elapsed": 0, "num_static_tokens_primary": 0, "num_static_tokens_wrist": 0})

    def log_message(message, log_file):
        if "Episode error" in message:
            raise AssertionError(message)

    namespace = {
        "GenerateConfig": SimpleNamespace, "deque": deque, "np": np,
        "NUM_ACTIONS_CHUNK": 8, "TASK_MAX_STEPS": {"libero_spatial": 24},
        "prepare_observation": prepare_observation, "get_action": get_action,
        "process_action": lambda action, model_family: action,
        "log_message": log_message,
    }
    isolated = ast.Module(body=functions, type_ignores=[])
    exec(compile(isolated, "<pinned-run-episode-temporal-audit>", "exec"), namespace)
    cfg = SimpleNamespace(num_open_loop_steps=8, num_steps_wait=0,
                          task_suite_name="libero_spatial", model_family="openvla",
                          use_film=False)
    outcome = namespace["run_episode"](cfg, AuditEnv(), "audit", None, 4)
    if not outcome[0] or outcome[3]["episode_step"] != 3 or len(rows) != 3:
        raise AssertionError("Stubbed rollout did not complete exactly three queries")
    cached_rows = [row for row in rows if row["cached_primary"] is not None]
    return {
        "queries": rows,
        "current_as_previous_stream_samples": sum(
            row[f"current_{stream}"] == row[f"previous_{stream}"]
            for row in rows for stream in ("primary", "wrist")
        ),
        "cache_epoch_mismatch_stream_samples": sum(
            row[f"previous_{stream}"] != row[f"cached_{stream}"]
            for row in cached_rows for stream in ("primary", "wrist")
        ),
        "cached_stream_samples": len(cached_rows) * 2,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "limitation": "Executes only unmodified pinned run_episode AST with fake environment, "
                      "prepare_observation and model. Confirms argument bookkeeping, not actual "
                      "simulator pixels, model quality, static-detector behavior or timing. "
                      "First query legitimately has no cache epoch; mismatch counts exclude it.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = audit_source(args.source.read_text())
    payload["source"] = str(args.source)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
