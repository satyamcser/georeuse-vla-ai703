import copy
import unittest
from pathlib import Path

from analysis.stage1_baseline_acceptance_audit import local_run, validate_summary


def fixture():
    entry = {"mode": "without-cache", "seed": 7, "task_ids": "0,1,2", "trials": 1}
    summary = {
        "config": {
            "use_vla_cache": False,
            "seed": 7,
            "num_trials_per_task": 1,
            "task_suite_name": "libero_spatial",
            "initial_states_path": "DEFAULT",
        },
        "use_vla_cache": False,
        "task_ids": [0, 1, 2],
        "num_trials_per_task": 1,
        "task_suite_name": "libero_spatial",
        "total_episodes": 3,
        "total_successes": 2,
        "success_rate": 2 / 3,
    }
    log = "".join(
        f"Success: {v}\n# episodes completed so far: {i}\n"
        for i, v in enumerate(("True", "False", "True"), 1)
    )
    return summary, entry, log


class BaselineAcceptanceTests(unittest.TestCase):
    def test_raw_failure_preserved_and_protocol_unknown(self):
        row = validate_summary(*fixture())
        self.assertEqual(row["successes"], 2)
        self.assertEqual(row["outcomes_in_task_order"], ["True", "False", "True"])
        self.assertIsNone(row["temporal_protocol_recorded"])

    def test_input_not_modified(self):
        data = fixture()
        before = copy.deepcopy(data)
        validate_summary(*data)
        self.assertEqual(data, before)

    def test_mismatch_fail_closed(self):
        for key, value in (
            ("use_vla_cache", True),
            ("task_ids", [0, 1]),
            ("total_episodes", 4),
            ("total_successes", 3),
            ("success_rate", 1),
            ("num_trials_per_task", 2),
            ("task_suite_name", "other"),
        ):
            with self.subTest(key=key):
                summary, entry, log = fixture()
                summary[key] = value
                with self.assertRaises(ValueError):
                    validate_summary(summary, entry, log)

    def test_config_mismatch(self):
        for key, value in (
            ("seed", 13),
            ("use_vla_cache", True),
            ("num_trials_per_task", 2),
        ):
            with self.subTest(key=key):
                summary, entry, log = fixture()
                summary["config"][key] = value
                with self.assertRaises(ValueError):
                    validate_summary(summary, entry, log)

    def test_duplicate_or_missing_raw_outcome(self):
        summary, entry, log = fixture()
        for bad in (
            log + "Success: True\n",
            log.replace("Success: False\n", ""),
            log.replace("so far: 2", "so far: 1"),
        ):
            with self.subTest(log=bad), self.assertRaises(ValueError):
                validate_summary(summary, entry, bad)

    def test_duplicate_tasks_or_zero_trials(self):
        for key, value in (("task_ids", "0,0,2"), ("trials", 0)):
            summary, entry, log = fixture()
            entry[key] = value
            with self.assertRaises(ValueError):
                validate_summary(summary, entry, log)

    def test_authorized_path_mapping(self):
        root = Path("/home/satyam/Documents/AI.703/artifacts/remote")
        self.assertEqual(
            local_run("/rhome/satyam/projects/georeuse-vla/runs/one/log.txt", root),
            root / "one/log.txt",
        )

    def test_paths_outside_project_rejected(self):
        for path in (
            "/rhome/satyam/other/log",
            "/rhome/satyam/projects/georeuse-vla/runs/../x",
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                local_run(path, Path("artifacts/remote"))


if __name__ == "__main__":
    unittest.main()
