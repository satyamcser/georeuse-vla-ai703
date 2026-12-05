import json
import socket
import subprocess
import sys
import unittest
from unittest.mock import patch

from analysis.stage1_matched_case_observation import observe_case_exit
from test_stage1_matched_case_handoff import digest, encode, fixture
from test_stage1_matched_case_receipt import close_case, evidence_fixture


class MatchedCaseObservationTests(unittest.TestCase):
    def setUp(self):
        self.book = fixture()
        self.label = "full-inference"
        self.protocol = encode(self.book)
        self.device = {
            "selected_host": self.book["host"],
            "selected_hostname": socket.gethostname(),
            "selected_gpu_uuid": self.book["physical_uuid"],
            "selected_physical_gpu": 0,
            "selected_gpu_name": "NVIDIA RTX A6000",
        }
        self.prelaunch = {
            "index": 0,
            "uuid": self.book["physical_uuid"],
            "name": "NVIDIA RTX A6000",
            "compute_pids": [],
            "free_mib": 45_000,
        }

    def observe(self, code, *, pids=(), free=45_000, observed_at=(1060, 1100, 1101)):
        ticks = iter(observed_at)
        gpu = {**self.prelaunch, "free_mib": free}
        with (
            subprocess.Popen([sys.executable, "-c", code]) as child,
            patch("analysis.stage1_matched_case_observation.selected_gpu", return_value=gpu),
            patch(
                "analysis.stage1_matched_case_observation.compute_processes", return_value=list(pids),
            ) as compute_processes,
        ):
            raw, pin = observe_case_exit(
                self.protocol, digest(self.protocol), self.label, {},
                child=child, started_at_epoch=1050,
                device_reference=self.device, prelaunch=self.prelaunch, clock=lambda: next(ticks),
            )
            self.assertEqual(digest(raw), pin)
            row = json.loads(raw)
            self.assertEqual(row["runner_pid"], child.pid)
            self.assertEqual(row["runner_returncode"], child.returncode)
            compute_processes.assert_called_once_with(self.book["physical_uuid"])
            return row

    def test_reaps_real_owned_child_and_produces_receipt_with_simulated_gpu(self):
        row = self.observe("raise SystemExit(0)")
        self.assertTrue(row["own_runner_exited"])
        self.assertTrue(row["gpu_release_verified"])
        _, files = evidence_fixture(self.book, self.label)
        receipt, _, _ = close_case(self.book, self.label, {}, row, files)
        self.assertEqual(json.loads(receipt)["runner_pid"], row["runner_pid"])

    def test_preserves_nonzero_exit_and_released_device_without_receipt(self):
        row = self.observe("raise SystemExit(17)")
        self.assertTrue(row["gpu_release_verified"])
        self.assertEqual(row["runner_returncode"], 17)
        _, files = evidence_fixture(self.book, self.label)
        with self.assertRaisesRegex(ValueError, "Owned runner exit"):
            close_case(self.book, self.label, {}, row, files)

    def test_occupied_or_memory_not_released_blocks_receipt(self):
        _, files = evidence_fixture(self.book, self.label)
        for arguments in ({"pids": [33]}, {"free": 44_000}):
            with self.subTest(arguments=arguments):
                row = self.observe("raise SystemExit(0)", **arguments)
                self.assertFalse(row["gpu_release_verified"])
                self.assertIn("Selected GPU release was not verified", row["errors"])
                with self.assertRaisesRegex(ValueError, "GPU release observation"):
                    close_case(self.book, self.label, {}, row, files)

    def test_timeout_reaps_only_the_owned_child_and_invalidates_receipt(self):
        row = self.observe(
            "import time; time.sleep(60)", observed_at=(1645, 1645, 1646, 1647),
        )
        self.assertTrue(row["timed_out"])
        self.assertTrue(row["own_runner_exited"])
        self.assertLess(row["runner_returncode"], 0)
        _, files = evidence_fixture(self.book, self.label)
        with self.assertRaisesRegex(ValueError, "Owned runner exit"):
            close_case(self.book, self.label, {}, row, files, verified=1648)

    def test_refuses_pid_only_and_foreign_host_observations(self):
        options = {
            "started_at_epoch": 1050, "device_reference": self.device, "prelaunch": self.prelaunch,
        }
        with self.assertRaisesRegex(ValueError, "Owned subprocess object"):
            observe_case_exit(self.protocol, digest(self.protocol), self.label, {}, child=123, **options)
        self.device["selected_hostname"] += "-foreign"
        with subprocess.Popen([sys.executable, "-c", "pass"]) as child, self.assertRaisesRegex(
            ValueError, "selected host differs",
        ):
            observe_case_exit(self.protocol, digest(self.protocol), self.label, {}, child=child, **options)


if __name__ == "__main__":
    unittest.main()
