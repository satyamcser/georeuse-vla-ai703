import copy
import hashlib
import json
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from analysis import stage1_observer_control_launch as launch
from analysis.stage1_matched_case_inputs import AUDITED_COPY_PROPERTIES
from analysis.stage1_matched_packet_draft import build_draft
from test_stage1_matched_gpu_supervisor import checked_test_file, write_pin

ROOT = Path(__file__).resolve().parents[1]


class ObserverControlLaunchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = build_draft("stage1-observer-scope-test", with_overlay=True, observer_control=True)
        cls.draft = json.loads(files["draft.json"])
        cls.protocol = {
            "schema": launch.SCOPE, "execute": True, "order": ["off", "on"],
            "host": "143.248.201.28", "declared_at_epoch": 100,
            "deadline_epoch": 900, "arm_budget_seconds": 300,
        }

    def test_control_has_two_arms_bound_to_the_separate_scope(self):
        launch.validate_plan(self.protocol, self.draft, "off", 101)
        launch.validate_plan(self.protocol, self.draft, "on", 501)
        for bad in ({"execute": False}, {"schema": "stage1-matched-handoff-v1"},
                    {"order": ["on", "off"]}, {"host": "unlisted"}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "two-arm observer control"):
                launch.validate_plan({**self.protocol, **bad}, self.draft, "off", 101)
        with self.assertRaisesRegex(ValueError, "bounded window"):
            launch.validate_plan(self.protocol, self.draft, "off", 501)

    def test_changed_case_or_shared_copy_is_refused(self):
        draft = copy.deepcopy(self.draft)
        draft["cases"]["on"]["case"]["seed"] = 11
        with self.assertRaisesRegex(ValueError, "same faithful"):
            launch.validate_plan(self.protocol, draft, "off", 101)
        draft = copy.deepcopy(self.draft)
        draft["cases"]["on"]["private_checkpoint_root"] = draft["cases"]["off"]["private_checkpoint_root"]
        with self.assertRaisesRegex(ValueError, "Distinct contained"):
            launch.validate_plan(self.protocol, draft, "off", 101)

    def test_observer_on_requires_an_off_receipt_before_any_worker_spawn(self):
        protocol_pin = {"path": "protocol", "sha256": "1" * 64}
        arm_pin = {"path": "arm", "sha256": "2" * 64}
        protocol = {
            **self.protocol, "draft": {"path": "draft", "sha256": "3" * 64},
            "device": {
                "selected_gpu_uuid": "GPU-bbbbbbbb-1111-2222-3333-cccccccccccc",
                "selected_host": "143.248.201.28", "selected_hostname": "lab",
                "required_prelaunch_compute_pids": [], "maximum_utilization_percent": 5,
                "selected_gpu_name": "NVIDIA RTX A6000", "minimum_free_mib": 37_000,
            },
            "minimum_runtime_headroom_bytes": 1024,
        }
        arm = {
            "mode": "on", "inventory": {}, "protocol_sha256": protocol_pin["sha256"],
            "off_exit": {"path": "wrong-off-exit.json", "sha256": "4" * 64},
        }
        with (
            patch.object(launch, "read_json", side_effect=[protocol, arm, self.draft]),
            patch.object(launch, "checked_file", return_value=launch.ROOT / "wrong-off-exit.json"),
            patch.object(launch, "validate_inventory"),
            patch.object(launch.time, "time", return_value=101),
            patch.object(launch.socket, "gethostname", return_value="lab"),
            patch.object(launch.subprocess, "Popen", side_effect=AssertionError("Unexpected worker launch")),
            self.assertRaisesRegex(ValueError, "Wrong observer-off exit"),
        ):
            launch.launch_arm(protocol_pin, arm_pin)

    def test_cpu_standin_runs_both_arms_and_checks_the_off_mirror(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as path:
            root = Path(path)
            draft = copy.deepcopy(self.draft)
            overlay = root / "runs" / "packet" / "overlay"
            overlay.mkdir(parents=True)
            (root / "repo").mkdir()
            draft["source_overlay"] = str(overlay)
            for mode, arm in draft["cases"].items():
                arm.update(run_root=str(root / "runs" / mode),
                           private_checkpoint_root=str(root / "runs" / f"{mode}-private"))
            checkpoint = {"source": str(root / "source"), "source_files": {"weights": {"bytes": 17}}}
            checkpoint_pin = write_pin(root / "checkpoint.json", checkpoint)
            inputs = {"initial_state_files": {"0": str(root / "state")},
                      "initial_state_file_pins": {str(root / "state"): "2" * 64},
                      "state_fingerprints": {"0": [{"sha256": "3" * 64}]}}
            inputs_pin = write_pin(root / "inputs.json", inputs)
            query = {str(root / "query.py"): "4" * 64}
            query_sha = hashlib.sha256(
                (json.dumps(query, sort_keys=True, indent=2) + "\n").encode(),
            ).hexdigest()
            worker = overlay / "fake_worker.py"
            worker_pin = write_pin(worker, f"""\
import json, os, sys
from pathlib import Path
plan = json.loads(Path(sys.argv[-2]).read_bytes())
mode = plan['mode']
evidence = Path(plan['private_options']['evidence_root'])
evidence.mkdir()
files = dict.fromkeys({sorted(launch.CONTROL_FILES)!r}, {{}})
files['observer-control-capture.json'] = {{'valid': True, 'mode': mode, 'profiler_restored': True,
    'error': None, 'timing_observer_installed': mode == 'on', 'successes': 1, 'predictions': 2,
    'queries': [{{'query': i, 'warm': bool(i), 'predictions': 1, 'cache': {{'keys': [i]}}}} for i in range(2)]}}
files['matched-ownership-status.json'] = {{'initializer_calls': 1, 'private_reads_verified': 2, 'errors': []}}
files['matched-policy-status.json'] = {{'cleanup_errors': [], 'raised_type': None,
    'python': {{'closed': True, 'valid': True}}, 'policy': {{'closed': True, 'valid': True, 'reads': 2}}}}
files['matched-memory.json'] = {{'scope': 'process-lifetime-torch-cuda-allocator', 'device': 'cuda:0',
    'label': 'cache', 'protocol_sha256': plan['protocol_sha256'], 'physical_uuid': plan['device']['selected_gpu_uuid'],
    'runner_pid': os.getpid(), 'peak_allocated_bytes': 1, 'peak_reserved_bytes': 2}}
for filename, record in files.items():
    (evidence / filename).write_text(json.dumps(record))
""".encode())
            runtime = write_pin(root / "runtime.json", {"preimport_sources": {str(worker): worker_pin["sha256"]}})
            prepared_inputs = {}
            for mode, arm in draft["cases"].items():
                stage = arm["private_checkpoint_root"]
                target = stage + "/checkpoint"
                arm.update(expected_private_checkpoint=target, query_source_pins_sha256=query_sha, runtime=runtime)
                prepared = {"valid": True, "copied": {"weights": {"bytes": 17}}, "plan": {
                    **checkpoint, "checkpoint": target, "staging_root": stage, "copy_bytes": 17,
                }}
                prepared_pin = write_pin(root / f"{mode}-prepared.json", prepared)
                integrity = write_pin(root / f"{mode}-integrity.json", {
                    **dict.fromkeys(AUDITED_COPY_PROPERTIES, True),
                    "schema": "stage1-private-copy-integrity-audit-v1", "evidence_valid": True,
                    "prepared_sha256": prepared_pin["sha256"], "staging_root": stage,
                    "checkpoint": target, "private_copy_bytes": 17,
                    "private_file_count": 1, "source_file_count": 1,
                    "actual_policy_initialized": False, "gpu_used": False,
                })
                prepared_inputs[mode] = {"preparation": prepared_pin, "integrity": integrity}
                arm["private_options"] = write_pin(root / f"{mode}-options.json", {
                    "case": arm["case"], "evidence_root": str(Path(arm["run_root"]) / "evidence"),
                    "expected_query_sources": query, "expected_states": inputs["state_fingerprints"],
                    "initial_state_files": inputs["initial_state_files"], "input_file_pins": inputs["initial_state_file_pins"],
                })
            draft.update(checkpoint_manifest_sha256=checkpoint_pin["sha256"], input_manifest_sha256=inputs_pin["sha256"])
            now = time.time()
            device = {
                "selected_gpu_uuid": "GPU-bbbbbbbb-1111-2222-3333-cccccccccccc",
                "selected_host": self.protocol["host"], "selected_hostname": socket.gethostname(),
                "required_prelaunch_compute_pids": [], "maximum_utilization_percent": 5,
                "selected_gpu_name": "NVIDIA RTX A6000", "minimum_free_mib": 37_000,
                "selected_physical_gpu": 0,
            }
            protocol = write_pin(root / "protocol.json", {
                **self.protocol, "draft": write_pin(root / "draft.json", draft),
                "declared_at_epoch": now - 1, "deadline_epoch": now + 120, "arm_budget_seconds": 30,
                "interpreter": {"path": sys.executable, "sha256": hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()},
                "worker": worker_pin, "device": device, "minimum_runtime_headroom_bytes": 1,
                "checkpoint_manifest": checkpoint_pin, "input_manifest": inputs_pin,
            })
            gpu = {"uuid": device["selected_gpu_uuid"], "free_mib": 48_000}
            with (
                patch.object(launch, "ROOT", root), patch.object(launch, "__file__", str(worker)),
                patch.object(launch, "checked_file", side_effect=checked_test_file),
                patch.object(launch, "read_json", side_effect=lambda pin: json.loads(checked_test_file(pin).read_bytes())),
                patch.object(launch, "validate_inventory"), patch.object(launch.os, "getloadavg", return_value=(0, 0, 0)),
                patch.object(launch, "require_idle", return_value=gpu), patch.object(launch, "selected_gpu", return_value=gpu),
                patch.object(launch, "compute_processes", return_value=[]),
            ):
                shared = {"protocol_sha256": protocol["sha256"], "inventory": {}}
                off = write_pin(root / "off.json", {**shared, "mode": "off", **prepared_inputs["off"]})
                off_result = launch.launch_arm(protocol, off)
                self.assertTrue(off_result["valid"], off_result)
                self.assertTrue(off_result["gpu_release_verified"])
                off_root = Path(draft["cases"]["off"]["run_root"])
                self.assertFalse((off_root / "evidence/timing-report.json").exists())
                off_exit = off_root / "control-exit.json"
                on = write_pin(root / "on.json", {**shared, "mode": "on", **prepared_inputs["on"],
                    "off_exit": {"path": str(off_exit), "sha256": hashlib.sha256(off_exit.read_bytes()).hexdigest()},
                })
                source = off_root / "evidence/observer-control-capture.json"
                raw = source.read_bytes()
                source.write_bytes(raw + b"\n")
                with self.assertRaisesRegex(ValueError, "Observer-off evidence changed"):
                    launch.launch_arm(protocol, on)
                self.assertFalse(Path(draft["cases"]["on"]["run_root"]).exists())
                source.write_bytes(raw)
                on_result = launch.launch_arm(protocol, on)
                self.assertTrue(on_result["valid"], on_result)
                self.assertTrue(on_result["exact_parity"])
