import copy
import json
import socket
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from unittest.mock import patch

from analysis import stage1_matched_case_handoff as handoff
from analysis import stage1_matched_case_observation as observation
from analysis import stage1_matched_case_worker as worker_entry
from analysis import stage1_matched_gpu_supervisor as supervisor
from analysis.stage1_matched_case_inputs import AUDITED_COPY_PROPERTIES
from analysis.stage1_matched_case_receipt import REQUIRED_FILES, SUPERVISOR_CASE_FIELDS
from analysis.stage1_matched_memory import MEMORY_FILE, MEMORY_SCOPE
from test_stage1_matched_case_handoff import LABELS, digest, encode, fixture

ROOT = Path(__file__).resolve().parents[1]


def write_pin(path, data):
    raw = data if type(data) is bytes else encode(data)
    path.write_bytes(raw)
    return {"path": str(path), "sha256": digest(raw)}


def checked_test_file(pin):
    path = Path(pin["path"])
    if digest(path.read_bytes()) != pin["sha256"]:
        raise ValueError("Changed test pin")
    return path


class MatchedGpuSupervisorTests(unittest.TestCase):
    def test_current_ledger_refuses_before_startup(self):
        ledger = (ROOT / "analysis/stage1_gate_ledger_20261201T1225Z.json").read_bytes()
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as temp:
            pin = write_pin(Path(temp) / "ledger.json", ledger)
            protocol = encode(fixture())
            launch = encode({
                "schema": "stage1-matched-supervisor-launch-v1", "label": LABELS[0],
                "protocol_sha256": digest(protocol), "gate_ledger": pin,
            })
            with (
                patch.object(supervisor, "checked_file", checked_test_file),
                patch.object(supervisor.subprocess, "Popen", side_effect=AssertionError("launch escaped gate")),
                self.assertRaisesRegex(ValueError, "4_noninterference_ownership"),
            ):
                supervisor.supervise_matched_case(launch, digest(launch), protocol, digest(protocol), {})

    def test_worker_rechecks_the_existing_gate_record_before_device_access(self):
        ledger = (ROOT / "analysis/stage1_gate_ledger_20261201T1225Z.json").read_bytes()
        with tempfile.TemporaryDirectory(dir=ROOT / "analysis") as temp:
            root = Path(temp)
            job = root / "runs" / "case"
            job.mkdir(parents=True)
            gate = write_pin(root / "ledger.json", ledger)
            plan = write_pin(job / "worker-plan.json", {"run_root": str(job), "gate_ledger": gate})
            with (
                patch.object(worker_entry, "ROOT", root),
                patch.object(worker_entry, "contained", side_effect=Path),
                patch.object(worker_entry, "checked_file", checked_test_file),
                patch.object(worker_entry, "read_json", side_effect=lambda pin: json.loads(checked_test_file(pin).read_bytes())),
                patch.object(worker_entry, "require_idle", side_effect=AssertionError("device reached early")),
                self.assertRaisesRegex(ValueError, "4_noninterference_ownership"),
            ):
                worker_entry.run_worker(plan)

    def test_owned_cpu_child_produces_evidence_only_after_release(self):
        for foreign in (False, True):
            with self.subTest(foreign=foreign), tempfile.TemporaryDirectory(dir=ROOT / "analysis") as temp:
                root = Path(temp)
                protocol = fixture()
                host = protocol["host"]
                uuid = protocol["physical_uuid"]
                label = LABELS[0]
                now = time.time()
                protocol.update(declared_at_epoch=now - 1, deadline_epoch=now + 120)
                settings = {"env_img_res": 256, "num_steps_wait": 10, "num_open_loop_steps": 8}
                protocol["matched"]["evaluator_settings"] = settings
                protocol["memory_scope"] = MEMORY_SCOPE
                runs = root / "runs"
                runs.mkdir()
                (root / "repo").mkdir()
                for index, entry in enumerate(protocol["cases"].values()):
                    entry.update(
                        run_root=str(runs / f"case-{index}"),
                        private_checkpoint_root=str(runs / f"copy-{index}"),
                        upper_bound_seconds=20,
                        evaluator_settings=settings,
                    )
                case = protocol["cases"][label]
                job = Path(case["run_root"])
                checkpoint = {"source": str(root / "original"), "source_files": {"config.json": {"sha256": "a" * 64}}}
                staged = case["private_checkpoint_root"]
                prep = {
                    "valid": True, "copied": {"config.json": {"sha256": "a" * 64}},
                    "plan": {
                        **checkpoint, "staging_root": staged, "checkpoint": staged + "/checkpoint",
                        "copy_bytes": 17,
                    },
                }
                state_path = str(root / "state")
                inputs = {
                    "initial_state_files": {"0": state_path},
                    "initial_state_file_pins": {state_path: "2" * 64},
                    "state_fingerprints": {"0": [{"shape": [4], "dtype": "float64", "sha256": "3" * 64}]},
                }
                query_sources = {str(root / "query.py"): "4" * 64}
                case["preparation_sha256"] = digest(encode(prep))
                integrity = {
                    **dict.fromkeys(AUDITED_COPY_PROPERTIES, True),
                    "schema": "stage1-private-copy-integrity-audit-v1",
                    "evidence_valid": True, "prepared_sha256": case["preparation_sha256"],
                    "staging_root": staged, "checkpoint": staged + "/checkpoint",
                    "private_copy_bytes": 17, "private_file_count": 1, "source_file_count": 1,
                    "actual_policy_initialized": False, "gpu_used": False,
                }
                case["query_source_pins_sha256"] = digest(supervisor._json_bytes(query_sources))
                protocol["checkpoint_manifest_sha256"] = digest(encode(checkpoint))
                protocol["input_manifest_sha256"] = digest(encode(inputs))
                raw_protocol = encode(protocol)
                ledger = {
                    "schema": "georeuse-stage1-gate-ledger-v1", "matched_inference_ready": True,
                    "gates": dict.fromkeys(supervisor.ENGINEERING_GATES, "PASS"),
                }
                worker = root / "worker.py"
                files = {
                    **{name: {} for name in REQUIRED_FILES},
                    "matched-ownership-status.json": {
                        "initializer_calls": 1, "private_reads_verified": 2, "errors": [],
                    },
                    "matched-policy-status.json": {
                        "cleanup_errors": [], "raised_type": None,
                        "python": {"closed": True, "valid": True},
                        "policy": {"closed": True, "valid": True, "reads": 2},
                    },
                    MEMORY_FILE: {
                        "scope": MEMORY_SCOPE, "device": "cuda:0", "label": label,
                        "protocol_sha256": digest(raw_protocol), "physical_uuid": uuid,
                        "peak_allocated_bytes": 1024, "peak_reserved_bytes": 2048,
                    },
                }
                worker.write_text(
                    "import json, os, pathlib, sys\n"
                    "root = pathlib.Path(sys.argv[1]).parent / 'evidence'\n"
                    "root.mkdir()\n"
                    f"files = {files!r}\n"
                    f"files[{MEMORY_FILE!r}]['runner_pid'] = os.getpid()\n"
                    "for name, value in files.items():\n"
                    "    (root / name).write_text(json.dumps(value))\n"
                )
                device = {
                    "selected_host": host, "selected_hostname": socket.gethostname(),
                    "selected_gpu_uuid": uuid, "required_prelaunch_compute_pids": [],
                    "maximum_utilization_percent": 5, "minimum_free_mib": 37_000,
                    "selected_gpu_name": "NVIDIA RTX A6000", "selected_physical_gpu": 1,
                }
                gpu = {"uuid": uuid, "index": 1, "name": device["selected_gpu_name"],
                       "compute_pids": [], "free_mib": 45_000}
                launch = {
                    "schema": "stage1-matched-supervisor-launch-v1", "label": label,
                    "protocol_sha256": digest(raw_protocol),
                    "gate_ledger": write_pin(root / "ledger.json", ledger),
                    "preparation": write_pin(root / "prep.json", prep),
                    "preparation_integrity": write_pin(root / "prep-integrity.json", integrity),
                    "checkpoint_manifest": write_pin(root / "checkpoint.json", checkpoint),
                    "input_manifest": write_pin(root / "inputs.json", inputs),
                    "runtime": write_pin(root / "runtime.json", {}),
                    "inventory": write_pin(root / "inventory.json", {}),
                    "worker": {"path": str(worker), "sha256": digest(worker.read_bytes())},
                    "interpreter": {"path": sys.executable, "sha256": digest(Path(sys.executable).read_bytes())},
                    "device": device,
                    "private_options": {
                        "case": {k: v for k, v in case.items() if k not in SUPERVISOR_CASE_FIELDS},
                        "evidence_root": str(job / "evidence"),
                        "expected_states": inputs["state_fingerprints"],
                        "initial_state_files": inputs["initial_state_files"],
                        "input_file_pins": inputs["initial_state_file_pins"],
                        "expected_query_sources": query_sources,
                    },
                }
                raw_launch = encode(launch)
                with ExitStack() as stack:
                    for module, field, value in (
                        (supervisor, "ROOT", root), (supervisor, "WORKER", worker),
                        (handoff, "RUNS", PurePosixPath(runs)),
                        (supervisor, "checked_file", checked_test_file),
                    ):
                        stack.enter_context(patch.object(module, field, value))
                    stack.enter_context(patch.object(supervisor, "validate_inventory"))
                    stack.enter_context(patch.object(supervisor.os, "getloadavg", return_value=(0, 0, 0)))
                    stack.enter_context(patch.object(supervisor, "require_idle", return_value=copy.copy(gpu)))
                    stack.enter_context(patch.object(observation, "selected_gpu", return_value=copy.copy(gpu)))
                    stack.enter_context(patch.object(observation, "compute_processes", return_value=[7] if foreign else []))
                    result = supervisor.supervise_matched_case(
                        raw_launch, digest(raw_launch), raw_protocol, digest(raw_protocol), {},
                    )
                self.assertEqual(result["runner_returncode"], 0)
                evidence = (job / "supervisor-observation.json").read_bytes()
                self.assertEqual(result["observation_sha256"], digest(evidence))
                self.assertEqual(json.loads(evidence)["gpu_release_verified"], not foreign)
                self.assertEqual((job / "remote-evidence-manifest.json").exists(), not foreign)


if __name__ == "__main__":
    unittest.main()
