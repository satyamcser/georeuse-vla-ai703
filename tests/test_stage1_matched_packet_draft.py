import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from analysis.stage1_matched_case_handoff import LABELS
from analysis.stage1_matched_case_inputs import check_fresh_preparation_audit
from analysis.stage1_matched_packet_draft import (
    ARCHIVED_MANIFEST_TOOL,
    INITIALIZATION,
    PROJECT,
    ROOT,
    _json,
    _sha,
    build_draft,
)
from baselines.vla_cache.run_libero_baseline_timing import validate_options
from baselines.vla_cache.run_libero_subset_eval import parse_args


class MatchedPacketDraftTests(unittest.TestCase):
    def test_observer_control_draft_has_two_separate_copies_of_one_identical_case(self):
        files = build_draft("stage1-observer-control-test", with_overlay=True, observer_control=True)
        draft = json.loads(files["draft.json"])
        self.assertEqual(draft["order"], ["off", "on"])
        self.assertFalse(draft["gpu_launch_authorized"])
        self.assertEqual(draft["timing"]["capture_cache_query_indices"], [0, 1])
        self.assertEqual(draft["required_private_copy_bytes"], 31_878_318_798)
        off, on = [draft["cases"][mode] for mode in draft["order"]]
        self.assertEqual(off["case"], on["case"])
        self.assertEqual(off["case"]["temporal_frame_protocol"], "faithful-upstream")
        self.assertEqual(off["case"]["task_ids"], [0])
        self.assertEqual(off["case"]["num_trials_per_task"], 1)
        self.assertNotEqual(off["private_checkpoint_root"], on["private_checkpoint_root"])
        self.assertNotEqual(off["run_root"], on["run_root"])

    def test_projects_three_bound_cases_without_claiming_fresh_preparation(self):
        files = build_draft("stage1-offline-test")
        draft = json.loads(files["draft.json"])
        self.assertFalse(draft["gpu_launch_authorized"])
        self.assertEqual(draft["order"], list(LABELS))
        self.assertEqual(draft["checkpoint_manifest_sha256"], _sha(files["checkpoint-manifest.json"]))
        self.assertEqual(draft["input_manifest_sha256"], _sha(files["input-manifest.json"]))
        seen = set()
        for label in LABELS:
            with self.subTest(label=label):
                row = draft["cases"][label]
                runtime = json.loads(files[f"{label}/runtime.json"])
                private = json.loads(files[f"{label}/private-options.json"])
                options = json.loads(files[f"{label}/policy-options.json"])
                with patch.object(sys, "argv", ["runner", *runtime["runner_argv"]]):
                    args = parse_args()
                validate_options(args, row["case"], Path(private["evidence_root"]), allow_georeuse=label == "georeuse")
                self.assertEqual(options["contract"]["fields"]["cfg"]["use_vla_cache"], label != "full-inference")
                self.assertEqual(str(args.pretrained_checkpoint), row["expected_private_checkpoint"])
                self.assertTrue(all(runtime["preimport_sources"][pin["path"]] == pin["sha256"]
                                    for pin in runtime["module_files"].values()))
                self.assertEqual(runtime["module_files"]["torch"]["path"].rsplit("/", 2)[-2:],
                                 ["torch", "__init__.py"])
                paths = {
                    path for role in json.loads(files[f"{label}/loader-requirements.json"]).values()
                    for path in role
                }
                self.assertEqual(len(paths), 6)
                self.assertTrue(all(Path(path).parent == args.pretrained_checkpoint for path in paths))
                self.assertNotIn("prepared", private)
                self.assertFalse(seen & paths)
                seen.update(paths)

    def test_audit_requires_fresh_project_copy_and_its_content_digest(self):
        directory = ROOT / INITIALIZATION
        raw = (directory / "preparation-status.json").read_bytes()
        prepared = json.loads(raw)
        audit = json.loads((directory / "stage1_private_copy_integrity_20261201T1212Z.json").read_bytes())
        # This verifies the timestamped historical record, without staging or reusing the copy.
        check_fresh_preparation_audit(prepared, _sha(raw), audit)
        for field, altered in (
            ("actual_policy_initialized", True),
            ("private_distinct_source_inodes", False),
            ("prepared_sha256", "0" * 64),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Fresh pre-initialize integrity"):
                check_fresh_preparation_audit(prepared, _sha(raw), {**audit, field: altered})

    def test_overlay_indexes_only_verified_sources_and_rebinds_case_pins(self):
        files = build_draft("stage1-overlay-test", with_overlay=True)
        draft = json.loads(files["draft.json"])
        overlay = Path(draft["source_overlay"])
        members = {name: raw for name, raw in files.items() if name.startswith("overlay/")}
        self.assertEqual(len(members), 18)
        for label in LABELS:
            runtime = json.loads(files[f"{label}/runtime.json"])
            private = json.loads(files[f"{label}/private-options.json"])
            python_reference = json.loads(files[f"{label}/python-reference.json"])
            self.assertNotIn(ARCHIVED_MANIFEST_TOOL, runtime["preimport_sources"])
            self.assertNotIn(ARCHIVED_MANIFEST_TOOL, python_reference["sources"])
            for name, raw in members.items():
                path = str(overlay.parent / name)
                self.assertEqual(runtime["preimport_sources"][path], _sha(raw))
            self.assertEqual(
                draft["cases"][label]["query_source_pins_sha256"],
                _sha(_json(private["expected_query_sources"])),
            )

    def test_all_local_early_imports_have_pins_in_the_lab_draft(self):
        files = build_draft("stage1-bootstrap-test", with_overlay=True)
        draft = json.loads(files["draft.json"])
        runtime = json.loads(files["full-inference/runtime.json"])
        import_probe = """\
import json
import sys
from pathlib import Path

import analysis.stage1_matched_gpu_supervisor
import analysis.stage1_matched_case_worker

root = Path.cwd()
origins = [Path(module.__file__).resolve() for name, module in sys.modules.items()
           if name.startswith(("analysis.", "baselines.", "georeuse."))
           and getattr(module, "__file__", None)]
print(json.dumps(sorted(path.relative_to(root).as_posix() for path in origins)))
"""
        observed = subprocess.check_output([sys.executable, "-B", "-S", "-c", import_probe], cwd=ROOT)
        for relative in json.loads(observed):
            with self.subTest(relative=relative):
                path = (Path(draft["source_overlay"]) if "overlay/" + relative in files
                        else PROJECT / "repo") / relative
                self.assertEqual(runtime["preimport_sources"][str(path)], _sha((ROOT / relative).read_bytes()))


if __name__ == "__main__":
    unittest.main()
