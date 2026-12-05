import copy
import json
import unittest
from pathlib import Path

from analysis import stage1_runtime_source_reference_repair as repair


class RuntimeSourceReferenceRepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = repair.LOCAL_REPO
        cls.base = json.loads(
            (
                root
                / "analysis/stage1_actual_policy_cpu_initialization_reference_v3_20261014.json"
            ).read_text()
        )
        manifest = (
            root
            / "artifacts/remote/stage1-actual-runtime-manifest-20261014T1210Z/"
            "runtime_manifest.json"
        )
        if not manifest.is_file():
            manifest = Path(
                "/rhome/satyam/projects/georeuse-vla/runs/"
                "stage1-actual-runtime-manifest-20261014T1210Z/runtime_manifest.json"
            )
        cls.manifest = json.loads(manifest.read_text())

    def test_exact_direct_helper_pair_repairs_runtime_only(self):
        result, evidence = repair.build(self.base, self.manifest)
        self.assertEqual(len(result["runtime_sources"]), 37)
        self.assertEqual(result["expected_sources"], self.base["expected_sources"])
        self.assertEqual(
            set(evidence["added_runtime_sources"]),
            {
                repair.HELPER_ORIGINS["_inspect_callables"][0],
                repair.HELPER_ORIGINS["file_pin"][0],
            },
        )
        self.assertFalse(evidence["broad_manifest_union_used"])
        self.assertFalse(evidence["candidate_runtime_state_used"])
        self.assertEqual(evidence["manifest_projection_source_count"], 37)
        self.assertEqual(len(evidence["excluded_nonruntime_observer_sources"]), 8)

    def test_projection_is_exact_and_excludes_full_policy_observer_sources(self):
        projection = repair.runtime_projection(self.manifest)
        self.assertEqual(projection, set(self.base["runtime_sources"]) | {
            repair.HELPER_ORIGINS["_inspect_callables"][0],
            repair.HELPER_ORIGINS["file_pin"][0],
        })
        excluded = set(self.manifest["sources"]) - projection
        self.assertEqual(len(excluded), 8)
        self.assertTrue(any(path.endswith("baseline_full_policy.py") for path in excluded))
        self.assertTrue(any(path.endswith("torch/random.py") for path in excluded))

    def test_missing_helper_origin_fails_closed(self):
        manifest = copy.deepcopy(self.manifest)
        path, qualname = repair.HELPER_ORIGINS["file_pin"]
        manifest["observer_callables"] = [
            row
            for row in manifest["observer_callables"]
            if (row["path"], row["qualname"]) != (path, qualname)
        ]
        with self.assertRaisesRegex(ValueError, "helper origin missing"):
            repair.build(self.base, manifest)

    def test_changed_complete_source_pin_fails_closed(self):
        base = copy.deepcopy(self.base)
        path = repair.HELPER_ORIGINS["_inspect_callables"][0]
        base["expected_sources"][path] = "0" * 64
        with self.assertRaisesRegex(ValueError, "complete source reference"):
            repair.build(base, self.manifest)

    def test_nonexact_runtime_denominator_fails_closed(self):
        base = copy.deepcopy(self.base)
        base["runtime_sources"][repair.HELPER_ORIGINS["file_pin"][0]] = base[
            "expected_sources"
        ][repair.HELPER_ORIGINS["file_pin"][0]]
        with self.assertRaisesRegex(ValueError, "exact direct helper pair"):
            repair.build(base, self.manifest)


if __name__ == "__main__":
    unittest.main()
