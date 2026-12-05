import unittest
from pathlib import Path

from analysis import stage1_runtime_timing_source_reconciliation as reconciliation
from analysis import stage1_materialize_timing_helper_reference as materializer


ROOT = Path(__file__).resolve().parents[1]


class RuntimeTimingSourceReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.helper = ROOT / "analysis/stage1_baseline_timing_report.py"
        self.consumers = (
            ROOT / "baselines/vla_cache/run_libero_baseline_timing.py",
            ROOT / "georeuse/experiments/baseline_tokenizer_state.py",
        )

    def test_exact_imports_and_hash_admit_one_helper(self):
        pin = reconciliation.reconcile(helper=self.helper, consumers=self.consumers)
        self.assertEqual(
            pin,
            {
                reconciliation.TIMING_HELPER_REMOTE:
                reconciliation.TIMING_HELPER_SHA256
            },
        )

    def test_changed_helper_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "Pinned timing helper changed"):
            reconciliation.reconcile(
                helper=self.helper,
                consumers=self.consumers,
                expected_helper_sha256="0" * 64,
            )

    def test_missing_consumer_import_fails_closed(self):
        consumers = list(self.consumers)
        consumers[0] = ROOT / "analysis/stage1_baseline_timing_report.py"
        with self.assertRaisesRegex(ValueError, "Timing helper import association"):
            reconciliation.reconcile(helper=self.helper, consumers=tuple(consumers))

    def test_unrelated_source_cannot_be_added(self):
        expected = {"/rhome/satyam/projects/georeuse-vla/repo/a.py": "a" * 64}
        with self.assertRaisesRegex(ValueError, "Only the timing helper"):
            reconciliation.add_to_expected_sources(expected, {"/other.py": "b" * 64})

    def test_reconciliation_preserves_existing_sources(self):
        expected = {"/rhome/satyam/projects/georeuse-vla/repo/a.py": "a" * 64}
        pin = reconciliation.reconcile(helper=self.helper, consumers=self.consumers)
        result = reconciliation.add_to_expected_sources(expected, pin)
        self.assertEqual(result["/rhome/satyam/projects/georeuse-vla/repo/a.py"], "a" * 64)
        self.assertEqual(len(result), 2)
        self.assertEqual(expected, {"/rhome/satyam/projects/georeuse-vla/repo/a.py": "a" * 64})

    def test_materialized_reference_has_one_exact_full_policy_source(self):
        cpu, gpu, evidence = materializer.materialize()
        self.assertEqual(len(cpu["runtime_sources"]), 41)
        self.assertEqual(len(cpu["expected_sources"]), 54)
        self.assertEqual(cpu["runtime_sources"], gpu["runtime_sources"])
        self.assertEqual(cpu["expected_sources"], gpu["expected_sources"])
        self.assertEqual(
            evidence["added_sources"],
            {reconciliation.TIMING_HELPER_REMOTE: reconciliation.TIMING_HELPER_SHA256},
        )
        self.assertFalse(evidence["broad_manifest_union_used"])


if __name__ == "__main__":
    unittest.main()
