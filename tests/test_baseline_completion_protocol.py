import unittest

from analysis.stage1_baseline_completion_protocol import coverage_proposal


class BaselineCompletionProtocolTests(unittest.TestCase):
    def test_not_launch_authorization_or_stage1_pass(self):
        plan = coverage_proposal()
        self.assertFalse(plan["launch_ready"])
        self.assertFalse(plan["stage1_exit_certified"])
        self.assertIsNone(plan["formal_reference_target"])
        self.assertIsNone(plan["formal_reproduction_tolerance"])
        self.assertIsNone(plan["expected_duration_seconds"])
        self.assertFalse(plan["quality_reporting"]["parity_claim_allowed"])

    def test_exact_mode_seed_matrix_and_balanced_order(self):
        cases = coverage_proposal()["cases"]
        self.assertEqual(len(cases), 6)
        self.assertEqual(
            {(c["label"], c["seed"]) for c in cases},
            {
                (mode, seed)
                for mode in ("cache", "full-inference")
                for seed in (7, 11, 13)
            },
        )
        self.assertEqual(
            [c["label"] for c in cases],
            [
                "full-inference",
                "cache",
                "cache",
                "full-inference",
                "full-inference",
                "cache",
            ],
        )

    def test_distinct_initial_states_not_seed_inflation(self):
        plan = coverage_proposal()
        self.assertEqual(plan["episode_records_total"], 300)
        self.assertEqual(plan["episode_records_per_mode"], 150)
        self.assertEqual(plan["unique_task_initial_state_indices_per_mode"], 50)
        self.assertEqual(plan["matched_task_state_seed_cells"], 150)
        for case in plan["cases"]:
            self.assertEqual(case["task_ids"], list(range(10)))
            self.assertEqual(case["initial_state_indices"], list(range(5)))
            self.assertEqual(case["num_trials_per_task"], 5)
            self.assertEqual(case["episode_records"], 50)

    def test_faithful_baselines_no_georeuse_intervention(self):
        for case in coverage_proposal()["cases"]:
            self.assertEqual(case["use_vla_cache"], case["label"] == "cache")
            self.assertEqual(case["temporal_frame_protocol"], "faithful-upstream")
            self.assertEqual(case["georeuse_cache_mode"], "off")

    def test_failure_accounting_and_timing_scope(self):
        plan = coverage_proposal()
        self.assertTrue(plan["quality_reporting"]["all_failures_retained"])
        self.assertFalse(plan["quality_reporting"]["pool_historical_pilot"])
        self.assertEqual(plan["timing_reporting"]["percentiles"], [50, 95, 99])
        self.assertTrue(
            plan["timing_reporting"][
                "timing_is_not_control_step_or_full_episode_latency"
            ]
        )

    def test_returned_plans_do_not_share_mutable_state(self):
        plan = coverage_proposal()
        plan["cases"][0]["task_ids"].clear()
        self.assertEqual(coverage_proposal()["cases"][0]["task_ids"], list(range(10)))


if __name__ == "__main__":
    unittest.main()
