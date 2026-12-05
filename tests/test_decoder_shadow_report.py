import copy
import unittest

from analysis.stage1_decoder_shadow_report import (
    metric_summary,
    reject_mixed_epoch_collisions,
    require_controls,
    source_address,
)


class DecoderShadowTests(unittest.TestCase):
    def test_original_source_epoch_not_previous_query(self):
        slot = {
            "computation_query": 0,
            "computation_position": 258,
            "copies": [],
            "unknown_reason": None,
            "frame": {
                "query": 0,
                "episode": 0,
                "camera": "wrist",
                "reference": "cache_slots.jsonl#episode=0&query=0&camera=wrist",
            },
        }
        self.assertEqual(source_address(slot, 258, 9), (0, "wrist", 1))
        for key, value in (
            ("unknown_reason", "unverified"),
            ("copies", [{}]),
            ("computation_position", 259),
            ("computation_query", 9),
        ):
            with self.subTest(key=key):
                changed = copy.deepcopy(slot)
                changed[key] = value
                with self.assertRaises(ValueError):
                    source_address(changed, 258, 9)
        slot["frame"]["camera"] = "primary"
        with self.assertRaises(ValueError):
            source_address(slot, 258, 9)

    def test_collision_across_different_source_epochs(self):
        rows = [
            {
                "query": 3,
                "source_query": source,
                "camera": "wrist",
                "target_position": 300,
                "eligible": True,
                "status": "depth_consistent",
            }
            for source in (0, 2)
        ]
        rows.append(
            {
                "query": 3,
                "camera": "primary",
                "target_position": 300,
                "eligible": True,
                "status": "depth_consistent",
            }
        )
        reject_mixed_epoch_collisions(rows)
        self.assertEqual([r["eligible"] for r in rows], [False, False, True])
        self.assertEqual(rows[0]["status"], "mixed_epoch_target_collision")

    def test_failed_control_blocks_interpretation(self):
        for replay, association in ((False, True), (True, False), (False, False)):
            with self.assertRaises(ValueError):
                require_controls(
                    {
                        "exact_controls_passed": replay,
                        "reference_actions_images_passed": association,
                    }
                )

    def test_undefined_metrics_and_tail_denominators(self):
        rows = [
            {"error": {"relative_l2": value, "cosine_distance": None, "component_rmse": value}}
            for value in (0, 1, 9)
        ]
        summary = metric_summary(rows, "error")
        self.assertEqual(summary["observations"], 3)
        self.assertEqual(summary["metrics"]["relative_l2"]["max"], 9)
        self.assertEqual(summary["metrics"]["cosine_distance"]["undefined"], 3)
        self.assertIsNone(metric_summary([], "error")["metrics"]["relative_l2"]["mean"])


if __name__ == "__main__":
    unittest.main()
