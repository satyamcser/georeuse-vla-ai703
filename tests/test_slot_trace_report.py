import copy
import unittest

from analysis.stage1_slot_trace_report import summarize_rows


def rows():
    result = [{"kind": "header", "schema_version": 1, "protocol": "cache-epoch",
               "visual_start": 1, "patches_per_camera": 1, "loaded_sources": {}}]
    for query in range(3):
        frames = [{"episode": 0, "query": query, "camera": camera, "reference": f"{query}/{camera}"}
                  for camera in ("primary", "wrist")]
        slots = []
        events = []
        for layer in range(2):
            origin = query if layer == 0 else 0
            slots.append([{}, *[{
                "computation_query": origin, "computation_position": position,
                "frame": {"episode": 0, "query": origin, "camera": camera,
                          "reference": f"{origin}/{camera}"},
                "copies": [], "unknown_reason": None,
            } for position, camera in ((1, "primary"), (2, "wrist"))]])
            if layer == 0 or query == 0:
                events.append({"kind": "decoder_write", "layer": layer, "destinations": [1, 2]})
        result.append({"kind": "query", "episode": 0, "query": query, "has_cache": query > 0,
                       "current_images": [{}, {}], "frame_references": frames, "succeeded": True,
                       "input_images_unchanged": True, "events": events, "slots": slots,
                       "layouts": [{"length": 3}, {"length": 3}]})
    return result


class SlotTraceReportTests(unittest.TestCase):
    def test_empty_trace_and_boolean_patch_count_rejected(self):
        with self.assertRaisesRegex(ValueError, "header"):
            summarize_rows([])
        example = rows()
        example[0]["patches_per_camera"] = True
        with self.assertRaisesRegex(ValueError, "patch count"):
            summarize_rows(example)

    def test_actual_reference_counts_and_denominators(self):
        result = summarize_rows(rows())
        self.assertEqual(result["counts"]["visual_slot_observations"], 12)
        self.assertEqual(result["counts"]["reused_slot_observations"], 4)
        self.assertEqual(result["counts"]["older_than_previous_query"], 2)
        self.assertEqual(result["max_age_queries"], 2)
        self.assertEqual(result["older_than_previous_fraction_of_reused"], 0.5)

    def test_missing_and_duplicate_query_rejected(self):
        for example in (rows()[:2] + rows()[3:], rows() + rows()[-1:]):
            with self.subTest(), self.assertRaises(ValueError):
                summarize_rows(example)

    def test_future_age_wrong_camera_and_unobserved_freshness_rejected(self):
        for key, value in (("computation_query", 7), ("frame", {}), ("copies", [{}])):
            with self.subTest(key=key):
                example = rows()
                example[2]["slots"][1][1][key] = value
                with self.assertRaises(ValueError):
                    summarize_rows(example)
        example = rows()
        example[2]["events"] = []
        with self.assertRaisesRegex(ValueError, "no observed"):
            summarize_rows(example)

    def test_old_metadata_cannot_change_without_copy_or_write(self):
        example = rows()
        example[3]["slots"][1][1] = copy.deepcopy(example[2]["slots"][0][1])
        with self.assertRaisesRegex(ValueError, "Old metadata changed"):
            summarize_rows(example)

    def test_unknown_is_preserved_not_counted_as_known_reuse(self):
        example = rows()
        example[-1]["slots"][1][1] = {
            "computation_query": None, "computation_position": None, "frame": None,
            "unknown_reason": "failure", "copies": [],
        }
        result = summarize_rows(example)
        self.assertEqual(result["unknown_reasons"], {"failure": 1})
        self.assertEqual(result["counts"]["reused_slot_observations"], 3)


if __name__ == "__main__":
    unittest.main()
