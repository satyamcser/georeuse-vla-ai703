import copy
import unittest

from analysis import stage1_actual_policy_reference_package as package


class ActualPolicyReferencePackageTests(unittest.TestCase):
    def test_actual_pinned_inputs_produce_exact_preload_books(self):
        records = package.load_inputs()
        plan, requirements, consumption, weights = package.build(
            records,
            "/rhome/satyam/projects/georeuse-vla/runs/stage1-actual-policy-reference-test",
        )
        self.assertEqual(plan["copy_bytes"], 15_939_159_399)
        self.assertEqual(set(requirements), {"model", "components"})
        self.assertEqual(len(requirements["model"]), 4)
        self.assertEqual(len(requirements["components"]), 2)
        self.assertEqual(consumption["installed_weights"]["model"]["matched_entries"], 982)
        self.assertEqual(
            consumption["installed_weights"]["model"]["bfloat16_bytes"], 15_082_474_368
        )
        self.assertEqual(consumption["installed_weights"]["head"]["matched_entries"], 16)
        self.assertEqual(consumption["installed_weights"]["proprio"]["matched_entries"], 4)
        self.assertEqual(set(weights), {"model", "head", "proprio"})

    def test_reference_denominator_changes_fail_closed(self):
        records = package.load_inputs()
        changed = copy.deepcopy(records)
        changed["model"]["bfloat16_bytes"] += 2
        with self.assertRaisesRegex(ValueError, "Main-model"):
            package.build(
                changed,
                "/rhome/satyam/projects/georeuse-vla/runs/stage1-actual-policy-reference-bad",
            )

    def test_bad_digest_and_copy_denominator_fail_closed(self):
        records = package.load_inputs()
        name = next(iter(records["model"]["tensors"]))
        records["model"]["tensors"][name]["declared_bfloat16_bytes_sha256"] = "x" * 64
        with self.assertRaisesRegex(ValueError, "Malformed"):
            package.build(
                records,
                "/rhome/satyam/projects/georeuse-vla/runs/stage1-actual-policy-reference-digest",
            )


if __name__ == "__main__":
    unittest.main()
