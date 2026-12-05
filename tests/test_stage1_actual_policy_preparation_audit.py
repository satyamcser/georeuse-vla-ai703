import copy
import json
import unittest

from analysis import stage1_actual_policy_preparation_audit as audit


class ActualPolicyPreparationAuditTests(unittest.TestCase):
    def plan(self):
        return json.loads(audit.PLAN.read_text())

    def test_capacity_contract_uses_two_copy_reserve_and_inode_margin(self):
        plan = self.plan()
        result = audit.capacity_contract(
            plan,
            2 * plan["copy_bytes"],
            len(plan["active_files"]) + audit.MIN_EXTRA_INODES,
        )
        self.assertTrue(result["capacity_valid"])
        self.assertEqual(result["required_available_bytes"], 2 * plan["copy_bytes"])

    def test_capacity_and_inode_shortfalls_fail_closed(self):
        plan = self.plan()
        for available_bytes, available_inodes in (
            (2 * plan["copy_bytes"] - 1, 1000),
            (2 * plan["copy_bytes"], len(plan["active_files"]) + 99),
        ):
            with (
                self.subTest(available_bytes=available_bytes, available_inodes=available_inodes),
                self.assertRaisesRegex(ValueError, "capacity/inode"),
            ):
                audit.capacity_contract(plan, available_bytes, available_inodes)

    def test_copy_denominator_is_not_mutated(self):
        plan = self.plan()
        before = copy.deepcopy(plan)
        audit.capacity_contract(plan, 10**15, 10**9)
        self.assertEqual(plan, before)


if __name__ == "__main__":
    unittest.main()
