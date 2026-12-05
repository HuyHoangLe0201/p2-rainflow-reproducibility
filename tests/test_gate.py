import unittest
from rainflow_gate import Outcome, select


def replay(state, actions, branch):
    table = {"hold": ((2, 1), (1, 2)), "track": ((4, 2), (3, 4))}
    return Outcome(table[actions[0]][branch], state["enabled"])


def choose(proposal, budgets):
    return select(("hold",), proposal, state={"enabled": True}, settled=(1, 1),
                  budgets=budgets, outcomes=range(2), replay=replay)


class GateTests(unittest.TestCase):
    def test_device_worst_cases_and_inclusive_budget(self):
        decision = choose(("track",), (5, 5))
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.reserve, (4, 4))

    def test_retains_backup(self):
        for proposal in (("track",), None, ("track", "extra")):
            self.assertEqual(choose(proposal, (4, 5)).actions, ("hold",))

    def test_refuses_missing_feasible_backup(self):
        with self.assertRaises(ValueError):
            choose(("track",), (2, 5))


if __name__ == "__main__":
    unittest.main()

