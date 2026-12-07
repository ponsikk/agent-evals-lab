import unittest
from unittest.mock import patch

from langgraph.graph import END

from lab.evaluation import estimate_checks
from lab.flow import after_estimate_eval, verify_estimate


class EstimateGate(unittest.TestCase):
    @patch("lab.flow.activity.emit")
    def test_bad_second_artifact_stops_before_review(self, emit):
        state = {
            "run_id": "test",
            "mode": "live",
            "policy": "staged",
            "spec": {"requirements": [{"key": "qa"}]},
            "estimate_task": "t2",
            "estimate": {"rows": [], "rate": 1500, "manual_rub": 0, "assisted_rub": 0},
            "estimate_retry_used": True,
        }
        state.update(verify_estimate(state))
        self.assertEqual(state["estimate_status"], "rejected")
        self.assertEqual(state["corrections"], [])
        self.assertEqual(after_estimate_eval(state), END)
        self.assertFalse(state["checks"][1]["ok"])

    def test_duplicate_and_unexpected_rows(self):
        row = {
            "key": "x",
            "manual": 1,
            "assisted": 1,
            "manual_rub": 1500,
            "assisted_rub": 1500,
        }
        arithmetic, coverage = estimate_checks(
            {"requirements": [{"key": "qa"}]},
            {
                "rows": [row, row],
                "rate": 1500,
                "assisted_rub": 3000,
                "manual_rub": 3000,
            },
        )
        self.assertTrue(arithmetic["ok"])
        self.assertFalse(coverage["ok"])
        self.assertEqual(
            (coverage["missing"], coverage["extra"], coverage["duplicate"]),
            (["qa"], ["x"], ["x"]),
        )
