"""Synthetic checks only. No study data or saved models required."""
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from engine import mild_first, outcomes, predict_package
from run import CONFIG, train_branch


class WorkflowTests(unittest.TestCase):
    def test_priority_and_scores(self):
        a = np.array([.425,.1,.1])
        b = np.array([.9,.659,.5])
        scores, decisions = mild_first(a, b, .425, .659)
        np.testing.assert_array_equal(decisions, [0,2,1])
        np.testing.assert_allclose(scores.sum(axis=1), 1)
        np.testing.assert_allclose(scores[:,2], (1-a)*b)

    def test_gate_targets(self):
        result = outcomes(np.array([1,0,1]), np.array([.6,.7,.2]), np.array([.8,.2,.2]))
        np.testing.assert_array_equal(result["gain_good"], [1,1,0])
        np.testing.assert_array_equal(result["switch_good"], [0,1,0])

    def test_query_is_excluded(self):
        columns = sorted({c for cfg in CONFIG["branches"].values() for c in cfg["feature_ids"]})
        self.assertEqual(len(columns), 12)
        rng = np.random.default_rng(146)
        x = rng.normal(size=(100,12))
        x[::10,0] = np.nan
        strata = np.tile([0,1,2,2],25)
        tr, va = np.arange(80), np.arange(80,100)
        with threadpool_limits(limits=1):
            for task, group in [("101",0),("105",2)]:
                y = (strata == group).astype(int)
                first = train_branch(x, columns, y, strata, tr, va, task, 5)
                y[va] = 1-y[va]
                changed = x.copy()
                changed[va] += 1000
                other = train_branch(changed, columns, y, strata, tr, va, task, 5)
                for model in (first, other):
                    score, switch, px, pk = predict_package(model, x[va])
                    np.testing.assert_array_equal(score, np.where(switch, pk, px))
                np.testing.assert_allclose(first["meta"][-1].coef_, other["meta"][-1].coef_)
                np.testing.assert_allclose(predict_package(first,x[va])[0], score)


if __name__ == "__main__":
    unittest.main()
