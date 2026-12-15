"""Mechanics fixtures are synthetic; they are never reported as Food.com scores."""
import unittest
import inspect
import numpy as np
import pandas as pd
from src.c45_original import C45Tree, weighted_entropy
from src.validation_selection import make_partitions, select_configuration


class C45OriginalTests(unittest.TestCase):
    def test_numeric_r8_threshold_cost_and_snap(self):
        X = pd.DataFrame({"x": [1., 2., 3., 4.]})
        tree = C45Tree(min_samples_leaf=1).fit(X, ["a", "a", "b", "b"])
        self.assertEqual(tree.root.threshold, 2.)
        self.assertAlmostEqual(tree.root.raw_gain, 1.)
        self.assertAlmostEqual(tree.root.threshold_cost, np.log2(3) / 4)
        self.assertAlmostEqual(tree.root.information_gain, 1. - np.log2(3) / 4)
        self.assertEqual(tree.predict(X).tolist(), ["a", "a", "b", "b"])

    def test_categorical_three_way_split(self):
        X = pd.DataFrame({"kind": ["red", "red", "green", "green", "blue", "blue"]})
        y = ["A", "A", "B", "B", "C", "C"]
        tree = C45Tree().fit(X, y)
        self.assertEqual(tree.root.kind, "categorical")
        self.assertEqual(len(tree.root.children), 3)
        self.assertEqual(tree.predict(X).tolist(), y)

    def test_fractional_missing_mass_gain_and_unseen_category(self):
        X = pd.DataFrame({"kind": ["a", "a", "b", "b", None]})
        tree = C45Tree(min_samples_leaf=1).fit(X, ["yes", "yes", "no", "no", "yes"])
        self.assertAlmostEqual(tree.root.information_gain, .8)
        self.assertAlmostEqual(tree.root.gain_ratio, .8 / weighted_entropy([2., 2., 1.]))
        self.assertAlmostEqual(sum(n.n_samples for n in tree.root.children.values()), 5.)
        for child in tree.root.children.values():
            self.assertAlmostEqual(child.n_samples, 2.5)
        unknown = pd.DataFrame({"kind": [None, "never seen"]})
        np.testing.assert_allclose(tree.predict_proba(unknown), [[.4, .6], [.4, .6]])
        self.assertEqual(len(tree.explain({"kind": None})["leaves"]), 2)

    def test_all_missing_and_zero_weights_and_refit(self):
        tree = C45Tree(min_samples_leaf=1).fit(pd.DataFrame({"x": [np.nan] * 4}), ["a", "a", "b", "b"])
        self.assertTrue(tree.root.is_leaf)
        np.testing.assert_allclose(tree.predict_proba(pd.DataFrame({"x": [None]})), [[.5, .5]])
        tree.fit(pd.DataFrame({"x": [1., 2., 3.]}), ["a", "a", "b"], sample_weight=[1., 1., 0.])
        self.assertEqual(tree.classes_, ["a"])
        self.assertEqual(tree.root.n_samples, 2.)

    def test_validation_errors_do_not_increase_with_missing_routing(self):
        X = pd.DataFrame({"a": [1., 2., 3., 4., 5., 6., np.nan, np.nan],
                          "b": ["x", "y", "z", "x", "y", "z", "x", "y"]})
        y = np.array(["a", "a", "b", "b", "b", "a", "a", "b"])
        tree = C45Tree(min_samples_leaf=1).fit(X, y)
        before = int(np.sum(tree.predict(X) != y))
        tree.reduced_error_prune(X, y)
        self.assertLessEqual(int(np.sum(tree.predict(X) != y)), before)
        self.assertTrue(all(r["errors_if_cut"] <= r["errors_before"] for r in tree.pruning_log_ if r["accepted"]))
        np.testing.assert_allclose(tree.predict_proba(X).sum(axis=1), 1.)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            C45Tree().fit(pd.DataFrame({"x": [np.inf, 2.]}), ["a", "b"])
        with self.assertRaises(ValueError):
            C45Tree(min_samples_leaf=0)

    def test_r8_collapses_split_that_does_not_reduce_training_errors(self):
        X = pd.DataFrame({"kind": ["red"] * 5 + ["blue"] * 3})
        tree = C45Tree(min_samples_leaf=1, max_depth=1).fit(X, ["a", "a", "a", "a", "b", "a", "a", "b"])
        self.assertTrue(tree.root.is_leaf)
        self.assertEqual(tree.root.reason, "training_error_collapse")


class SelectionTests(unittest.TestCase):
    def test_partition_roles_are_disjoint_and_complete(self):
        y = np.repeat(["A", "B", "C", "D"], 500)
        p = make_partitions(y)
        self.assertEqual({k: len(p[k]) for k in ["grow", "prune", "validation", "test"]},
                         {"grow": 960, "prune": 240, "validation": 400, "test": 400})
        joined = np.concatenate([p[k] for k in ["grow", "prune", "validation", "test"]])
        self.assertEqual(sorted(joined.tolist()), list(range(2000)))
        self.assertFalse(set(p["development"]) & set(p["test"]))

    def test_selection_depends_on_validation_and_has_no_test_argument(self):
        X = pd.DataFrame({"x": np.arange(20, dtype=float)})
        y = np.array(["a"] * 10 + ["b"] * 10)
        configs = [{"max_depth": 0, "min_samples_leaf": 1}, {"max_depth": 2, "min_samples_leaf": 1}]
        table, winner = select_configuration(X, y, X, y, X, y, configs)
        self.assertEqual(winner, configs[1])
        self.assertEqual(int(table.selected.sum()), 1)
        _, changed = select_configuration(X, y, X, y, X, np.repeat("a", 20), configs)
        self.assertEqual(changed, configs[0])
        self.assertFalse(any("test" in name for name in inspect.signature(select_configuration).parameters))


if __name__ == "__main__":
    unittest.main()
