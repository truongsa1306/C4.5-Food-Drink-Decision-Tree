"""Small code-level checks. Toy fixtures validate mechanics only; they are not study results."""

import unittest
import numpy as np
import pandas as pd

from src.c45 import C45LikeTree, entropy
from src.data import FEATURES
from src.experiment import classification_metrics, stratified_kfold_indices


class TreeMechanicsTests(unittest.TestCase):
    def test_entropy_for_balanced_binary_labels(self):
        self.assertAlmostEqual(entropy(["A", "A", "B", "B"]), 1.0)

    def test_numeric_tree_separates_simple_fixture(self):
        X = pd.DataFrame({"signal": [1.0, 2.0, 3.0, 4.0]})
        y = np.array(["cold", "cold", "hot", "hot"], dtype=object)
        model = C45LikeTree(max_depth=2, min_samples_leaf=1, random_state=1).fit(X, y)
        self.assertFalse(model.root.is_leaf)
        self.assertEqual(model.predict(X).tolist(), y.tolist())
        self.assertIn("signal <=", model.rules()[0]["rules"])

    def test_pruning_accepts_a_validation_partition(self):
        X = pd.DataFrame({"signal": [1., 2., 3., 4., 5., 6.]})
        y = np.array(["a", "a", "a", "b", "b", "b"], dtype=object)
        model = C45LikeTree(max_depth=3, min_samples_leaf=1, random_state=1).fit(X.iloc[:4], y[:4])
        model.reduced_error_prune(X.iloc[4:], y[4:])
        self.assertGreaterEqual(model.stats()["nodes"], 1)
        self.assertEqual(len(model.predict(X.iloc[4:])), 2)

    def test_feature_list_excludes_labels_and_metadata(self):
        self.assertEqual(len(FEATURES), 12)
        for name in ["Class", "RecipeCategory", "RecipeId", "Name"]:
            self.assertNotIn(name, FEATURES)


class EvaluationMechanicsTests(unittest.TestCase):
    def test_metrics_and_confusion_matrix(self):
        scores, matrix, _ = classification_metrics(
            ["A", "A", "B", "B"], ["A", "B", "B", "B"], ["A", "B"]
        )
        self.assertEqual(scores["accuracy"], 0.75)
        self.assertEqual(scores["n"], 4)
        self.assertEqual(int(matrix.loc["A", "B"]), 1)

    def test_stratified_folds_cover_each_row_once_as_validation(self):
        y = np.array(["A"] * 10 + ["B"] * 10, dtype=object)
        folds = list(stratified_kfold_indices(y, n_splits=5, random_state=4))
        validation = np.concatenate([valid for _, valid in folds])
        self.assertEqual(sorted(validation.tolist()), list(range(20)))
        for _, valid in folds:
            self.assertEqual(pd.Series(y[valid]).value_counts().to_dict(), {"A": 2, "B": 2})


if __name__ == "__main__":
    unittest.main()
