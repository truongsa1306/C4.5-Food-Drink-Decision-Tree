"""Recompute the three-criterion analysis from the individual validation observations."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from make_current_notebooks import template_cells
from src.experiment import classification_metrics
from src.data import CLASS_ORDER


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "outputs/pruning_study"


class JointEvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scope = {"pd": pd, "np": np}
        cell = next(c for c in template_cells(ROOT / "notebook_templates/joint_evaluation.py")
                    if c.source.startswith("def validation_tradeoffs("))
        exec(cell.source, scope)
        cls.evaluate = staticmethod(scope["validation_tradeoffs"])
        cls.raw = pd.read_csv(STUDY / "cv_latency_samples.csv")
        cls.checks = pd.read_csv(STUDY / "cv_joint_folds.csv")[
            ["repeat", "fold", "method", "correct", "n", "nodes", "macro_f1"]]

    def test_validation_predictions_exclude_holdout_and_reproduce_scores(self):
        pred = pd.read_csv(STUDY / "cv_validation_predictions.csv")
        parts = pd.read_csv(STUDY / "cv_partitions.csv").query("role == 'outer_validation'")
        columns = ["repeat", "fold", "RecipeId", "Class"]
        pd.testing.assert_frame_equal(pred[columns], parts[columns].reset_index(drop=True))
        self.assertFalse(pred.duplicated(["repeat", "RecipeId"]).any())
        holdout = pd.read_csv(STUDY / "heldout_predictions.csv")
        self.assertFalse(pred.RecipeId.isin(holdout.RecipeId).any())
        study = pd.read_csv(STUDY / "cv_scores.csv").set_index(["repeat", "fold", "method"])
        for row in self.checks.itertuples():
            rows = pred.loc[pred.repeat.eq(row.repeat) & pred.fold.eq(row.fold)]
            scores, _, _ = classification_metrics(rows.Class, rows["pred::" + row.method], CLASS_ORDER)
            orig = study.loc[row.repeat, row.fold, row.method]
            self.assertEqual(row.nodes, orig.nodes)
            self.assertEqual(row.n, len(rows))
            self.assertAlmostEqual(row.correct / row.n, scores["accuracy"])
            self.assertAlmostEqual(orig.accuracy, scores["accuracy"])
            self.assertAlmostEqual(orig.macro_f1, scores["macro_f1"])
            self.assertAlmostEqual(row.macro_f1, scores["macro_f1"])

    def test_each_round_and_aggregation(self):
        meta = json.loads((STUDY / "cv_latency_metadata.json").read_text(encoding="utf8"))
        self.assertEqual(len(self.raw), len(self.checks) * meta["rounds"])
        self.assertFalse(self.raw.duplicated(["repeat", "fold", "trial", "position"]).any())
        folds, summary, choice = self.evaluate(self.raw, self.checks)
        actual = pd.read_csv(STUDY / "cv_joint_summary.csv", index_col="method")
        pd.testing.assert_frame_equal(summary, actual)
        expected = self.raw.groupby(["repeat", "fold", "method"]).ms.median().groupby("method").mean()
        pd.testing.assert_series_equal(summary.median_ms.sort_index(), expected, check_names=False)
        self.assertEqual(choice, actual.index[actual.joint_choice].item())
        self.assertEqual(len(folds), len(self.checks))

    def test_incomplete_or_duplicate_evidence_rejected(self):
        for clock in (self.raw.iloc[1:], pd.concat([self.raw, self.raw.iloc[:1]])):
            with self.assertRaises(ValueError):
                self.evaluate(clock, self.checks)

    def test_ranking_depends_on_all_three_inputs_and_can_keep_baseline(self):
        # Small decision-rule fixtures only. No such rows are included in the study.
        methods = ["Unpruned", "Slow", "Large", "Inaccurate", "Balanced"]
        common = dict(method=methods, repeat=1, fold=1)
        checks = pd.DataFrame(dict(**common, nodes=[50, 10, 60, 5, 20], correct=[70, 99, 98, 60, 72],
                                   n=100, macro_f1=0.6))
        clock = pd.DataFrame(dict(**common, trial=1, ms=[10, 11, 2, 1, 6]))
        self.assertEqual(self.evaluate(clock, checks)[2], "Balanced")
        self.assertEqual(self.evaluate(clock.iloc[:-1], checks.iloc[:-1])[2], "Unpruned")
