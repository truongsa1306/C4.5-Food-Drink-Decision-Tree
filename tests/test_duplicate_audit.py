import unittest

import numpy as np
import pandas as pd

from src.data import CLASS_ORDER, FEATURES
from src.duplicate_audit import (TEXT_FIELDS, audit_partitions, identity_counts, input_counts,
                                 separate_inputs, split_overlap, text_counts)


class DuplicateChecks(unittest.TestCase):
    def test_identical_numbers_are_not_identity_or_class(self):
        data = pd.DataFrame(np.zeros((4, len(FEATURES))), columns=FEATURES)
        data["RecipeId"] = [10, 11, 12, 13]
        data["RecipeCategory"] = ["A", "A", "B", "B"]
        data["RecipeServings"] = 1
        data.loc[3, "Calories"] = 0.00001  # do not round close recipes into a match
        before = data.copy()
        self.assertEqual(identity_counts(data)["Lặp mã sau lần đầu"], 0)
        result = input_counts(data)
        self.assertEqual([result[k] for k in ("Nhóm khớp", "Dòng trong nhóm",
                                              "Lặp sau dòng đầu", "Nhóm khác nhãn")], [1, 3, 2, 1])
        pd.testing.assert_frame_equal(before, data)

    def test_normalized_content_requires_all_three_fields(self):
        data = pd.DataFrame([[" RICE ", "２", "wash  rice"], ["rice", "2", "Wash Rice"],
                             ["rice", "3", "wash rice"], ["rice", "NA", "wash rice"],
                             ["rice", None, "wash rice"]], columns=TEXT_FIELDS)
        self.assertEqual(text_counts(data), {"Thiếu văn bản": 2, "Đủ 3 trường": 3,
                                              "Nhóm khớp": 1, "Dòng trong nhóm": 2,
                                              "Lặp sau dòng đầu": 1})

    def test_priority_preserves_outer_and_same_side_matches_and_ignores_test(self):
        data = pd.DataFrame({"RecipeId": range(9), "x_id": [1, 2, 3, 3, 1, 2, 2, 1, 3],
                             "role": ["grow"]*4 + ["inner_validation"]*3 + ["outer_validation", "test"]})
        g, i, v = separate_inputs(data)
        self.assertEqual(g.RecipeId.tolist(), [2, 3])
        self.assertEqual(i.RecipeId.tolist(), [5, 6])
        self.assertEqual(v.RecipeId.tolist(), [7])
        self.assertEqual(split_overlap(g, data.tail(1)),
                         {"Mã chung": 0, "Bộ số chung": 1, "Dòng bên B khớp": 1})
        self.assertEqual(len(data), 9)

    def test_each_fold_is_disjoint_and_every_development_recipe_is_scored_per_repeat(self):
        frame = pd.DataFrame({"RecipeId": range(200), "Class": CLASS_ORDER * 50})
        final, rounds = audit_partitions(frame, 42, 5)
        self.assertEqual(len(rounds), 10)
        dev = set(final.loc[final.role != "test", "RecipeId"])
        self.assertEqual(len(dev), 160)
        for r in (1, 2):
            scored = []
            for fold in range(1, 6):
                current = rounds[r, fold]
                self.assertTrue(current.RecipeId.is_unique)
                self.assertEqual(set(current.RecipeId), dev)
                scored.extend(current.loc[current.role == "outer_validation", "RecipeId"])
            self.assertCountEqual(scored, dev)
        frame.loc[1, "RecipeId"] = frame.loc[0, "RecipeId"]
        with self.assertRaises(ValueError):
            audit_partitions(frame, 42, 5)
