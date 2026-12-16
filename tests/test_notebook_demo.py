"""Real-artifact checks for notebook form behavior, separate from research metrics."""
import json
from pathlib import Path
import tempfile
import unittest
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class NotebookDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = {"ROOT": ROOT, "pd": pd}
        template = (ROOT / "notebook_templates/interactive_demo.py").read_text(encoding="utf-8")
        for block in template.split("# %%")[1:]:
            header, _, source = block.partition("\n")
            if header.strip() in {"setup-functions", "logic-functions", "ui-functions"}:
                exec(compile(source, "notebook-demo", "exec"), cls.ns)
        cls.context = cls.ns["load_demo_context"](ROOT)

    def test_real_cases_match_saved_predictions_and_expected_behavior(self):
        saved = pd.read_csv(self.context["prediction_file"]).set_index("RecipeId")
        holdout = self.context["holdout"]
        for key, column in self.context["prediction_columns"].items():
            tree = self.context["models"][key]
            predicted = tree.predict(holdout[self.ns["FEATURES"]]).tolist()
            self.assertEqual(predicted, saved.loc[holdout.RecipeId, "pred::" + column].tolist())
        results = self.ns["run_demo_examples"](self.context)
        self.assertTrue(results["Đúng hành vi mong đợi"].all())
        self.assertEqual(set(self.context["prediction_columns"].values()), {
            "Unpruned", "Pre-pruning", "REP", "PEP", "EBP", "CCP", "MEP"})
        self.assertEqual(len(results), 7 * 13)
        self.assertEqual((results["Kết quả"] == "Dự đoán sai").sum(), 7)

    def test_invalid_input_never_reaches_the_tree(self):
        class ForbiddenTree:
            def predict(self, frame):
                raise AssertionError("Invalid input reached model")
        base = {f: "1" for f in self.ns["FEATURES"]}
        for feature, value in [("Calories", ""), ("Calories", "NaN"), ("Calories", "inf"),
                               ("Calories", "1e309"), ("Calories", "1,000.2"),
                               ("ProteinContent", "-2"), ("RecipeServings", "0"),
                               ("CookMinutes", "5 phút")]:
            with self.subTest(feature=feature, value=value):
                result = self.ns["evaluate_demo_input"](ForbiddenTree(), {**base, feature: value})
                self.assertEqual(result["status"], "validation_error")
                self.assertIn(feature, result["errors"])
        values, errors = self.ns["validate_demo_input"]({**base, "Calories": " 99,9 ", "CookMinutes": "0"})
        self.assertFalse(errors)
        self.assertEqual(values["Calories"], 99.9)
        self.assertEqual(values["CookMinutes"], 0)

    def test_buttons_dirty_form_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            ui = self.ns["create_demo_interface"](self.context, Path(folder))
            self.assertTrue(ui["save_button"].disabled)
            self.assertTrue(all(w.placeholder and w.value == "" for w in ui["inputs"].values()))
            ui["cases"].value = "correct_Beverage"
            ui["predict_button"].click()
            self.assertEqual(ui["history"][-1]["result"]["status"], "correct")
            ui["inputs"]["Calories"].value = "100.25"
            self.assertIsNone(ui["truth"].value)
            self.assertNotIn("Điểm tại lá", ui["result_view"].value)
            ui["predict_button"].click()
            self.assertEqual(ui["history"][-1]["result"]["status"], "unverified")
            self.assertIsNone(ui["history"][-1]["recipe_id"])
            ui["cases"].value = "incorrect"
            ui["predict_button"].click()
            self.assertEqual(ui["history"][-1]["result"]["status"], "incorrect")
            ui["cases"].value = "nan"
            ui["predict_button"].click()
            self.assertEqual(ui["history"][-1]["result"]["status"], "validation_error")
            self.assertIn("b91c1c", ui["inputs"]["SodiumContent"].layout.border)
            ui["name"].value = '<img src=x onerror="alert(1)">'
            ui["predict_button"].click()
            self.assertNotIn("<img", ui["result_view"].value)
            before_save = len(ui["history"])
            ui["save_button"].click()
            json_files = list(Path(folder).glob("*.json"))
            self.assertEqual(len(json_files), 1)
            records = json.loads(json_files[0].read_text(encoding="utf-8"))
            self.assertEqual(len(records), before_save)
            self.assertTrue(records[0]["result"]["path"])
            self.assertEqual(records[-1]["raw"]["SodiumContent"], "NaN")
            ui["save_button"].click()
            self.assertEqual(len(list(Path(folder).glob("*.json"))), 2)
            ui["reset_button"].click()
            self.assertTrue(all(w.value == "" for w in ui["inputs"].values()))
            self.assertEqual(len(ui["history"]), before_save)
            ui["model"].value = "pruned"
            ui["cases"].value = "incorrect"
            ui["predict_button"].click()
            self.assertEqual(ui["history"][-1]["result"]["status"], "incorrect")
            ui["view"].close()


if __name__ == "__main__":
    unittest.main()
