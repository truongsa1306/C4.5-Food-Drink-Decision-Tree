"""Smoke tests for the cells used during the presentation, including a fresh kernel."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import pickle
import unittest
from unittest.mock import patch

import pandas as pd

from src.pruning import cost_complexity_path
from src.pruning_study import METHODS


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "outputs/pruning_study"


class FullDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        book = json.loads((ROOT / "notebooks/00_Full_Project_Demo.ipynb").read_text(encoding="utf-8"))
        cls.sources = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]

    def cell(self, text):
        return next(code for code in self.sources if text in code)

    def test_all_decisions_even_when_ccp_keeps_the_root_tree(self):
        models = {}
        for name in METHODS:
            file = name.lower().replace("-", "_") + ".pkl"
            models[name] = pickle.loads((STUDY / "models" / file).read_bytes())
        ns = dict(demo_models=models, OUT=STUDY, pd=pd, display=lambda obj: None,
                  cost_complexity_path=cost_complexity_path)
        exec(self.cell("def show_pruning_decision("), ns)
        out = StringIO()
        with redirect_stdout(out):
            for name in METHODS:
                ns["show_pruning_decision"](name)
        self.assertIn("CCP chọn bước", out.getvalue())
        expected = pd.read_csv(STUDY / "test_metrics.csv").set_index("method")
        self.assertEqual(models["Unpruned"].stats()["nodes"], expected.loc["Unpruned", "nodes"])

    def test_comparison_cell_after_restart(self):
        ns = {}
        with patch("IPython.display.display") as show, redirect_stdout(StringIO()):
            exec(self.cell("def so_sanh_mot_mon("), ns)
            self.assertEqual(show.call_args_list[0].args[0]["Cây"].tolist(), METHODS)
            for name in METHODS:
                ns["so_sanh_mot_mon"](356053, name)
                self.assertGreater(len(show.call_args.args[0]), 0)
            count = show.call_count
            ns["so_sanh_mot_mon"](169872, "invalid")
            ns["so_sanh_mot_mon"](-1, "MEP")
            self.assertEqual(show.call_count, count)

    def test_comparison_chart_after_restart(self):
        with patch("IPython.display.display") as show, redirect_stdout(StringIO()):
            exec(self.cell("def plot_joint_validation("), {})
            self.assertTrue(show.call_args.args[0].data.startswith(b"\x89PNG"))
