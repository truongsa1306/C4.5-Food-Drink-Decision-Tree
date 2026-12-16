"""Check the embedded route demo against the current saved C4.5 study."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import pickle
import unittest

import pandas as pd
from make_current_notebooks import tree_demo_cells
from src.data import FEATURES


ROOT = Path(__file__).resolve().parents[1]


class TreeRouteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scope = {"pd": pd, "FEATURES": FEATURES}
        for cell in tree_demo_cells(ROOT, 'study'):
            if cell.cell_type == 'code' and any(f in cell.source for f in
                    ('def ve_cay(', 'def validate_demo_input(', 'def theo_doi_mon(')):
                exec(cell.source, cls.scope)
        cls.scope.update(display=lambda x: None, ve_cay=lambda *args, **kwargs: None)
        folder = ROOT / 'outputs/pruning_study'
        method = json.loads((folder / 'decision.json').read_text(encoding="utf-8"))['selected_method']
        cls.tree = pickle.loads((folder / 'models' / (method.lower().replace('-', '_') + '.pkl')).read_bytes())
        pred = pd.read_csv(folder / 'heldout_predictions.csv').set_index('RecipeId')
        cls.expected = pred['pred::' + method]
        sample = pd.read_csv(ROOT / 'data/processed/food_model_sample.csv').set_index('RecipeId')
        cls.rows = sample.loc[pred.index, cls.tree.feature_names_]

    def trace(self, row):
        with redirect_stdout(io.StringIO()):
            return self.scope["theo_doi_mon"](self.tree, "Food.com", row)

    def test_all_holdout_paths(self):
        for rid, row in self.rows.iterrows():
            trace = self.trace(row)
            self.assertEqual(trace["prediction"], self.expected.loc[rid])
            self.assertEqual(trace["nodes"][0], self.tree.root.node_id)
            self.assertEqual(trace["leaf"], self.tree.explain(row)["leaves"][0]["node"])
            self.assertEqual(len(trace["nodes"]), len(trace["path"]) + 1)

    def test_boundary_and_invalid_entries(self):
        node = self.tree.root
        data = self.rows.iloc[0].to_dict()
        data[node.feature] = str(node.threshold).replace('.', ',')
        self.assertEqual(self.trace(data)['nodes'][1], node.left.node_id)
        data[node.feature] = node.threshold + 0.01
        self.assertEqual(self.trace(data)['nodes'][1], node.right.node_id)
        for val in (0, -1, '', float('nan'), float('inf')):
            self.assertIsNone(self.trace({**data, 'RecipeServings': val}))

    def test_browser_history_uses_actual_model(self):
        from src.web_demo import load_demo_api
        from make_current_notebooks import template_cells
        env = load_demo_api(ROOT)
        context = env['load_demo_context'](ROOT)
        env.update(self.scope, demo_context=context, DEMO_MODELS=env["DEMO_MODELS"])
        code = template_cells(ROOT/'notebook_templates/last_recipe.py')[-1].source
        for key, model in context['models'].items():
            values = self.rows.iloc[0].to_dict()
            record = dict(model=key, name="Test", raw=values, true_label=None,
                          result=env["evaluate_demo_input"](model, values, None))
            env["demo_ui"] = {"history": [record]}
            with redirect_stdout(io.StringIO()):
                exec(code, env)
            self.assertEqual(env["vet"]["prediction"], record["result"]["prediction"])
