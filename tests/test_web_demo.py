import json
from pathlib import Path
import tempfile
import unittest
import urllib.request
import urllib.error
from urllib.parse import urlparse, parse_qs
from src.web_demo import start_demo_server

ROOT = Path(__file__).resolve().parents[1]


class BrowserDemoAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.demo = start_demo_server(ROOT, save_dir=cls.temp.name)
        parsed = urlparse(cls.demo["url"])
        cls.base = f"http://{parsed.netloc}"
        cls.token = parse_qs(parsed.query)["token"][0]

    @classmethod
    def tearDownClass(cls):
        cls.demo["server"].shutdown()
        cls.demo["thread"].join(timeout=5)
        cls.demo["server"].server_close()
        cls.temp.cleanup()

    def request(self, path, data=None, token=True):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-Demo-Token"] = self.token
        request = urllib.request.Request(self.base + path, headers=headers,
            data=None if data is None else json.dumps(data).encode("utf-8"))
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)

    def test_requires_local_session_token(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request("/api/context", token=False)
        self.assertEqual(error.exception.code, 403)

    def test_browser_cases_predictions_errors_and_save(self):
        context = self.request("/api/context")
        self.assertEqual(len(context["models"]), 7)
        for model in context["models"]:
            for key, status in [("correct_Beverage", "correct"), ("incorrect", "incorrect"), ("blank", "validation_error")]:
                case = context["cases"][model][key]
                data = self.request("/api/predict", {"model": model, "case": key, "raw": case["raw"],
                    "name": case["name"], "true_label": case["true_label"]})
                self.assertEqual(data["record"]["result"]["status"], status)
                self.assertEqual(data["record"]["recipe_id"], case["recipe_id"])
        saved = self.request("/api/save", {})
        self.assertEqual(saved["count"], 21)
        self.assertEqual(len(json.loads(Path(saved["json"]).read_text(encoding="utf-8"))), 21)
        self.assertTrue(Path(saved["csv"]).is_file())

    def test_notebooks_have_no_unsupported_widget_view_outputs(self):
        for path in (ROOT / "notebooks").glob("*.ipynb"):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for cell in notebook["cells"]:
                for output in cell.get("outputs", []):
                    self.assertNotIn("application/vnd.jupyter.widget-view+json", output.get("data", {}), str(path))


if __name__ == "__main__":
    unittest.main()
