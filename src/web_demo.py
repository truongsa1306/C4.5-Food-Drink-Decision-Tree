"""Local browser UI for notebook viewers without a Jupyter widget renderer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
import webbrowser
import pandas as pd

_SERVERS = {}


def load_demo_api(root):
    namespace = {"ROOT": Path(root), "pd": pd}
    template = (Path(root) / "notebook_templates/interactive_demo.py").read_text(encoding="utf-8")
    for block in template.split("# %%")[1:]:
        header, _, source = block.partition("\n")
        if header.strip() in {"setup-functions", "logic-functions"}:
            exec(compile(source, "notebook-demo-functions", "exec"), namespace)
    return namespace


def start_demo_server(root, port=0, save_dir=None):
    """Return one reusable server per project; only bind the local loopback address."""
    root = Path(root).resolve()
    save_dir = Path(save_dir) if save_dir is not None else root / "outputs/demo"
    key = str(root)
    if key in _SERVERS and _SERVERS[key]["thread"].is_alive():
        return _SERVERS[key]
    api = load_demo_api(root)
    context = api["load_demo_context"](root)
    token, history = secrets.token_urlsafe(24), []
    lock = threading.RLock()
    cases = {key: api["build_demo_cases"](tree, context["holdout"]) for key, tree in context["models"].items()}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, status, value, kind="application/json; charset=utf-8"):
            data = (json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
                    if kind.startswith("application/json") else value.encode("utf-8"))
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def authorized(self):
            supplied = self.headers.get("X-Demo-Token", "")
            if not supplied:
                supplied = parse_qs(urlparse(self.path).query).get("token", [""])[0]
            return secrets.compare_digest(supplied, token)

        def do_GET(self):
            path = urlparse(self.path).path
            if not self.authorized():
                return self.respond(403, {"error": "Mở lại đường dẫn demo được notebook tạo."})
            if path == "/":
                return self.respond(200, (root / "notebook_templates/browser_demo.html").read_text(encoding="utf-8"),
                                    "text/html; charset=utf-8")
            if path == "/api/context":
                return self.respond(200, {"fields": api["DEMO_FIELDS"], "classes": api["CLASS_ORDER"],
                    "models": {k: {"title": api["DEMO_MODELS"][k][0], "stats": v.stats()} for k, v in context["models"].items()},
                    "cases": cases, "status": api["DEMO_STATUS"], "history": history})
            return self.respond(404, {"error": "Không tìm thấy nội dung."})

        def do_POST(self):
            if not self.authorized():
                return self.respond(403, {"error": "Phiên demo không hợp lệ."})
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                return self.respond(415, {"error": "Yêu cầu JSON."})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("Dữ liệu gửi quá lớn hoặc rỗng.")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("Đầu vào phải là một đối tượng JSON.")
                with lock:
                    if self.path == "/api/predict":
                        model_key = body.get("model")
                        if model_key not in context["models"]:
                            raise ValueError("Mô hình không hợp lệ.")
                        raw = body.get("raw", {})
                        if not isinstance(raw, dict) or any(isinstance(v, (dict, list)) for v in raw.values()):
                            raise ValueError("Đặc trưng phải là các ô nhập số.")
                        raw = {f: str(raw.get(f, "")) for f in api["FEATURES"]}
                        result = api["evaluate_demo_input"](context["models"][model_key], raw, body.get("true_label"))
                        sample_case = cases[model_key].get(body.get("case"), {})
                        unchanged = raw == sample_case.get("raw")
                        record = {"model": model_key, "name": str(body.get("name", "")), "raw": raw,
                            "true_label": body.get("true_label"), "result": result,
                            "recipe_id": sample_case.get("recipe_id") if unchanged else None,
                            "source": sample_case.get("source") if unchanged else "Tự nhập / chỉnh sửa dữ liệu"}
                        history.append(record)
                        return self.respond(200, {"record": record, "history": history})
                    if self.path == "/api/save":
                        csv_path, json_path = api["save_demo_history"](history, save_dir)
                        return self.respond(200, {"csv": str(csv_path), "json": str(json_path), "count": len(history)})
                    return self.respond(404, {"error": "Không tìm thấy thao tác."})
            except (ValueError, TypeError, OSError) as error:
                self.respond(400, {"error": str(error)})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True, name="food-demo-http")
    thread.start()
    result = {"url": f"http://127.0.0.1:{server.server_port}/?token={token}", "server": server,
              "thread": thread, "history": history, "api": api}
    _SERVERS[key] = result
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    demo = start_demo_server(Path(__file__).resolve().parents[1], args.port)
    print("Food.com demo:", demo["url"], flush=True)
    if args.open:
        webbrowser.open(demo["url"])
    try:
        demo["thread"].join()
    except KeyboardInterrupt:
        demo["server"].shutdown()


if __name__ == "__main__":
    main()
