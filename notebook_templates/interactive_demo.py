# %% [markdown]
# ## Giao diện thử thuật toán C4.5
# Chạy các ô dưới bằng **Shift+Enter**, hoặc chọn **Run All** rồi kéo đến giao diện.
# Chọn ca mẫu để điền nhanh, hoặc nhập 12 đặc trưng theo placeholder và đơn vị.
# Bấm **Dự đoán & thêm case** để xem nhãn, điểm lớp tại lá và từng nhánh cây.
# Bấm **Lưu CSV + JSON** để lưu các lần thử; chạy lại ô lịch sử cuối rồi **Ctrl+S** để giữ bảng trong notebook.
#
# Có hai loại fail: **Lỗi nhập liệu** (chưa gọi mô hình) và **Dự đoán sai** (dữ liệu hợp lệ nhưng khác nhãn thật).
# Ca Food.com được chọn từ holdout đã lưu. Ca sửa giá trị để kiểm tra lỗi được ghi là **kịch bản kiểm tra**.
# Các ca chọn để demo không được dùng tính lại accuracy của báo cáo.
# Nguồn: [Food.com](https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews).

# %% setup-functions
import json
import math
import pickle
from datetime import datetime, timezone
from html import escape
from uuid import uuid4
import ipywidgets as widgets
from IPython.display import display, HTML
from src.data import FEATURES, CLASS_ORDER

# Tên hiển thị, đơn vị, ví dụ nhập (không tự điền giá trị vào mẫu mới).
DEMO_FIELDS = {
    "Calories": ("Năng lượng", "kcal", "99.9"),
    "FatContent": ("Chất béo", "g", "0"),
    "SaturatedFatContent": ("Béo bão hòa", "g", "0"),
    "CholesterolContent": ("Cholesterol", "mg", "0"),
    "SodiumContent": ("Natri", "mg", "0.3"),
    "CarbohydrateContent": ("Carbohydrate", "g", "4.2"),
    "FiberContent": ("Chất xơ", "g", "0"),
    "SugarContent": ("Đường", "g", "4.2"),
    "ProteinContent": ("Protein", "g", "0"),
    "PrepMinutes": ("Chuẩn bị", "phút", "5"),
    "CookMinutes": ("Nấu", "phút", "5"),
    "RecipeServings": ("Khẩu phần", "phần", "1"),
}
DEMO_MODELS = {
    "unpruned": ("C4.5-like chưa cắt", "c45_like_unpruned.pkl"),
    "pruned": ("C4.5-like sau cắt", "c45_like_pruned.pkl"),
}
DEMO_STATUS = {
    "correct": "Đúng nhãn đối chiếu", "incorrect": "Dự đoán sai",
    "unverified": "Đã dự đoán — chưa có nhãn thật", "validation_error": "Lỗi nhập liệu",
}

def load_demo_context(root):
    global DEMO_MODELS
    current = root / "outputs/validation_selection"
    study = root / "outputs/pruning_study"
    study_meta = json.loads((study / "decision.json").read_text(encoding="utf-8")) if (study / "decision.json").is_file() else {}
    if "completed_utc" in study_meta:
        method = study_meta["selected_method"]
        model_dir = study / "models"
        prediction_file = study / "heldout_predictions.csv"
        # Keep the original identifiers for saved form history, including when Unpruned wins.
        prediction_columns = {"unpruned": "Unpruned"}
        if method != "Unpruned":
            prediction_columns["pruned"] = method
        for name in study_meta["method_scope"]:
            if name not in prediction_columns.values():
                prediction_columns[name.lower().replace("-", "_")] = name
        DEMO_MODELS = {}
        for key, name in prediction_columns.items():
            title = "C4.5 R8 — chưa hậu cắt tỉa" if name == "Unpruned" else f"C4.5 R8 + {name}"
            if name == method:
                title += " — chọn bằng validation"
            DEMO_MODELS[key] = (title, name.lower().replace("-", "_") + ".pkl")
    elif (current / "selection.json").is_file() and "completed_utc" in json.loads((current / "selection.json").read_text(encoding="utf-8")):
        DEMO_MODELS = {
            "unpruned": ("C4.5 R8 — cấu hình đã chọn, chưa cắt", "selected_unpruned.pkl"),
            "pruned": ("C4.5 R8 + REP — cấu hình đã chọn", "selected_pruned.pkl"),
        }
        model_dir = current / "models"
        prediction_file = current / "heldout_predictions.csv"
        prediction_columns = {"unpruned": "selected_unpruned", "pruned": "selected_pruned"}
    else:
        DEMO_MODELS = {"unpruned": ("C4.5-like chưa cắt (bản trước)", "c45_like_unpruned.pkl"),
                       "pruned": ("C4.5-like sau cắt (bản trước)", "c45_like_pruned.pkl")}
        model_dir = root / "outputs/models"
        prediction_file = root / "outputs/tables/heldout_predictions.csv"
        prediction_columns = {"unpruned": "C4.5-like (gain ratio)", "pruned": "C4.5-like + reduced-error pruning"}
    models = {}
    for key, (_, filename) in DEMO_MODELS.items():
        path = model_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu mô hình {path}. Chạy pipeline của project trước.")
        with path.open("rb") as stream:
            models[key] = pickle.load(stream)  # artifact được tạo bởi project này
        if models[key].feature_names_ != FEATURES:
            raise ValueError("Mô hình và danh sách 12 đặc trưng không khớp. Hãy chạy lại pipeline.")
    predictions = pd.read_csv(prediction_file)
    sample = pd.read_csv(root / "data/processed/food_model_sample.csv")
    holdout = predictions[["RecipeId"]].merge(sample, on="RecipeId", validate="one_to_one")
    if len(holdout) != len(predictions):
        raise ValueError("Không tìm đủ các RecipeId holdout trong mẫu đã lưu.")
    return {"models": models, "holdout": holdout, "prediction_file": prediction_file,
            "prediction_columns": prediction_columns}

# %% load-context
demo_context = load_demo_context(ROOT)
print(f"Đã nạp {len(demo_context['models'])} cây và {len(demo_context['holdout'])} mẫu holdout thật.")
display(pd.DataFrame([
    {"Mô hình": DEMO_MODELS[key][0], **tree.stats()}
    for key, tree in demo_context["models"].items()
]))

# %% logic-functions
def validate_demo_input(raw):
    """Đọc số hữu hạn, không âm; khẩu phần > 0. Hỗ trợ dấu phẩy thập phân."""
    parsed, errors = {}, {}
    for feature in FEATURES:
        value = str(raw.get(feature, "")).strip()
        title, unit, _ = DEMO_FIELDS[feature]
        if not value:
            errors[feature] = f"{title}: cần nhập số ({unit})."
            continue
        if "," in value and ("." in value or value.count(",") > 1):
            errors[feature] = f"{title}: dùng một dấu thập phân, không dùng dấu phân cách hàng nghìn."
            continue
        try:
            number = float(value.replace(",", "."))
        except (ValueError, OverflowError):
            errors[feature] = f"{title}: chỉ nhập số, không kèm chữ hoặc đơn vị."
            continue
        if not math.isfinite(number):
            errors[feature] = f"{title}: NaN và vô cực không hợp lệ."
        elif number < 0 or (feature == "RecipeServings" and number <= 0):
            errors[feature] = f"{title}: phải {'lớn hơn 0' if feature == 'RecipeServings' else 'từ 0 trở lên'}."
        else:
            parsed[feature] = number
    return parsed, errors

def evaluate_demo_input(tree, raw, true_label=None):
    values, errors = validate_demo_input(raw)
    if true_label not in (None, "", *CLASS_ORDER):
        errors["Class"] = "Nhãn đối chiếu phải thuộc bốn lớp của project."
    if errors:
        return {"status": "validation_error", "errors": errors, "prediction": None,
                "values": values, "scores": {}, "path": []}
    frame = pd.DataFrame([values], columns=FEATURES)
    prediction = str(tree.predict(frame)[0])
    explanation = tree.explain(values)
    scores = dict(zip(tree.classes_, map(float, tree.predict_proba(frame)[0])))
    status = ("correct" if prediction == true_label else "incorrect") if true_label else "unverified"
    return {"status": status, "errors": {}, "prediction": prediction, "values": values,
            "scores": scores, "path": explanation["path"],
            "leaf_class_counts": explanation["leaf_class_counts"], "leaf_samples": explanation["leaf_samples"]}

def build_demo_cases(tree, holdout):
    """Chọn đúng/sai từ dự đoán thực của cây đang chọn, có RecipeId để đối chiếu."""
    predicted = tree.predict(holdout[FEATURES])
    cases = {}
    def add_real(key, row, title, expected):
        cases[key] = {"title": title, "name": str(row["Name"]),
                      "raw": {f: str(row[f]) for f in FEATURES}, "true_label": str(row["Class"]),
                      "recipe_id": int(row["RecipeId"]), "source": "Food.com holdout",
                      "expected": expected}
    for label in CLASS_ORDER:
        found = holdout.loc[(predicted == holdout["Class"]) & holdout["Class"].eq(label)]
        if not found.empty:
            add_real("correct_" + label, found.iloc[0], "Đúng nhãn thật — " + label, "correct")
    wrong = holdout.loc[predicted != holdout["Class"]]
    if not wrong.empty:
        add_real("incorrect", wrong.iloc[0], "Fail mô hình — một món bị phân loại sai", "incorrect")
    base = next(iter(cases.values()), None)
    if base is None:
        raise ValueError("Không có mẫu holdout để tạo ca demo.")
    mutations = [
        ("blank", "Fail nhập liệu — bỏ trống Calories", {"Calories": ""}, "validation_error"),
        ("negative", "Fail nhập liệu — Protein âm", {"ProteinContent": "-1"}, "validation_error"),
        ("servings_zero", "Fail nhập liệu — khẩu phần bằng 0", {"RecipeServings": "0"}, "validation_error"),
        ("text", "Fail nhập liệu — thời gian là chữ", {"CookMinutes": "năm phút"}, "validation_error"),
        ("nan", "Fail nhập liệu — NaN", {"SodiumContent": "NaN"}, "validation_error"),
        ("inf", "Fail nhập liệu — vô cực", {"Calories": "inf"}, "validation_error"),
        ("decimal", "Hợp lệ — số thập phân dùng dấu phẩy", {"Calories": "99,9"}, "unverified"),
        ("zero_time", "Hợp lệ — món không cần nấu (0 phút)", {"CookMinutes": "0"}, "unverified"),
    ]
    for key, title, changes, expected in mutations:
        cases[key] = {"title": title, "name": "Thử nghiệm: " + base["name"],
                      "raw": {**base["raw"], **changes}, "true_label": None,
                      "recipe_id": None, "source": f"Kịch bản kiểm tra, biến đổi từ RecipeId {base['recipe_id']}",
                      "expected": expected}
    return cases

def run_demo_examples(context):
    rows = []
    for key, tree in context["models"].items():
        for case in build_demo_cases(tree, context["holdout"]).values():
            result = evaluate_demo_input(tree, case["raw"], case["true_label"])
            rows.append({"Mô hình": DEMO_MODELS[key][0], "Case": case["title"],
                         "RecipeId": case["recipe_id"], "Nguồn": case["source"],
                         "Nhãn thật": case["true_label"], "Dự đoán": result["prediction"],
                         "Kết quả": DEMO_STATUS[result["status"]],
                         "Chi tiết lỗi": "; ".join(result["errors"].values()),
                         "Đúng hành vi mong đợi": result["status"] == case["expected"]})
    return pd.DataFrame(rows)

def demo_history_frame(records):
    frame = pd.DataFrame([{
        "Lần": i + 1, "Tên": r["name"], "Mô hình": DEMO_MODELS[r["model"]][0],
        "Nguồn": r["source"], "RecipeId": r["recipe_id"], "Nhãn thật": r["true_label"],
        "Dự đoán": r["result"]["prediction"], "Trạng thái": DEMO_STATUS[r["result"]["status"]],
        "Lỗi": "; ".join(r["result"]["errors"].values()),
        **{"Nhập " + f: r["raw"][f] for f in FEATURES},
    } for i, r in enumerate(records)])
    if not frame.empty:
        frame["RecipeId"] = pd.array(frame["RecipeId"], dtype="Int64")
    return frame

def save_demo_history(records, folder):
    """Lưu CSV dễ đọc và JSON có đầu vào, điểm lớp, đường đi; mỗi lần là file mới."""
    if not records:
        raise ValueError("Chưa có lần thử nào để lưu. Bấm Dự đoán & thêm case trước.")
    folder.mkdir(parents=True, exist_ok=True)
    stem = "demo_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    csv_path, json_path = folder / (stem + ".csv"), folder / (stem + ".json")
    demo_history_frame(records).to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return csv_path, json_path

# %% [markdown]
# ### Gọi hàm và xem các ca đã chạy thật
# Bảng dưới thử từng cây đã nạp. “Đúng hành vi mong đợi” nghĩa là chương trình xử lý đúng loại ca.
# một ca có trạng thái **Dự đoán sai** vẫn là lỗi phân loại của mô hình và được giữ nguyên để thảo luận.

# %% run-cases
demo_case_results = run_demo_examples(demo_context)
display(demo_case_results.groupby("Mô hình", sort=False)["Đúng hành vi mong đợi"].agg(["size", "sum"])
        .rename(columns={"size": "Ca đã thử", "sum": "Đúng hành vi mong đợi"}))
display(demo_case_results.loc[demo_case_results["Mô hình"].eq(DEMO_MODELS.get("pruned", DEMO_MODELS["unpruned"])[0])])
(ROOT / "outputs/demo").mkdir(parents=True, exist_ok=True)
demo_case_results.to_csv(ROOT / "outputs/demo/example_case_results.csv", index=False, encoding="utf-8-sig")
print(f"Đã chạy {len(demo_case_results)} ca; {int(demo_case_results['Đúng hành vi mong đợi'].sum())} ca đúng hành vi mong đợi.")

# %% ui-functions
def create_demo_interface(context, save_dir):
    """Tạo form, kiểm tra, dự đoán và lưu lịch sử. Trả controls để thử callback trong notebook."""
    model_choice = widgets.Dropdown(options=[(v[0], k) for k, v in DEMO_MODELS.items()],
                                    description="Chọn cây:", layout=widgets.Layout(width="100%"))
    case_choice = widgets.Dropdown(description="Ca mẫu:", layout=widgets.Layout(width="100%"))
    name = widgets.Text(placeholder="Ví dụ: món tôi muốn thử", description="Tên món:", layout=widgets.Layout(width="100%"))
    truth = widgets.Dropdown(options=[("Chưa biết nhãn thật", None)] + [(c, c) for c in CLASS_ORDER],
                             description="Nhãn thật:", layout=widgets.Layout(width="100%"))
    inputs, error_labels, cards = {}, {}, []
    for feature, (title, unit, example) in DEMO_FIELDS.items():
        field = widgets.Text(placeholder=f"VD: {example} ({unit})", description=f"{title} ({unit})",
                             style={"description_width": "145px"}, layout=widgets.Layout(width="100%"))
        error_label = widgets.HTML(value="")
        inputs[feature], error_labels[feature] = field, error_label
        cards.append(widgets.VBox([field, error_label], layout=widgets.Layout(width="48%", min_width="340px")))
    predict_button = widgets.Button(description="Dự đoán & thêm case", button_style="primary", icon="play",
                                    layout=widgets.Layout(width="210px"))
    reset_button = widgets.Button(description="Nhập mẫu mới", icon="plus", layout=widgets.Layout(width="170px"))
    save_button = widgets.Button(description="Lưu CSV + JSON", icon="save", disabled=True,
                                 layout=widgets.Layout(width="180px"))
    provenance, result_view, history_view, save_view = [widgets.HTML() for _ in range(4)]
    state = {"loading": False, "cases": {}, "case": None, "edited": False, "history": []}

    def clear_result():
        result_view.value = "<p>Nhập dữ liệu hoặc chọn ca mẫu rồi bấm <b>Dự đoán & thêm case</b>.</p>"
        for field in inputs.values():
            field.layout.border = ""
        for error in error_labels.values():
            error.value = ""

    def edited(change):
        if state["loading"]:
            return
        clear_result()
        # Đổi feature của mẫu thật trở thành what-if: xóa nhãn thật cũ để tránh báo đúng giả.
        state["edited"] = True
        state["loading"] = True
        truth.value = None
        state["loading"] = False
        provenance.value = "<p><b>Dữ liệu tự nhập / đã chỉnh sửa.</b> Chọn nhãn đối chiếu nếu bạn có nhãn đã xác nhận.</p>"

    def clear_on_label_change(change):
        if not state["loading"]:
            clear_result()

    def load_case(change=None):
        state["loading"] = True
        case = state["cases"].get(case_choice.value)
        state["case"], state["edited"] = case, False
        name.value = case["name"] if case else ""
        truth.value = case["true_label"] if case else None
        for feature, field in inputs.items():
            field.value = case["raw"][feature] if case else ""
        source = case["source"] if case else "Tự nhập mẫu mới"
        rid = f" • RecipeId {case['recipe_id']}" if case and case["recipe_id"] is not None else ""
        provenance.value = f"<p><b>{escape(source + rid)}</b></p>"
        state["loading"] = False
        clear_result()

    def choose_model(change=None):
        state["cases"] = build_demo_cases(context["models"][model_choice.value], context["holdout"])
        case_choice.options = [("Tự nhập — xem placeholder", "manual")] + [(c["title"], k) for k, c in state["cases"].items()]
        case_choice.value = "manual"
        load_case()

    def submit(_=None):
        raw = {f: field.value for f, field in inputs.items()}
        tree = context["models"][model_choice.value]
        result = evaluate_demo_input(tree, raw, truth.value)
        case = state["case"]
        source = case["source"] if case and not state["edited"] else "Tự nhập / chỉnh sửa"
        source_id = case["recipe_id"] if case and not state["edited"] else None
        label_source = "Food.com" if source_id is not None and truth.value == case["true_label"] else ("Người dùng cung cấp" if truth.value else "Chưa có")
        record = {"time_utc": datetime.now(timezone.utc).isoformat(), "name": name.value.strip() or "Mẫu chưa đặt tên",
                  "model": model_choice.value, "source": source, "recipe_id": source_id,
                  "true_label": truth.value, "label_source": label_source, "raw": raw, "result": result}
        state["history"].append(record)
        clear_result()
        for feature, message in result["errors"].items():
            if feature in inputs:
                inputs[feature].layout.border = "2px solid #b91c1c"
                error_labels[feature].value = f'<span style="color:#b91c1c">{escape(message)}</span>'
        color = {"correct": "#166534", "incorrect": "#9a3412", "validation_error": "#b91c1c", "unverified": "#1e40af"}[result["status"]]
        content = f'<h3 style="color:{color}">{escape(DEMO_STATUS[result["status"]])}</h3>'
        content += f"<p>Mẫu: <b>{escape(record['name'])}</b></p>"
        if result["errors"]:
            content += "<p>Hãy sửa các ô được đánh dấu. Mô hình chưa được gọi.</p><ul>" + "".join(f"<li>{escape(e)}</li>" for e in result["errors"].values()) + "</ul>"
        else:
            content += f"<p>Dự đoán: <b>{escape(result['prediction'])}</b> • Nhãn đối chiếu: <b>{escape(truth.value or 'chưa có')}</b> ({escape(label_source)}).</p>"
            score_rows = [{"Lớp": c, "Điểm tại lá": f"{v:.2%}"} for c, v in result["scores"].items()]
            content += pd.DataFrame(score_rows).to_html(index=False, escape=True)
            content += "<p>Điểm là tỷ lệ lớp trong lá, chưa được hiệu chuẩn thành độ tin cậy ngoài thực tế.</p>"
            content += "<details open><summary><b>Đường đi của cây</b></summary><ol>"
            for step in result["path"]:
                title, unit, _ = DEMO_FIELDS[step["feature"]]
                op = "≤" if step["branch"] == "left" else ">"
                rule = f"{title}: {result['values'][step['feature']]:g} {unit} {op} {step['threshold']:g} → {'trái' if step['branch'] == 'left' else 'phải'}"
                content += f"<li>{escape(rule)} (Gain Ratio: {step['gain_ratio']:.4f})</li>"
            content += "</ol></details>"
            counts = ", ".join(f"{k}: {v}" for k, v in result["leaf_class_counts"].items())
            content += f"<p>Món này đi tới lá có {escape(counts)} mẫu huấn luyện. Lớp chiếm nhiều mẫu nhất ở lá là {escape(result['prediction'])}, nên cây chọn lớp đó.</p>"
        result_view.value = content
        recent = demo_history_frame(state["history"]).iloc[-8:, :8]
        recent = recent.astype(object).where(recent.notna(), "—")
        history_view.value = f"<h4>Lịch sử: {len(state['history'])} lần thử (8 lần gần nhất)</h4>" + recent.to_html(index=False, escape=True)
        save_button.disabled = False
        save_view.value = "<p>Có lần thử mới chưa xuất. Bấm Lưu CSV + JSON để lưu ra file.</p>"
        return record

    def save(_=None):
        try:
            paths = save_demo_history(state["history"], save_dir)
            save_view.value = "<p><b>Đã lưu lịch sử:</b></p><ul>" + "".join(f"<li>{escape(str(p))}</li>" for p in paths) + "</ul>"
            return paths
        except (OSError, ValueError) as error:
            save_view.value = f'<p style="color:#b91c1c">Lưu chưa thành công: {escape(str(error))}. Lịch sử vẫn còn trong phiên này; hãy thử lưu lại.</p>'

    def reset(_=None):
        case_choice.value = "manual"
        load_case()

    for field in inputs.values():
        field.observe(edited, names="value")
    truth.observe(clear_on_label_change, names="value")
    name.observe(clear_on_label_change, names="value")
    case_choice.observe(load_case, names="value")
    model_choice.observe(choose_model, names="value")
    predict_button.on_click(submit)
    reset_button.on_click(reset)
    save_button.on_click(save)
    choose_model()
    intro = widgets.HTML("""<h2>Thử phân loại món ăn</h2><p>Chọn ca mẫu hoặc tự nhập dữ liệu, rồi xem cây quyết định đi qua những điều kiện nào.</p>
    <p>Nhập số không kèm đơn vị; dùng dấu chấm hoặc dấu phẩy thập phân (ví dụ 99.9 hoặc 99,9), không dùng dấu phân cách hàng nghìn.
    Dinh dưỡng theo giá trị Food.com cung cấp; thời gian tính bằng phút, khẩu phần phải lớn hơn 0.</p>""")
    grid = widgets.Box(cards, layout=widgets.Layout(display="flex", flex_flow="row wrap", justify_content="space-between"))
    view = widgets.VBox([intro, model_choice, case_choice, provenance, name, truth, grid,
                        widgets.HBox([predict_button, reset_button, save_button], layout=widgets.Layout(flex_flow="row wrap")),
                        result_view, history_view, save_view],
                       layout=widgets.Layout(width="100%", max_width="1050px", padding="16px", border="1px solid #d1d5db"))
    return {"view": view, "inputs": inputs, "name": name, "truth": truth, "model": model_choice,
            "cases": case_choice, "history": state["history"], "predict_button": predict_button,
            "save_button": save_button, "reset_button": reset_button, "result_view": result_view,
            "save_view": save_view, "submit": submit, "save": save}

# %% launch-ui
from src.web_demo import start_demo_server
demo_web = start_demo_server(ROOT)
demo_ui = {"history": demo_web["history"]}
display(HTML(f'''<div style="border:1px solid #888;padding:20px;border-radius:8px">
<h3>Giao diện thử C4.5 trong trình duyệt</h3>
<p><a href="{escape(demo_web['url'])}" target="_blank">Mở giao diện: nhập dữ liệu, thử ca đúng/sai, lưu kết quả</a></p>
<p>Giao diện dùng HTML thông thường, không yêu cầu trình xem notebook hỗ trợ ipywidgets.</p>
<p>Nếu đang xem output đã lưu và liên kết không mở được: chạy lại ô này với kernel đang hoạt động,
hoặc mở <b>Mo_Giao_Dien_Demo.cmd</b> trong thư mục project.</p></div>'''))

# %% [markdown]
# ### Giữ kết quả thử ngay trong notebook
# Sau khi thao tác giao diện, chạy lại ô dưới rồi **Ctrl+S**. CSV/JSON lưu bằng nút trên giao diện giữ cả đầu vào và lỗi,
# còn bảng này giúp người xem notebook đọc lịch sử kể cả khi widget chưa kết nối kernel.
# Để nhập tiếp khi mở lại, chạy lại các ô giao diện. Chỉ xem file tĩnh sẽ không thực hiện được dự đoán mới.

# %% show-history
if demo_ui["history"]:
    display(demo_history_frame(demo_ui["history"]))
else:
    print("Chưa có lần thử tương tác. Thao tác form bên trên, sau đó chạy lại ô này và lưu notebook.")
