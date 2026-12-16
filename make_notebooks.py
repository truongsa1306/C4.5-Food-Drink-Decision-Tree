"""Generate five review/demo notebooks, including the interactive input form."""

from __future__ import annotations

import json
from pathlib import Path
import textwrap


def interactive_demo_cells() -> list[tuple[str, str]]:
    """Embed the editable percent-cell template as actual notebook cells."""
    template = Path(__file__).parent / "notebook_templates" / "interactive_demo.py"
    cells = []
    for block in template.read_text(encoding="utf-8").split("# %%")[1:]:
        header, _, body = block.partition("\n")
        if "[markdown]" in header:
            body = "\n".join(line[2:] if line.startswith("# ") else "" if line == "#" else line
                             for line in body.splitlines())
            cells.append(("markdown", body.strip()))
        else:
            cells.append(("code", body.strip()))
    return cells


def extra_tree_demo(root, filename, definitions):
    from make_current_notebooks import tree_demo_cells, template_cells
    def pairs(cells):
        return [(c.cell_type,c.source) for c in cells]
    if filename.startswith("02_"):
        at = next(i+1 for i,(_,src) in enumerate(definitions) if "tree = C45LikeTree(" in src)
        definitions[at:at] = pairs(tree_demo_cells(root, "baseline"))
    if filename.startswith("03_"):
        from make_current_notebooks import implementation_cells
        at = next(i for i,(_,src) in enumerate(definitions) if "model_comparison_svg(cv_summary" in src)
        definitions[at:at] = pairs(implementation_cells(root / "src" / "visualization.py", names={
            "COLORS", "_text", "_write", "model_comparison_svg", "cv_folds_svg", "confusion_matrix_svg",
            "roc_curve_svg", "roc_auc_comparison_svg", "tree_svg",
        }))
    if filename.startswith("04_"):
        at = next(i+1 for i,(_,src) in enumerate(definitions) if "def validate_demo_input(" in src)
        definitions[at:at] = pairs(tree_demo_cells(root, "live"))
        definitions += pairs(template_cells(root/"notebook_templates/last_recipe.py"))
    return definitions


def _cell(kind: str, source: str, cell_id: str) -> dict:
    return {
        "cell_type": kind,
        "id": cell_id,
        "metadata": {},
        "source": textwrap.dedent(source).strip("\n").splitlines(keepends=True),
        **({"execution_count": None, "outputs": []} if kind == "code" else {}),
    }


def build_notebooks(root: str | Path) -> list[Path]:
    root = Path(root)
    notebooks = root / "notebooks"
    notebooks.mkdir(parents=True, exist_ok=True)
    root_setup = """
    from pathlib import Path
    import sys
    import pandas as pd
    ROOT = Path.cwd()
    while not (ROOT / "run.py").is_file() and ROOT != ROOT.parent:
        ROOT = ROOT.parent
    if not (ROOT / "run.py").is_file():
        raise FileNotFoundError("Open the C45_Food_Final_Project folder as the workspace.")
    sys.path.insert(0, str(ROOT))
    """
    specs = [
        (
            "01_Data_Preprocessing.ipynb",
            [
                ("markdown", """
                # 01 — Dữ liệu Food.com và sáu bước tiền xử lý

                Notebook hiển thị các dòng Food.com thật ở từng giai đoạn, số dòng trước/sau từng bước, phân bố category và trường thiếu. Kết quả đầu ra sẽ được lưu ngay trong notebook sau khi chạy.

                Đầu vào gồm hơn 500 nghìn công thức Food.com. Bài toán giữ đúng bốn giá trị RecipeCategory: Beverages, Dessert, Lunch/Snacks, One Dish Meal. RecipeId/Name chỉ phục vụ truy vết; target Class không nằm trong feature.

                **Sáu bước:** kiểm tra nguồn; chọn category và tạo nhãn; loại trùng RecipeId; parse thời gian và đổi kiểu số; loại hàng thiếu/không hợp lệ ở 12 feature; tạo cohort hợp lệ và mẫu cân bằng tối đa 500 mỗi lớp.

                Nguồn dữ liệu: [Food.com recipes trên Kaggle](https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews); bản CSV dùng trong project và checksum được ghi ở `data/DATA_SOURCE.md`.
                """),
                ("code", root_setup),
                ("code", """
                audit = pd.read_csv(ROOT / "outputs/tables/preprocessing_audit.csv")
                examples = pd.read_csv(ROOT / "outputs/tables/preprocessing_stage_examples.csv")
                display(audit[["step", "name", "rows_before", "rows_after", "rows_removed", "detail"]])

                def show_step(step_number):
                    row = audit.loc[audit["step"].eq(step_number)].iloc[0]
                    print(f"Bước {step_number}: {row['name']}")
                    print(f"Dòng trước: {row['rows_before']:,} | sau: {row['rows_after']:,} | loại: {row['rows_removed']:,}")
                    print(row["detail"])
                    display(examples.loc[examples["step"].eq(step_number)].drop(columns=["step", "stage_name"]).reset_index(drop=True))
                """),
                ("markdown", "### Bước 1 — Kiểm tra nguồn và thiếu dữ liệu\n\nBảng dưới lấy trực tiếp các dòng đầu của CSV gốc; bảng thiếu dữ liệu thống kê toàn bộ file.") ,
                ("code", """
                show_step(1)
                missingness = pd.read_csv(ROOT / "outputs/tables/missingness_source_columns.csv")
                display(missingness.sort_values("missing_count", ascending=False).head(12))
                """),
                ("markdown", "### Bước 2 — Chọn nhãn mục tiêu\n\nChỉ giữ bốn category đã chọn và ánh xạ sang nhãn `Class`.") ,
                ("code", "show_step(2)"),
                ("markdown", "### Bước 3 — Loại RecipeId trùng\n\nGiữ lần xuất hiện đầu tiên trước khi chia train/test để cùng một công thức không rơi vào hai tập khác nhau.") ,
                ("code", "show_step(3)"),
                ("markdown", "### Bước 4 — Chuyển kiểu dữ liệu\n\nPrepTime/CookTime được đổi sang phút; các trường dinh dưỡng được parse thành số. Hãy đối chiếu PrepMinutes/CookMinutes với PrepTime/CookTime ở bảng mẫu.") ,
                ("code", "show_step(4)"),
                ("markdown", "### Bước 5 — Lọc hàng không dùng được\n\nLoại hàng thiếu feature bắt buộc, có giá trị âm hoặc số khẩu phần không dương. Các cờ có thể chồng lấp nên không cộng số cờ để suy ra số dòng bị loại.") ,
                ("code", "show_step(5)"),
                ("markdown", "### Bước 6 — Tạo cohort và mẫu cân bằng\n\nGiữ toàn bộ cohort hợp lệ, sau đó lấy tối đa 500 dòng mỗi lớp bằng seed cố định để so sánh mô hình.") ,
                ("code", "show_step(6)"),
                ("code", """
                source_counts = pd.read_csv(ROOT / "outputs/tables/source_class_counts.csv")
                eligible_counts = pd.read_csv(ROOT / "outputs/tables/eligible_class_counts.csv")
                sampled_counts = pd.read_csv(ROOT / "outputs/tables/model_sample_class_counts.csv")
                display(source_counts.merge(eligible_counts, on="Class").merge(sampled_counts, on="Class"))
                """),
                ("code", """
                cleaned = pd.read_csv(ROOT / "data/processed/food_model_sample.csv")
                display(cleaned.head(8))
                print(f"Rows: {len(cleaned):,}; numeric features: 12; classes: {cleaned['Class'].nunique()}")
                print("Features:", ", ".join(column for column in cleaned.columns if column not in ["RecipeId", "Name", "RecipeCategory", "Class"]))
                """),
                ("markdown", """
                ### Cách diễn giải kết quả

                Các dòng bị loại có thể trùng nhiều cờ chất lượng cùng lúc; số lượng “cờ” không được cộng để suy ra số hàng đã loại. Mẫu cân bằng chỉ dùng cho so sánh thuật toán và không mô tả tỷ lệ category ngoài thực tế. Dữ liệu sạch đầy đủ hơn nằm ở data/processed/food_cleaned.csv.
                """),
                ("code", """
                from IPython.display import SVG, display
                display(SVG(filename=str(ROOT / "outputs/figures/class_distribution.svg")))
                """),
            ],
        ),
        (
            "02_C45_Formula_And_Tree.ipynb",
            [
                ("markdown", """
                # 02 — Nguồn công thức và cây C4.5-like

                Shannon (1948) đặt entropy thông tin trong lý thuyết thông tin. Quinlan (1986) trình bày ID3; Quinlan (1993) mô tả hệ C4.5 và Gain Ratio. Công thức ở đây được dùng để đo mức hỗn loạn lớp trước/sau phép chia.

                H(S) = −Σ p(c) log₂ p(c)

                Gain(S,A) = H(S) − Σᵥ (|Sᵥ|/|S|) H(Sᵥ)

                SplitInfo(S,A) = −Σᵥ (|Sᵥ|/|S|) log₂(|Sᵥ|/|S|)

                GainRatio(S,A) = Gain(S,A) / SplitInfo(S,A)

                Với thuộc tính số, implementation kiểm tra ngưỡng giữa hai giá trị kề nhau sau sắp xếp. Nó giữ ngưỡng Gain cao nhất của mỗi feature, áp dụng bộ lọc average-gain và chọn Gain Ratio lớn nhất. Đây là cách dạy học C4.5-like, không phải toàn bộ C4.5 Release 8.
                """),
                ("code", root_setup),
                ("code", """
                import numpy as np
                from src.data import FEATURES
                from src.c45 import C45LikeTree, entropy

                sample = pd.read_csv(ROOT / "data/processed/food_model_sample.csv")
                test = pd.read_csv(ROOT / "outputs/tables/heldout_predictions.csv")
                test_ids = set(test["RecipeId"])
                development = sample.loc[~sample["RecipeId"].isin(test_ids)].reset_index(drop=True)
                X = development[FEATURES].astype(float)
                y = development["Class"].astype(str).to_numpy()
                tree = C45LikeTree(criterion="gain_ratio", max_depth=6, min_samples_leaf=5, random_state=20003).fit(X, y)
                root = tree.root

                parent_entropy = entropy(y)
                left = X[root.feature] <= root.threshold
                left_entropy = entropy(y[left.to_numpy()])
                right_entropy = entropy(y[~left.to_numpy()])
                n_left, n_right, n = int(left.sum()), int((~left).sum()), len(y)
                weighted_entropy = n_left/n * left_entropy + n_right/n * right_entropy
                gain = parent_entropy - weighted_entropy
                split_info = -(n_left/n*np.log2(n_left/n) + n_right/n*np.log2(n_right/n))
                gain_ratio = gain / split_info if split_info else 0.0

                print(f"Training rows: {n:,}")
                print(f"Root rule: {root.feature} <= {root.threshold:.6g}")
                print(f"H(parent)={parent_entropy:.4f}; H(children weighted)={weighted_entropy:.4f}")
                print(f"Gain={gain:.4f}; SplitInfo={split_info:.4f}; GainRatio={gain_ratio:.4f}")
                print("Stored root:", root.information_gain, root.gain_ratio)
                print("Tree:", tree.stats())
                """),
                ("markdown", """
                ### Cách đọc một ngưỡng

                Nếu một món có Calories thấp hơn hoặc bằng ngưỡng ở nút, nó đi nhánh trái; nếu lớn hơn, đi nhánh phải. Hết đường đi, nhãn lá là lớp đa số của các công thức huấn luyện ở lá đó. Gain Ratio là tiêu chí chọn phép chia, không phải accuracy.
                """),
                ("code", """
                display(pd.DataFrame(tree.rules()))
                print("Root-node class counts after split:")
                display(pd.crosstab(pd.Series(np.where(left, "left: <= threshold", "right: > threshold"), name="branch"), pd.Series(y, name="Class")))
                """),
                ("markdown", """
                ### Tài liệu gốc

                - Shannon, 1948, A Mathematical Theory of Communication.
                - Quinlan, 1986, Induction of Decision Trees.
                - Quinlan, 1993, C4.5: Programs for Machine Learning.

                Nguồn thuật toán nằm trong các liên kết ở trên; giới hạn của pruning được ghi trong README.md.
                """),
            ],
        ),
        (
            "03_Cross_Validation_And_Comparison.ipynb",
            [
                ("markdown", """
                # 03 — Cross-validation và so sánh mô hình

                Điểm cross-validation được tính trên development set bằng 5-fold stratified CV. Test cuối được tách trước và chỉ dùng để đánh giá cuối. Tham số được cố định trước: max_depth=6, min_samples_leaf=5, seed=42.

                Macro-F1 cho mỗi lớp trọng số như nhau. Accuracy là tỷ lệ dự đoán đúng; weighted-F1 có trọng số theo số mẫu mỗi lớp. Không chỉnh tham số bằng điểm test.
                """),
                ("code", root_setup),
                ("code", """
                cv_folds = pd.read_csv(ROOT / "outputs/tables/cross_validation_folds.csv")
                cv_summary = pd.read_csv(ROOT / "outputs/tables/cross_validation_summary.csv")
                test_metrics = pd.read_csv(ROOT / "outputs/tables/holdout_test_metrics.csv")
                display(cv_summary.sort_values("macro_f1_mean", ascending=False)[[
                    "model", "accuracy_mean", "macro_precision_mean", "macro_recall_mean", "macro_f1_mean",
                    "macro_f1_std", "weighted_f1_mean", "fit_seconds_mean", "inference_seconds_mean",
                    "fit_predict_seconds_mean"
                ]].round(4))
                display(test_metrics[["model", "fit_rows", "pruning_rows", "fit_seconds", "inference_seconds",
                                      "inference_ms_per_recipe", "accuracy", "macro_precision", "macro_recall",
                                      "macro_f1", "weighted_f1", "n"]].round(6))
                print("Individual fold results (real development rows):")
                display(cv_folds.sort_values(["model", "fold"])[[
                    "fold", "model", "train_rows", "validation_rows", "fit_seconds", "inference_seconds",
                    "fit_predict_seconds", "accuracy", "macro_f1"
                ]].round(6))
                """),
                ("code", """
                from IPython.display import SVG, display
                display(SVG(data=model_comparison_svg(cv_summary, test_metrics, path=None)))
                display(SVG(data=cv_folds_svg(cv_folds, path=None)))
                """),
                ("code", """
                display(pd.read_csv(ROOT / "outputs/tables/holdout_per_class_metrics.csv"))
                matrix = pd.read_csv(ROOT / "outputs/tables/confusion_c4_5_like_gain_ratio.csv", index_col=0)
                display(SVG(data=confusion_matrix_svg(matrix, path=None, title="C4.5-like (gain ratio)")))
                """),
                ("markdown", """
                ### Hạn chế khi so sánh

                Reduced-error pruning cần một phần riêng trong training fold để quyết định có thay subtree bằng lá hay không. Vì vậy biến thể đã prune có ít hàng growth hơn và số hàng pruning được ghi rõ trong CSV. C4.5 nguyên bản dùng pessimistic error pruning, không phải cơ chế validation này.
                """),
            ],
        ),
        (
            "04_C45_Live_Demo.ipynb",
            [
                ("markdown", """
                # 04 — Demo dự đoán và giải thích một món thật

                Notebook dùng một dòng Food.com nằm trong test cuối. Tên món và nhãn gốc chỉ xuất hiện để đối chiếu; thuật toán chỉ nhận 12 feature dinh dưỡng, thời gian và khẩu phần.

                Phần what-if thay đổi một thuộc tính trên bản sao của dòng test. Đó là kịch bản giả định để minh họa độ nhạy của cây, không được ghi vào dữ liệu hoặc báo cáo như một quan sát thật.
                """),
                ("code", root_setup),
                ("code", """
                import pickle
                from src.data import FEATURES

                with (ROOT / "outputs/models/c45_like_unpruned.pkl").open("rb") as f:
                    model = pickle.load(f)
                demo = pd.read_csv(ROOT / "outputs/tables/heldout_demo_recipe.csv").iloc[0]
                X_demo = pd.DataFrame([{feature: float(demo[feature]) for feature in FEATURES}])
                result = model.explain(X_demo.iloc[0].to_dict())
                print("Recipe ID:", demo["RecipeId"])
                print("Name:", demo["Name"])
                print("Food.com category:", demo["RecipeCategory"])
                print("Actual research label:", demo["Class"])
                print("Model prediction:", result["prediction"])
                print("Correct on this held-out example:", result["prediction"] == demo["Class"])
                """),
                ("code", """
                display(pd.DataFrame(result["path"]))
                print("Plain-language explanation:")
                print(result["plain_language"])
                print("Leaf training counts:", result["leaf_class_counts"])
                print("Leaf probabilities:", result["probabilities"])
                """),
                ("markdown", """
                **Lời giải thích không kỹ thuật:** “Mô hình so sánh các giá trị dinh dưỡng, thời gian và số khẩu phần với ngưỡng đã học. Mỗi phép so sánh đưa món sang một nhánh. Nhãn cuối là lớp phổ biến nhất trong các công thức huấn luyện giống nhánh đó. Đây là cách mô tả category Food.com, không phải đánh giá món ăn ngon hay dở.”
                """),
                ("code", """
                scenario = X_demo.copy()
                scenario["Calories"] = scenario["Calories"] * 1.20
                print("What-if only: Calories tăng 20%")
                print("Original prediction:", result["prediction"])
                print("What-if prediction:", model.predict(scenario)[0])
                """),
                ("code", """
                with (ROOT / "outputs/models/c45_like_pruned.pkl").open("rb") as f:
                    pruned_model = pickle.load(f)
                print("Unpruned tree:", model.stats())
                print("Reduced-error pruned tree:", pruned_model.stats())
                print("Compare predictions:", model.predict(X_demo)[0], "vs", pruned_model.predict(X_demo)[0])
                """),
                ("markdown", """
                Nhãn trong dữ liệu là category do Food.com gán. Dự đoán đúng một món không chứng minh hệ thống sẽ phân loại đúng mọi món; hãy trình bày kèm cross-validation, holdout metrics và giới hạn nhãn.
                """),
            ],
        ),
    ]

    specs.append((
        "00_Full_Project_Demo.ipynb",
        [
            ("markdown", """
            # 00 — Demo toàn bộ đồ án trên Food.com thật

            Notebook này là lối review chính: mỗi phần định nghĩa một hàm nhỏ, gọi hàm ngay ở ô kế tiếp và lưu bảng, số đo, hình vẽ thành output trong notebook. Dữ liệu đều đọc từ `recipes.csv` và artifact của lần chạy project; các bước không tạo kết quả minh họa giả.

            Bấm **Run All** để xem đủ sáu bước tiền xử lý, công thức Gain Ratio, dự đoán món thật, confusion matrix, ROC-AUC và so sánh trước/sau cắt tỉa. Chạy `run.py` sẽ tạo lại bảng/hình và thực thi notebook để lưu output.
            """),
            ("code", root_setup),
            ("markdown", "## A. Dữ liệu thật và sáu bước tiền xử lý"),
            ("code", """
            import json
            import numpy as np
            import pickle
            from IPython.display import SVG, display
            from src.data import CLASS_ORDER, FEATURES
            from src.experiment import MODEL_NAMES, binary_roc_curve, classification_metrics, multiclass_roc_auc

            audit = pd.read_csv(ROOT / "outputs/tables/preprocessing_audit.csv")
            stage_examples = pd.read_csv(ROOT / "outputs/tables/preprocessing_stage_examples.csv")
            sample = pd.read_csv(ROOT / "data/processed/food_model_sample.csv")
            display(audit[["step", "name", "rows_before", "rows_after", "rows_removed"]])
            raw_rows = json.loads((ROOT / "outputs/run_metadata.json").read_text(encoding="utf-8"))["raw_rows"]
            print(f"CSV gốc: {raw_rows:,} dòng; mẫu mô hình: {len(sample):,} dòng.")

            def show_preprocessing_step(step_number):
                row = audit.loc[audit["step"].eq(step_number)].iloc[0]
                print(f"Bước {step_number}: {row['name']}")
                print(f"{int(row['rows_before']):,} → {int(row['rows_after']):,} dòng; loại {int(row['rows_removed']):,}.")
                print(row["detail"])
                display(stage_examples.loc[stage_examples["step"].eq(step_number)].drop(columns=["step", "stage_name"]).reset_index(drop=True))
            """),
            ("code", "show_preprocessing_step(1)"),
            ("code", "show_preprocessing_step(2)"),
            ("code", "show_preprocessing_step(3)"),
            ("code", "show_preprocessing_step(4)"),
            ("code", "show_preprocessing_step(5)"),
            ("code", "show_preprocessing_step(6)"),
            ("markdown", "## B. Từ entropy đến Gain Ratio trên development thật"),
            ("code", """
            heldout = pd.read_csv(ROOT / "outputs/tables/heldout_predictions.csv")
            test_ids = set(heldout["RecipeId"])
            development = sample.loc[~sample["RecipeId"].isin(test_ids)].reset_index(drop=True)
            X_dev = development[FEATURES].astype(float)
            y_dev = development["Class"].astype(str).to_numpy()
            from src.c45 import C45LikeTree, entropy

            def demo_gain_ratio_on_real_training_data():
                tree = C45LikeTree(criterion="gain_ratio", max_depth=6, min_samples_leaf=5, random_state=20003).fit(X_dev, y_dev)
                root = tree.root
                left = X_dev[root.feature] <= root.threshold
                n_left, n_right, n = int(left.sum()), int((~left).sum()), len(y_dev)
                h_parent = entropy(y_dev)
                h_left = entropy(y_dev[left.to_numpy()])
                h_right = entropy(y_dev[~left.to_numpy()])
                weighted_h = n_left/n*h_left + n_right/n*h_right
                gain = h_parent - weighted_h
                split_info = -(n_left/n*np.log2(n_left/n) + n_right/n*np.log2(n_right/n))
                return tree, pd.Series({
                    "training rows": n, "root feature": root.feature, "threshold": root.threshold,
                    "H(parent)": h_parent, "weighted H(children)": weighted_h,
                    "Information Gain": gain, "Split Information": split_info,
                    "Gain Ratio": gain / split_info if split_info else 0.0,
                })
            """),
            ("code", "formula_tree, formula_result = demo_gain_ratio_on_real_training_data()\nprint('Kết quả hàm demo_gain_ratio_on_real_training_data():')\ndisplay(formula_result.to_frame('Giá trị'))"),
            ("markdown", "## C. Gọi lại metric trên dự đoán test đã lưu"),
            ("code", """
            def evaluate_saved_holdout_predictions():
                rows = []
                for model_name in MODEL_NAMES:
                    score, _, _ = classification_metrics(
                        heldout["Class"].astype(str),
                        heldout[f"pred::{model_name}"].astype(str),
                        CLASS_ORDER,
                    )
                    rows.append({"model": model_name, **score})
                return pd.DataFrame(rows)
            """),
            ("code", "holdout_metrics = evaluate_saved_holdout_predictions()\ndisplay(holdout_metrics[['model','accuracy','macro_precision','macro_recall','macro_f1','n']].round(4))"),
            ("markdown", "### Confusion matrix — lớp thật theo hàng, lớp dự đoán theo cột"),
            ("code", """
            selected_model = "C4.5-like (gain ratio)"

            def confusion_matrix_for_c45_holdout():
                _, matrix, per_class = classification_metrics(
                    heldout["Class"].astype(str),
                    heldout[f"pred::{selected_model}"].astype(str),
                    CLASS_ORDER,
                )
                return matrix, per_class
            """),
            ("code", "c45_confusion, c45_class_metrics = confusion_matrix_for_c45_holdout()\ndisplay(c45_confusion)\ndisplay(c45_class_metrics)\ndisplay(SVG(filename=str(ROOT / 'outputs/figures/confusion_c4_5_like_gain_ratio.svg')))"),
            ("markdown", "## D. ROC-AUC One-vs-Rest từ điểm số của các lá"),
            ("code", """
            c45_score_matrix = np.column_stack([
                heldout[f"score::{selected_model}::{label}"].to_numpy(dtype=float)
                for label in CLASS_ORDER
            ])

            def calculate_c45_multiclass_roc_auc():
                return multiclass_roc_auc(
                    heldout["Class"].astype(str).to_numpy(), c45_score_matrix,
                    CLASS_ORDER, model=selected_model,
                )
            """),
            ("code", "c45_auc_summary, c45_auc_by_class, c45_roc_points = calculate_c45_multiclass_roc_auc()\nprint('Macro/weighted ROC-AUC:', c45_auc_summary)\ndisplay(c45_auc_by_class)\ndisplay(SVG(filename=str(ROOT / 'outputs/figures/roc_c4_5_like_gain_ratio.svg')))\ndisplay(SVG(filename=str(ROOT / 'outputs/figures/roc_auc_comparison.svg')))"),
            ("code", "cv_auc_summary = pd.read_csv(ROOT / 'outputs/tables/cross_validation_summary.csv')\ndisplay(cv_auc_summary[['model','macro_f1_mean','macro_roc_auc_ovr_mean','macro_roc_auc_ovr_std','fit_seconds_mean','inference_seconds_mean']].round(4))"),
            ("code", """
            beverage_roc, beverage_auc = binary_roc_curve(
                heldout["Class"].astype(str).to_numpy(), c45_score_matrix[:, CLASS_ORDER.index("Beverage")], "Beverage"
            )
            print(f"Beverage one-vs-rest AUC from trapezoids: {beverage_auc:.4f}")
            print("Every ROC threshold and strip area (ties grouped together):")
            display(beverage_roc[["threshold", "tp", "fp", "tpr", "fpr", "previous_tpr", "previous_fpr", "strip_width", "strip_area"]].round(6))
            print(f"Check: sum of 20 trapezoid areas = {beverage_roc['strip_area'].sum():.6f}")
            """),
            ("markdown", "## E. Giải thích một món test thật và so sánh cắt tỉa"),
            ("code", """
            with (ROOT / "outputs/models/c45_like_unpruned.pkl").open("rb") as f:
                c45_model = pickle.load(f)
            demo = pd.read_csv(ROOT / "outputs/tables/heldout_demo_recipe.csv").iloc[0]
            X_demo = pd.DataFrame([{feature: float(demo[feature]) for feature in FEATURES}])

            def explain_real_heldout_recipe():
                return c45_model.explain(X_demo.iloc[0].to_dict())
            """),
            ("code", "recipe_explanation = explain_real_heldout_recipe()\nprint('Recipe:', demo['RecipeId'], demo['Name'])\nprint('Nhãn thật / dự đoán:', demo['Class'], '/', recipe_explanation['prediction'])\ndisplay(pd.DataFrame(recipe_explanation['path']))\nprint('Leaf counts:', recipe_explanation['leaf_class_counts'])\nprint('Leaf scores:', recipe_explanation['probabilities'])"),
            ("code", """
            with (ROOT / "outputs/models/c45_like_pruned.pkl").open("rb") as f:
                pruned_model = pickle.load(f)

            def compare_pruned_and_unpruned_trees():
                metrics = pd.read_csv(ROOT / "outputs/tables/holdout_test_metrics.csv")
                compare = metrics.loc[metrics["model"].isin([
                    "C4.5-like (gain ratio)", "C4.5-like + reduced-error pruning"
                ]), ["model", "fit_rows", "pruning_rows", "accuracy", "macro_f1", "macro_roc_auc_ovr"]]
                trees = pd.DataFrame([
                    {"tree": "Before pruning", **pruned_model.pruning_stats_["before"]},
                    {"tree": "After reduced-error pruning", **pruned_model.pruning_stats_["after"]},
                ])
                return trees, compare
            """),
            ("code", "tree_sizes, pruning_scores = compare_pruned_and_unpruned_trees()\ndisplay(tree_sizes)\ndisplay(pruning_scores.round(4))\ndisplay(SVG(filename=str(ROOT / 'outputs/figures/c45_like_tree.svg')))\ndisplay(SVG(filename=str(ROOT / 'outputs/figures/c45_like_pruned_tree.svg')))"),
            ("markdown", """
            ### Giới hạn cần trình bày

            Điểm ở lá là tỷ lệ lớp trong dữ liệu growth, chưa hiệu chuẩn thành xác suất. Bản cắt tỉa là Reduced-Error Pruning với tập riêng; C4.5 gốc dùng pessimistic-error pruning và subtree raising. Notebook đọc kết quả đo trên dữ liệu Food.com; không suy ra kết luận từ ví dụ giả định.
            """),
        ],
    ))

    for filename, definitions in specs:
        if filename == "01_Data_Preprocessing.ipynb":
            definitions.extend([
                ("markdown", """
                ### Theo dõi một công thức Food.com thật qua các bước

                Đọc trực tiếp RecipeId 153963 từ CSV gốc và lần theo các artifact đã tạo. Đây là một quan sát thật; không tạo hay sửa dữ liệu cho ví dụ.
                """),
                ("code", """
                import csv
                recipe_id = "153963"
                with (ROOT / "data/raw/recipes.csv").open(encoding="utf-8-sig", newline="") as f:
                    raw_recipe = next(row for row in csv.DictReader(f) if row["RecipeId"] == recipe_id)
                audit = pd.read_csv(ROOT / "outputs/tables/preprocessing_audit.csv")
                clean = pd.read_csv(ROOT / "data/processed/food_cleaned.csv")
                sample = pd.read_csv(ROOT / "data/processed/food_model_sample.csv")
                clean_recipe = clean.loc[clean["RecipeId"].astype(str).eq(recipe_id)].iloc[0]
                sample_recipe = sample.loc[sample["RecipeId"].astype(str).eq(recipe_id)]
                mapping = {"Beverages": "Beverage", "Dessert": "Dessert", "Lunch/Snacks": "Lunch/Snacks", "One Dish Meal": "Main Dish"}
                print("Dữ liệu gốc:", {key: raw_recipe.get(key) for key in ["RecipeId", "Name", "RecipeCategory", "PrepTime", "CookTime", "Calories", "RecipeServings"]})
                print("Sau parse:", clean_recipe[["PrepMinutes", "CookMinutes", "Calories", "RecipeServings"]].to_dict())
                print("Nhãn sau ánh xạ:", mapping[raw_recipe["RecipeCategory"]])
                print("Còn trong cohort sạch:", not clean_recipe.empty, "| được lấy vào mẫu:", not sample_recipe.empty)
                display(audit[["step", "name", "rows_before", "rows_after", "rows_removed"]])
                """),
            ])
        elif filename == "03_Cross_Validation_And_Comparison.ipynb":
            definitions.extend([
                ("markdown", """
                ### ROC-AUC đa lớp (One-vs-Rest)

                Mỗi lần xem một lớp là dương và ba lớp còn lại là âm. Dùng tỷ lệ nhãn trong lá (`predict_proba`) làm điểm liên tục; gom các điểm trùng ngưỡng rồi tính TPR=TP/(TP+FN), FPR=FP/(FP+TN). AUC là tổng hình thang giữa các điểm ROC; Macro-AUC là trung bình đều của bốn lớp. Các điểm đến từ holdout chưa dùng để fit. Điểm lá chưa được hiệu chuẩn xác suất.

                Phần giải thích ma trận nhầm lẫn/Precision/Recall và cây/Entropy/Information Gain đối chiếu slide Day 2 (slides 31–34) và Day 3 (slides 17–23) của học phần; phương pháp ROC tham khảo Fawcett (2006), DOI 10.1016/j.patrec.2005.10.010.
                """),
                ("code", """
                cv_auc = pd.read_csv(ROOT / "outputs/tables/cross_validation_summary.csv")
                test_auc = pd.read_csv(ROOT / "outputs/tables/holdout_test_metrics.csv")
                per_class_auc = pd.read_csv(ROOT / "outputs/tables/holdout_roc_auc_per_class.csv")
                display(cv_auc[["model", "macro_roc_auc_ovr_mean", "macro_roc_auc_ovr_std", "weighted_roc_auc_ovr_mean"]].round(4))
                display(test_auc[["model", "macro_roc_auc_ovr", "weighted_roc_auc_ovr"]].round(4))
                display(per_class_auc.loc[per_class_auc["model"].eq("C4.5-like (gain ratio)")].round(4))
                curves = pd.read_csv(ROOT / "outputs/tables/holdout_roc_curves.csv")
                display(SVG(data=roc_curve_svg(curves, per_class_auc, path=None)))
                display(SVG(data=roc_auc_comparison_svg(cv_auc, test_auc, path=None)))
                """),
                ("markdown", """
                ### Cắt tỉa cây: so sánh trước và sau

                Reduced-Error Pruning giữ riêng một phần dữ liệu trong train fold để quyết định có thay một subtree bằng lá majority hay không. Chỉ chấp nhận thay thế khi lỗi pruning không tăng. Test cuối không tham gia quyết định. Đây là cách cắt tỉa minh họa, khác cơ chế pessimistic-error pruning và subtree raising của C4.5 nguyên bản.
                """),
                ("code", """
                import pickle
                with (ROOT / "outputs/models/c45_like_pruned.pkl").open("rb") as f:
                    pruned = pickle.load(f)
                pruning_info = pruned.pruning_stats_
                print("Tập pruning:", pruning_info["pruning_rows"], "mẫu")
                display(pd.DataFrame([
                    {"trạng thái": "Trước cắt", **pruning_info["before"]},
                    {"trạng thái": "Sau cắt", **pruning_info["after"]},
                ]))
                pruned_metrics = pd.read_csv(ROOT / "outputs/tables/holdout_test_metrics.csv")
                display(pruned_metrics.loc[pruned_metrics["model"].isin([
                    "C4.5-like (gain ratio)", "C4.5-like + reduced-error pruning"
                ]), ["model", "fit_rows", "pruning_rows", "accuracy", "macro_f1", "macro_roc_auc_ovr"]].round(4))
                display(SVG(data=tree_svg(pruned, path=None, title="C4.5-like sau REP")))
                """),
            ])

    paths = []
    for filename, definitions in specs:
        if filename in {"00_Full_Project_Demo.ipynb", "02_C45_Formula_And_Tree.ipynb",
                        "03_Cross_Validation_And_Comparison.ipynb", "04_C45_Live_Demo.ipynb"}:
            definitions = [("markdown", "**Cập nhật:** [Notebook 00](00_Full_Project_Demo.ipynb) có toàn bộ code hiện tại; [notebook 06](06_Pruning_Methods_Study.ipynb) so sánh REP, PEP, EBP, CCP, MEP với cây chưa hậu cắt tỉa và tiền cắt tỉa. Các bảng/cây C4.5-like dưới đây thuộc thí nghiệm trước. Giao diện ở cuối 00/04 tự nạp mô hình được chọn trong nghiên cứu mới; mở bằng HTML/trình duyệt."), *definitions]
        if filename in {"00_Full_Project_Demo.ipynb", "04_C45_Live_Demo.ipynb"}:
            definitions = [*definitions, *interactive_demo_cells()]
        definitions = extra_tree_demo(root, filename, definitions)
        base = Path(filename).stem.replace("_", "-").lower()
        cells = [_cell(kind, source, f"nb-{base}-{i}") for i, (kind, source) in enumerate(definitions)]
        notebook = {
            "cells": cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        path = notebooks / filename
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
        paths.append(path)
    from make_validation_notebook import build_validation_notebook
    paths.append(build_validation_notebook(root))
    from make_current_notebooks import build_current_notebooks
    current = build_current_notebooks(root)
    replacements = {path.name: path for path in current}
    paths = [replacements.pop(path.name, path) for path in paths]
    paths.extend(replacements.values())
    return paths


if __name__ == "__main__":
    print("\n".join(str(path) for path in build_notebooks(Path(__file__).resolve().parent)))
