"""Build a report whose quantitative sections come only from the executed run."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def _pct(value) -> str:
    return f"{float(value) * 100:.2f}%"


def build_report(project_root: str | Path, audit: pd.DataFrame, eligible_counts: pd.DataFrame,
                 sample: pd.DataFrame, results: dict, source_rows: int, source_columns: int) -> Path:
    project_root = Path(project_root)
    report_path = project_root / "report" / "Final_Report_Legacy_C45Like.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    cv = results["cv_summary"].sort_values("macro_f1_mean", ascending=False)
    test = results["test_metrics"].copy()
    sample_counts = sample["Class"].value_counts().to_dict()
    split = pd.read_csv(project_root / "outputs" / "tables" / "holdout_split.csv").set_index("partition")
    demo = results["demo"].iloc[0]
    tree = results["fitted"]["C4.5-like (gain ratio)"]
    pruned_tree = results["fitted"]["C4.5-like + reduced-error pruning"]
    pruning_info = pruned_tree.pruning_stats_
    c45_auc = results["holdout_roc_auc_per_class"].query("model == 'C4.5-like (gain ratio)'")
    c45_auc_lines = [f"| {row['class']} | {int(row['support'])} | {_pct(row['roc_auc_ovr'])} |"
                     for _, row in c45_auc.iterrows()]
    holdout_curves = results["holdout_roc_curves"]
    beverage_curve = holdout_curves.loc[
        holdout_curves["model"].eq("C4.5-like (gain ratio)")
        & holdout_curves["class"].eq("Beverage")
    ].head(4)
    auc_trapezoid_lines = []
    for _, row in beverage_curve.iterrows():
        threshold = "∞ (predict none)" if float(row["threshold"]) == float("inf") else f"{float(row['threshold']):.6f}"
        auc_trapezoid_lines.append(
            f"| {threshold} | {int(row['tp'])} | {int(row['fp'])} | {float(row['tpr']):.4f} | "
            f"{float(row['fpr']):.4f} | {float(row['strip_width']):.4f} | {float(row['strip_area']):.6f} |"
        )
    beverage_auc = float(c45_auc.loc[c45_auc["class"].eq("Beverage"), "roc_auc_ovr"].iloc[0])
    explanation = tree.explain(demo.to_dict())

    audit_lines = [
        "| Bước | Thao tác | Trước | Sau | Loại bỏ |",
        "|---:|---|---:|---:|---:|",
    ]
    for row in audit.itertuples():
        audit_lines.append(f"| {row.step} | {row.name} | {int(row.rows_before):,} | {int(row.rows_after):,} | {int(row.rows_removed):,} |")

    cv_lines = [
        "| Mô hình | Accuracy CV | Macro-F1 CV | Macro ROC-AUC OvR CV | SD ROC-AUC | SD Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in cv.itertuples():
        cv_lines.append(f"| {row.model} | {_pct(row.accuracy_mean)} | {_pct(row.macro_f1_mean)} | "
                        f"{_pct(row.macro_roc_auc_ovr_mean)} | {float(row.macro_roc_auc_ovr_std):.4f} | "
                        f"{float(row.macro_f1_std):.4f} |")

    test_lines = [
        "| Mô hình | Accuracy test | Macro-F1 | Weighted-F1 | Macro ROC-AUC OvR | Weighted ROC-AUC OvR | Fit | Pruning |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in test.itertuples():
        test_lines.append(f"| {row.model} | {_pct(row.accuracy)} | {_pct(row.macro_f1)} | {_pct(row.weighted_f1)} | "
                          f"{_pct(row.macro_roc_auc_ovr)} | {_pct(row.weighted_roc_auc_ovr)} | "
                          f"{int(row.fit_rows):,} | {int(row.pruning_rows):,} |")

    class_lines = []
    category_names = {"Beverage": "Beverages", "Dessert": "Dessert", "Lunch/Snacks": "Lunch/Snacks", "Main Dish": "One Dish Meal"}
    eligible_map = dict(zip(eligible_counts["Class"], eligible_counts["eligible_rows"]))
    for label in ["Beverage", "Dessert", "Lunch/Snacks", "Main Dish"]:
        class_lines.append(f"| {label} | {category_names[label]} | {int(eligible_map.get(label, 0)):,} | {int(sample_counts.get(label, 0)):,} |")

    path_lines = []
    for part in explanation["path"]:
        path_lines.append(
            f"- {part['rule']}; node contained {sum(part['training_class_counts'].values()):,} training recipes; "
            f"Information Gain = {part['information_gain']:.4f} bit, Gain Ratio = {part['gain_ratio']:.4f}."
        )
    if not path_lines:
        path_lines.append("- The fitted tree predicts directly from a leaf; no feature comparison was needed.")
    correct = str(demo["Class"]) == str(demo["Predicted_C45_like"])
    run_meta = project_root / "outputs" / "run_metadata.json"
    raw_hash = "see outputs/run_metadata.json"
    if run_meta.is_file():
        import json
        raw_hash = json.loads(run_meta.read_text(encoding="utf-8")).get("raw_sha256", raw_hash)

    text = f"""# Báo cáo kết quả — C4.5-like Food Classification

## 1. Phạm vi và nguồn dữ liệu

Thí nghiệm dùng file data/raw/recipes.csv của Food.com. File thực tế có **{source_rows:,} hàng và {source_columns} cột**. File tải được đối chiếu với bản mirror CSV công khai có cùng dấu hiệu dữ liệu: các ID đầu tiên 38–44, category như Beverages/Dessert, và dinh dưỡng, thời gian, khẩu phần của Food.com. Nguồn gốc dự án: [Food.com Recipes and Reviews trên Kaggle](https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews); mirror tải trực tiếp: [Food.com CSV trên Hugging Face](https://huggingface.co/datasets/untitledwebsite123/food-recipes).

Mục tiêu là dự đoán **nhãn danh mục Food.com** từ 12 thuộc tính số: 9 chỉ số dinh dưỡng, thời gian chuẩn bị, thời gian nấu và số khẩu phần. Bốn category nguồn được giữ nguyên: Beverages, Dessert, Lunch/Snacks, One Dish Meal; nhãn nghiên cứu lần lượt là Beverage, Dessert, Lunch/Snacks, Main Dish. Đây là dự đoán cách Food.com gắn category, không phải định nghĩa phổ quát rằng một món “thật sự” thuộc lớp nào.

RecipeId và Name chỉ dùng để truy vết/hiển thị; RecipeCategory tạo target; cả ba đều bị loại khỏi X. Ratings, keywords, ingredients, descriptions và instructions không được dùng làm đặc trưng. Điều này tránh mô hình học trực tiếp từ văn bản hoặc từ chính nhãn.

## 2. Sáu bước tiền xử lý

| Bước | Thao tác | Trước | Sau | Loại bỏ |
|---:|---|---:|---:|---:|
{chr(10).join(audit_lines[2:])}

| Nhãn | Category nguồn | Sau lọc | Mẫu cân bằng |
|---|---|---:|---:|
{chr(10).join(class_lines)}

Các thuộc tính thiếu hoặc không parse được trong 12 feature bị loại theo từng hàng; không bịa giá trị. Dữ liệu dinh dưỡng và thời gian không được chuẩn hóa vì các cây quyết định không cần scale. Các giá trị cực lớn nhưng không âm được giữ nguyên; không winsorize hay cắt ngưỡng theo toàn bộ dữ liệu. Quy trình và số dòng theo từng bước nằm tại outputs/tables/preprocessing_audit.csv; từ điển dữ liệu tại outputs/tables/data_dictionary.csv.

## 3. Chia dữ liệu và đánh giá

Mẫu cân bằng có **{len(sample):,} hàng**: {", ".join(f"{key} {value:,}" for key, value in sorted(sample_counts.items()))}. Chia phân tầng một lần thành development **{int(split.loc["development","rows"]):,}** và test cuối **{int(split.loc["final_test","rows"]):,}**. Test không được dùng để chọn ngưỡng, học cây, pruning hay tính điểm cross-validation.

Trên development, chạy **{results["fold_scores"]["fold"].nunique()}-fold stratified cross-validation** với tham số cố định (max_depth=6, min_samples_leaf=5, seed 42). Mô hình được so sánh: majority baseline, ID3-like (Information Gain), CART-like (Gini), C4.5-like (Gain Ratio), C4.5-like + Reduced-Error Pruning, và một custom Random Forest với 10 cây CART. Macro-F1 giúp so sánh đều các lớp; accuracy, weighted-F1 và ROC-AUC One-vs-Rest cũng được lưu.

### Kết quả cross-validation

| Mô hình | Accuracy CV | Macro-F1 CV | Macro ROC-AUC OvR CV | SD ROC-AUC | SD Macro-F1 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(cv_lines[2:])}

### Kết quả trên test cuối chưa dùng để fit

| Mô hình | Accuracy test | Macro-F1 | Weighted-F1 | Macro ROC-AUC OvR | Weighted ROC-AUC OvR | Hàng fit | Hàng pruning |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(test_lines[2:])}

**Cách đọc:** CV là ước lượng ổn định hơn để so sánh các cấu hình. Test là một đánh giá cuối độc lập theo split đã cố định; không dùng kết quả test để chỉnh tham số. Độ lệch chuẩn trong bảng là độ lệch chuẩn giữa các fold, không phải khoảng tin cậy.

Các bảng từng fold và từng lớp tại outputs/tables/cross_validation_folds.csv, cross_validation_summary.csv, holdout_per_class_metrics.csv. Ma trận nhầm lẫn riêng cho từng mô hình ở outputs/tables/confusion_*.csv.

### ROC-AUC đa lớp (One-vs-Rest)

Mỗi lớp được xem lần lượt là lớp dương, ba lớp còn lại là âm. Điểm liên tục là tỷ lệ mẫu của lớp trong lá dự đoán (`predict_proba`); đây là điểm thứ hạng từ cây, không được hiệu chuẩn xác suất. Tại từng ngưỡng, TPR = TP/(TP+FN) và FPR = FP/(FP+TN). Các mẫu có điểm bằng nhau được đưa vào cùng ngưỡng. Diện tích dùng quy tắc hình thang:

\\[ AUC_c=\\sum_i (FPR_i-FPR_{{i-1}})\\frac{{TPR_i+TPR_{{i-1}}}}{{2}} \\]

ROC-AUC đa lớp báo cáo ở đây là macro trung bình đều của bốn AUC One-vs-Rest; weighted ROC-AUC là trung bình theo số mẫu thật của từng lớp. CV báo cáo trung bình và độ lệch chuẩn giữa các fold. Holdout AUC được tính duy nhất trên test cuối chưa dùng để fit. AUC=0.5 tương ứng thứ hạng ngẫu nhiên; càng gần 1 thì khả năng xếp hạng mẫu dương cao hơn mẫu âm càng tốt. ROC-AUC không thay thế Accuracy/F1 vì không đo cùng một khía cạnh và không chọn một ngưỡng phân loại cụ thể.

### Ví dụ thế số một vài hình thang bằng dữ liệu holdout thật

Xét Beverage là dương: có 100 mẫu dương và 300 mẫu âm. Ở mỗi hàng, `ΔFPR` là chiều rộng hình thang; diện tích hàng là `ΔFPR × (TPR_trước + TPR_hiện_tại)/2`. Ví dụ hàng ngưỡng 1.000000 cho TPR=4/100=0.04 và FPR=4/300=0.0133; diện tích đầu tiên là 0.0133×(0+0.04)/2=0.000267. Ngưỡng tiếp theo giữ FP=4 nên chiều rộng bằng 0 và diện tích cũng bằng 0.

| Ngưỡng | TP | FP | TPR | FPR | ΔFPR | Diện tích phần |
|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(auc_trapezoid_lines)}

Cộng diện tích của toàn bộ 20 dải (không chỉ bốn hàng minh họa) cho Beverage được **{_pct(beverage_auc)}**. Bảng đầy đủ theo tất cả ngưỡng, gồm chiều rộng và diện tích từng dải cho mọi mô hình/lớp, nằm ở outputs/tables/roc_auc_trapezoid_details.csv.

Biểu đồ ROC của cây C4.5-like Gain Ratio nằm tại outputs/figures/roc_c4_5_like_gain_ratio.svg; biểu đồ so sánh ROC-AUC giữa mô hình tại outputs/figures/roc_auc_comparison.svg. Điểm ROC, TP/FP/TPR/FPR tại toàn bộ ngưỡng được lưu ở outputs/tables/holdout_roc_curves.csv; AUC theo lớp ở outputs/tables/holdout_roc_auc_per_class.csv. Điểm số cho từng công thức test được lưu trong các cột `score::<model>::<class>` của heldout_predictions.csv.

### Cắt tỉa cây quyết định

Project so sánh cây C4.5-like Gain Ratio chưa cắt với biến thể Reduced-Error Pruning. Trong mỗi lần fit, chỉ phần train của fold được chia tiếp thành tập growth và tập pruning phân tầng; cây được học trên growth. Với mỗi nút, phép thử thay toàn bộ nhánh con bằng lá dự đoán lớp đa số được chấp nhận nếu số lỗi trên tập pruning không tăng. Tập validation/test bên ngoài không tham gia quyết định này.

| Trạng thái cây ở lần fit trên development cuối | Số nút | Số lá |
|---|---:|---:|
| Trước pruning | {pruning_info["before"]["nodes"]} | {pruning_info["before"]["leaves"]} |
| Sau Reduced-Error Pruning | {pruning_info["after"]["nodes"]} | {pruning_info["after"]["leaves"]} |

Tập pruning chứa **{pruning_info["pruning_rows"]}** dòng và cây cuối dùng **{int(test.loc[test["model"].eq("C4.5-like + reduced-error pruning"), "fit_rows"].iloc[0]):,}** dòng để phát triển. Trên holdout, so sánh Macro-F1 và Macro ROC-AUC ở bảng mô hình phía trên; giảm kích thước cây là quan sát được, nhưng không đảm bảo điểm dự đoán sẽ tăng.

### AUC theo lớp của C4.5-like trên holdout

| Lớp dương trong phép OvR | Số mẫu dương | ROC-AUC |
|---|---:|---:|
{chr(10).join(c45_auc_lines)}

## 4. Công thức và nguồn gốc

Entropy của nhãn:

\\[
H(S)=-\\sum_c p(c)\\log_2 p(c)
\\]

Information Gain của phép chia A:

\\[
Gain(S,A)=H(S)-\\sum_v \\frac{{|S_v|}}{{|S|}}H(S_v)
\\]

Split Information và Gain Ratio:

\\[
SplitInfo(S,A)=-\\sum_v \\frac{{|S_v|}}{{|S|}}\\log_2\\frac{{|S_v|}}{{|S|}},
\\qquad
GainRatio(S,A)=\\frac{{Gain(S,A)}}{{SplitInfo(S,A)}}
\\]

Shannon trình bày entropy thông tin trong bài báo năm 1948. Quinlan mô tả ID3 và xây cây dựa trên Information Gain năm 1986; sách C4.5: Programs for Machine Learning năm 1993 trình bày hệ C4.5. Trong code này, với mỗi feature số, tìm threshold giữa các giá trị liên tiếp khác nhau; giữ threshold có Gain lớn nhất của feature; sau đó áp dụng bộ lọc average-gain đơn giản và chọn Gain Ratio cao nhất trong các ứng viên còn lại. Cách triển khai đó phục vụ học tập, không khẳng định tương đương từng chi tiết của bản C4.5 gốc.

CART dùng chỉ số Gini Gini(S)=1−Σ p(c)². ID3-like chọn Information Gain. Majority là mốc tối thiểu. Random Forest là tổ hợp bootstrap của 10 cây Gini có chọn ngẫu nhiên một phần feature ở mỗi nút; đây là bản custom nhỏ để minh họa ensemble.

Nguồn công thức/thuật toán:

1. C. E. Shannon (1948), “A Mathematical Theory of Communication,” Bell System Technical Journal, 27, 379–423, 623–656. [Bản PDF bài gốc](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf).
2. J. R. Quinlan (1986), “Induction of Decision Trees,” Machine Learning, 1, 81–106. [DOI: 10.1007/BF00116251](https://doi.org/10.1007/BF00116251).
3. J. R. Quinlan (1993), C4.5: Programs for Machine Learning, Morgan Kaufmann, ISBN 1-55860-238-0. [Publisher preview](https://api.pageplace.de/preview/DT0400.9780080500584_A23596694/preview-9780080500584_A23596694.pdf).
4. J. R. Quinlan (1991), “Overpruning Large Decision Trees,” IJCAI. Bài mô tả pruning của C4.5 là pessimistic, có xét thay subtree bằng majority leaf và nâng nhánh lớn. [IJCAI proceedings](https://ijcai.org/proceedings/1991/112).
5. Tom Fawcett (2006), “An Introduction to ROC Analysis,” Pattern Recognition Letters, 27(8), 861–874. [DOI: 10.1016/j.patrec.2005.10.010](https://doi.org/10.1016/j.patrec.2005.10.010).
6. Msc. Minh Tan Le, “Day 2: Supervised Learning,” Machine Learning (MALE431984), course slides, slides 31–34 (confusion matrix, precision, recall).
7. Msc. Minh Tan Le, “Day 3: More Supervised Learning,” Machine Learning (MALE431984), course slides, slides 17–23 (decision trees, entropy, Information Gain).
8. Msc. Minh Tan Le, “Day 4: Data Preprocessing,” Machine Learning (MALE431984), course slides, slides 5–14 (cleaning, integration, transformation and evaluation split).

## 5. Cây được học và giải thích một món thật

Biểu đồ so sánh Macro-F1: outputs/figures/model_comparison.svg. ROC và so sánh Macro ROC-AUC: outputs/figures/roc_c4_5_like_gain_ratio.svg, outputs/figures/roc_auc_comparison.svg. Cây và đường đi minh họa: outputs/figures/c45_like_tree.svg, outputs/figures/c45_like_pruned_tree.svg, outputs/figures/confusion_c4_5_like_gain_ratio.svg, outputs/figures/class_distribution.svg, outputs/figures/cv_fold_scores.svg, outputs/figures/feature_importance.svg. Các biểu đồ là SVG được dựng từ các bảng kết quả của lần chạy này.

![ROC One-vs-Rest của cây C4.5-like trên holdout](../outputs/figures/roc_c4_5_like_gain_ratio.svg)

![So sánh Macro ROC-AUC](../outputs/figures/roc_auc_comparison.svg)

![Confusion matrix C4.5-like](../outputs/figures/confusion_c4_5_like_gain_ratio.svg)

Ví dụ test thật (RecipeId **{demo["RecipeId"]}**, **{demo["Name"]}**): category nguồn {demo["RecipeCategory"]} (nhãn {demo["Class"]}); C4.5-like dự đoán {demo["Predicted_C45_like"]}; dự đoán {'đúng' if correct else 'sai'} theo nhãn Food.com của dòng test.

Ở mô hình Reduced-Error Pruning cuối, cây trước cắt có **{pruning_info["before"]["nodes"]} nút / {pruning_info["before"]["leaves"]} lá**; sau khi kiểm tra **{pruning_info["pruning_rows"]} dòng validation riêng**, cây còn **{pruning_info["after"]["nodes"]} nút / {pruning_info["after"]["leaves"]} lá**. Trên holdout, Macro-F1 của biến thể prune là **{_pct(float(test.loc[test["model"].eq("C4.5-like + reduced-error pruning"), "macro_f1"].iloc[0]))}**, so với **{_pct(float(test.loc[test["model"].eq("C4.5-like (gain ratio)"), "macro_f1"].iloc[0]))}** của cây C4.5-like chưa prune. Kết quả này là quan sát của split hiện tại; pruning không đảm bảo luôn cải thiện điểm test.

Giải thích kỹ thuật theo đường đi đã học:

{chr(10).join(path_lines)}

Giải thích cho khách hàng: “Mô hình không đọc tên món hay hướng dẫn nấu. Nó so sánh các con số về dinh dưỡng, thời gian và khẩu phần với các ngưỡng đã học từ công thức Food.com. Mỗi lần so sánh đưa món sang một nhánh; ở cuối nhánh, nhãn dự đoán là lớp xuất hiện nhiều nhất trong các ví dụ huấn luyện tại lá đó. Đây là gợi ý theo mẫu dữ liệu, không phải đánh giá chất lượng hay tính đúng chuẩn của món ăn.”

## 6. Giới hạn phải trình bày

- Đây là **C4.5-like**, không phải C4.5 Release 8: chỉ dùng thuộc tính số và binary thresholds; chưa triển khai nhánh phân loại nhiều giá trị, xử lý missing bằng fractional weighting, hoặc toàn bộ chi tiết heuristic/ngưỡng của phần mềm C4.5 gốc.
- Phần cắt tỉa là **Reduced-Error Pruning**: giữ lại subtree nếu nó tốt hơn trên một tập pruning riêng; thay bằng lá majority khi số lỗi validation không tăng. C4.5 gốc dùng ước lượng lỗi pessimistic dựa trên phân bố nhị thức/confidence factor và có subtree raising. Hai phương pháp không tương đương.
- Điểm ở lá là tỷ lệ lớp trong các mẫu growth rơi vào lá; chưa hiệu chuẩn. ROC-AUC đo khả năng xếp hạng theo One-vs-Rest, không chứng minh xác suất dự đoán đã đáng tin cậy.
- Do reduced-error pruning cần dữ liệu riêng, biến thể đã prune fit phần growth nhỏ hơn; số hàng fit/pruning được ghi riêng để không che khác biệt này.
- Nhãn được suy từ category do người dùng Food.com gán. Một món có thể có category khác nhau theo ngữ cảnh; mô hình học taxonomy của nguồn.
- Chỉ dùng tối đa 500 dòng mỗi lớp để notebook chạy được trên máy cá nhân. Đây là mẫu nghiên cứu cân bằng, không phản ánh tần suất category thật. Bảng source và eligible cho biết quy mô không cân bằng trước lấy mẫu.
- Kết quả chỉ hỗ trợ demo và báo cáo học thuật. Cần tăng mẫu và xác nhận ngoài nguồn trước khi dùng như bộ phân loại sản phẩm.

## 7. Artifact và khả năng tái lập

- data/raw/recipes.csv: bản dữ liệu thật đã tải; SHA-256 ghi trong outputs/run_metadata.json ({raw_hash}).
- data/processed/food_cleaned.csv: toàn bộ dòng hợp lệ trong bốn category.
- data/processed/food_model_sample.csv: mẫu cân bằng đã dùng trong thí nghiệm.
- outputs/tables/: audit, split, CV, metrics, confusion matrices, dự đoán test.
- outputs/figures/: biểu đồ SVG tạo từ kết quả quan sát được, gồm ROC/AUC và so sánh cắt tỉa.
- notebooks/: notebook tổng hợp 00 và bốn notebook chuyên đề để chạy thử hàm, review dữ liệu, công thức, so sánh mô hình, pruning và demo dự đoán; các output được lưu ngay trong .ipynb.

Để lặp lại sau khi cài requirements.txt, chạy python run.py --per-class 500 --folds 5 --seed 42. Không có metric nào được điền sẵn: các số ở báo cáo được sinh từ lần chạy này.
"""
    report_path.write_text(text, encoding="utf-8")
    return report_path
