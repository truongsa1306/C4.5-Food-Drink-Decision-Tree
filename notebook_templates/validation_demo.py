# %% [markdown]
# # 05 — C4.5, chọn cấu hình bằng validation và giải thích macro-F1
# **Nhóm 1:** Nguyễn Văn Trường Sa — 24110317; Thạch Kim Đồng — 24110203; Phạm Nhật Tân — 24110323.
#
# Chạy từng ô bằng Shift+Enter để xem dữ liệu và kết quả.
# Mô hình kết hợp cơ chế xây cây C4.5 Release 8 với **Reduced-Error Pruning (REP)**.
# Vì REP khác Error-Based Pruning của Quinlan, toàn bộ mô hình không được gọi là bản nguyên gốc 100%.
# Cắt theo số lỗi; chưa thay bằng tiêu chí macro-F1 của ví dụ B.
#
# Dữ liệu thực: [Food.com](https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews).
# 2.000 dòng sau pipeline sáu bước được lấy từ `data/processed/food_model_sample.csv`.
# Các ví dụ màu sắc và ví dụ B bên dưới là **dữ liệu minh họa**, không phải kết quả Food.com.
#
# Tham khảo: [Quinlan 1996](https://www.cs.cmu.edu/afs/cs/project/jair/pub/volume4/quinlan96a.pdf),
# [mã C4.5 R8 của Quinlan](https://www.rulequest.com/Personal/c4.5r8.tar.gz),
# [C4.5: xử lý giá trị thiếu, mục 4.3](https://www.odbms.org/wp-content/uploads/2014/07/DecisionTrees.pdf).

# %% setup
from pathlib import Path
import sys, json, inspect
import numpy as np
import pandas as pd
from IPython.display import display, SVG, Code, HTML
ROOT = Path.cwd()
while not (ROOT / "run.py").is_file() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.c45_original import C45Tree
from src.validation_selection import make_partitions, select_configuration, run_validation_selection
from src.experiment import classification_metrics, stratified_kfold_indices
sample = pd.read_csv(ROOT / "data/processed/food_model_sample.csv")
print("Số dòng thật:", len(sample))
display(sample.head())

# %% [markdown]
# ## 1. Các cơ chế xây cây đã bổ sung
# - Thuộc tính số: tìm ngưỡng; chọn ngưỡng bằng Information Gain đã trừ chi phí chọn ngưỡng của R8.
# - Thuộc tính phân loại: phân nhiều nhánh theo giá trị, không coi mã category là số liên tục.
# - Chọn thuộc tính bằng Gain Ratio trong các ứng viên vượt bộ lọc gain trung bình.
# - Giá trị thiếu: tính gain từ phần biết giá trị, điều chỉnh theo tỷ lệ biết; chia trọng số mẫu thiếu sang các nhánh.
# - Dự đoán mẫu thiếu hoặc category mới: tổng hợp điểm từ nhiều nhánh theo trọng số.
# - Giới hạn mẫu tối thiểu động, ngưỡng lấy từ giá trị train và thu gọn nhánh không giảm lỗi train theo R8.
#
# `max_depth=None, min_samples_leaf=2` là cấu hình không giới hạn độ sâu dùng làm ứng viên mặc định.
# Giới hạn độ sâu khi tìm cấu hình là lựa chọn bổ sung của project. Các tuỳ chọn nhóm category thành tập,
# windowing, chuyển cây thành bộ luật tối ưu, pessimistic pruning và subtree raising không được triển khai.
# Mã Python tự viết theo cơ chế tài liệu, chưa xác nhận tương đương từng bit với chương trình C lịch sử.
# Food.com hiện vẫn dùng 12 feature số đã làm sạch; hỗ trợ category/thiếu được kiểm tra bằng fixture minh họa,
# không thêm RecipeCategory vào đầu vào vì trường đó tạo nhãn và sẽ gây rò rỉ dữ liệu.

# %% mechanics-function
def demo_categorical_and_missing():
    """Fixture minh họa: không phải món ăn thật hay phép đánh giá mô hình."""
    X = pd.DataFrame({"mau": ["do", "do", "xanh", "xanh", None]})
    labels = np.array(["A", "A", "B", "B", "A"])
    tree = C45Tree(min_samples_leaf=1).fit(X, labels)
    display(X.assign(nhan=labels))
    display(pd.DataFrame(tree.rules()))
    unknown = pd.DataFrame({"mau": [None, "mau_chua_gap"]})
    display(pd.concat([unknown, pd.DataFrame(tree.predict_proba(unknown), columns=tree.classes_)], axis=1))
    print("Tổng trọng số cha:", tree.root.n_samples,
          "| tổng trọng số các con:", sum(n.n_samples for n in tree.root.children.values()))
    return tree

# %% mechanics-call
toy_tree = demo_categorical_and_missing()

# %% [markdown]
# ## 2. Cross-validation là gì? Khác validation một lần thế nào?
# **Validation một lần:** chia train/validation cố định, thử nhiều cấu hình trên cùng train và so điểm validation.
# **5-fold cross-validation:** chia tập phát triển thành 5 phần; mỗi lượt lấy 4 phần học và 1 phần kiểm tra,
# đổi vai đủ 5 lượt rồi lấy trung bình và độ lệch chuẩn. Mỗi cấu hình cần học 5 lần.
# Cross-validation vẫn phải giữ tập test cuối ở ngoài. Nếu chọn cấu hình bằng CV, điểm tốt nhất trên các fold
# là điểm để lựa chọn, không phải ước lượng độc lập cuối cùng.
#
# Thí nghiệm này dùng **validation một lần** để so sánh 12 cấu hình.
# Notebook 03 giữ kết quả 5-fold CV của phiên bản C4.5-like trước để truy vết lịch sử.

# %% partition-function
def show_partition_plan(data):
    parts = make_partitions(data.Class.to_numpy())
    descriptions = {"grow": "Học điều kiện của cây", "prune": "Quyết định cắt nhánh bằng số lỗi",
                    "validation": "So sánh và chọn cấu hình", "test": "Đánh giá sau khi khóa cấu hình"}
    display(pd.DataFrame([{"tập": name, "số dòng": len(parts[name]), "vai trò": desc}
                          for name, desc in descriptions.items()]))
    dev_y = data.Class.to_numpy()[parts["development"]]
    display(pd.DataFrame([{"fold minh họa": i+1, "train": len(a), "validation": len(b)}
                         for i, (a,b) in enumerate(stratified_kfold_indices(dev_y, 5, 42))]))
    return parts

# %% partition-call
partitions = show_partition_plan(sample)
print("Bảng fold chỉ minh họa cách chia; ô này chưa huấn luyện cross-validation.")

# %% [markdown]
# ## 3. Thử 12 cấu hình rồi chọn bằng validation
# Độ sâu tối đa: 4, 6, 8, không giới hạn. Số mẫu tối thiểu: 2, 5, 10.
# Tất cả ứng viên dùng cùng 960 mẫu grow, 240 mẫu prune và 400 mẫu selection-validation.
# Chọn macro-F1 validation cao nhất; nếu bằng nhau ưu tiên cây ít nút hơn, rồi thứ tự cấu hình đã khai báo.
# **Tập prune khác tập dùng chọn cấu hình.** Sau khi chọn, học lại trên 1.600 mẫu phát triển:
# 1.280 mẫu grow và 320 mẫu prune, rồi mới đo trên 400 mẫu test cố định.
#
# Holdout này đã xuất hiện trong báo cáo trước. Nó không tham gia tìm cấu hình lần này,
# nhưng không được mô tả là một bộ test mới hoàn toàn độc lập với lịch sử phát triển.

# %% search-function
def train_and_select_real_food(root):
    """Huấn luyện thật, ghi bảng mọi cấu hình và khóa lựa chọn trước khi đo test."""
    results = run_validation_selection(root)
    display(results["grid"][["rank", "max_depth", "min_samples_leaf", "validation_accuracy",
                              "validation_macro_f1", "nodes", "grow_seconds", "prune_seconds", "selected"]])
    print("Cấu hình đã chọn:", results["decision"]["parameters"])
    return results

# %% search-call
results = train_and_select_real_food(ROOT)
OUT = results["output"]

# %% [markdown]
# ## 4. Macro-F1: công thức và thế số từ confusion matrix thật
# Với từng lớp, coi lớp đó là dương và các lớp khác là âm:
#
# $Precision_c = TP_c/(TP_c+FP_c)$; $Recall_c = TP_c/(TP_c+FN_c)$.
#
# $F1_c = 2TP_c/(2TP_c+FP_c+FN_c)$; $MacroF1 = (F1_1+F1_2+F1_3+F1_4)/4$.
#
# TP là ô đường chéo; FP là tổng cột trừ TP; FN là tổng hàng trừ TP. Accuracy là tổng đường chéo / tổng mẫu.
# Macro-F1 tính F1 riêng từng lớp rồi lấy trung bình, **không** lấy trung bình macro-precision và macro-recall.
# Lớp không có TP và không được dự đoán đúng được tính F1=0 theo quy ước xử lý mẫu số bằng 0 của project.

# %% metrics-function
def explain_actual_metrics(output):
    matrix = pd.read_csv(output / "confusion_selected_pruned.csv", index_col=0)
    counts = pd.read_csv(output / "metric_counts_selected_pruned.csv")
    display(matrix)
    display(counts)
    for row in counts.itertuples():
        print(f"{row._1}: Precision={row.TP}/({row.TP}+{row.FP})={row.precision:.4f}; "
              f"Recall={row.TP}/({row.TP}+{row.FN})={row.recall:.4f}; "
              f"F1=2*{row.TP}/(2*{row.TP}+{row.FP}+{row.FN})={row.f1:.4f}")
    correct, total = int(np.trace(matrix.to_numpy())), int(matrix.to_numpy().sum())
    print(f"Accuracy = {correct}/{total} = {correct/total:.4%}")
    print("Macro-F1 = (" + " + ".join(f"{v:.6f}" for v in counts.f1) + f")/4 = {counts.f1.mean():.4%}")
    display(SVG(data=confusion_matrix_svg(matrix, path=None, title="C4.5 R8 + REP")))

# %% metrics-call
explain_actual_metrics(OUT)

# %% [markdown]
# ## 5. Trước/sau cắt tỉa, ROC-AUC và kết quả đối chiếu
# Hai cây selected_unpruned/selected_pruned có cùng cấu hình và cùng tập grow: chỉ khác thao tác REP.
# fixed_6_5_pruned là cấu hình cố định khai báo trước (độ sâu 6, tối thiểu 5), dùng cùng tập grow/prune.
# Không đổi lựa chọn theo điểm test. Một cấu hình thắng trên validation có thể thua trên test.
# ROC dùng điểm liên tục từ cây, không dùng nhãn dự đoán cứng; điểm chưa được hiệu chuẩn xác suất.

# %% evaluation-call
display(results["test_metrics"].round(6))
print("Quyết định cắt tỉa:", results["decision"]["pruning_stats"])
display(pd.read_csv(OUT / "pruning_decisions.csv"))
auc_table = pd.read_csv(OUT / "roc_thresholds_and_areas.csv")
auc_per_class = pd.read_csv(OUT / "roc_auc_per_class.csv")
display(SVG(data=roc_curve_svg(auc_table, auc_per_class, path=None, selected_model="selected_pruned")))
display(auc_table.loc[(auc_table.model == "selected_pruned") & (auc_table["class"] == "Beverage")])
print("AUC = tổng strip_area; strip_area = (FPR hiện tại - FPR trước) * (TPR hiện tại + TPR trước)/2.")
display(SVG(data=tree_svg(results["models"]["selected_pruned"], path=None, title="C4.5 R8 + REP")))

# %% [markdown]
# ## 6. Nói rõ ví dụ B — chỉ giải thích, chưa đổi thuật toán cắt
# Ví dụ **giả định hai lớp**, 80 món A và 20 món B. Các ma trận bên dưới minh họa một lần thử cắt.
# Trước cắt, cây đúng 70 món A và 10 món B. Sau cắt, cây đoán tất cả là A: đúng 80 món A, sai toàn bộ 20 món B.
# Tổng số lỗi vẫn là 20, nên REP dựa trên số lỗi có thể chấp nhận cắt để cây nhỏ hơn.
# Tuy nhiên, khả năng nhận diện B biến mất, khiến macro-F1 giảm.
# Nếu triển khai hướng B, phải tính macro-F1 **của toàn cây trên tập prune sau mỗi lần thử cắt**;
# không tính trung bình tùy ý các F1 của từng nhánh. Chỉ giữ lần cắt khi tiêu chí mới cho phép.
# Đây là thay đổi heuristic cắt tỉa cần thí nghiệm riêng; **hiện tại vẫn giữ REP dựa trên số lỗi**.

# %% example-b-function
def explain_example_b():
    actual = np.array(["A"]*80 + ["B"]*20)
    before = np.array(["A"]*70 + ["B"]*10 + ["A"]*10 + ["B"]*10)
    after = np.repeat("A", 100)
    rows = []
    for title, pred in [("Minh họa trước cắt", before), ("Minh họa sau cắt", after)]:
        metrics, matrix, per_class = classification_metrics(actual, pred, ["A", "B"])
        print(title)
        display(matrix)
        display(per_class)
        rows.append({"trạng thái": title, "số lỗi": int(np.sum(actual != pred)),
                     "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]})
    return pd.DataFrame(rows)

# %% example-b-call
display(explain_example_b())
print("Các số trong ví dụ B là minh họa, không được đưa vào bảng kết quả Food.com.")

# %% [markdown]
# ## 7. Kết luận và mở giao diện
# Bảng validation lưu toàn bộ ứng viên và cấu hình được chọn trước test. Bảng test cho biết kết quả thực,
# không bảo đảm cải thiện và không được dùng để chọn lại cấu hình.
# Giới hạn còn lại: 2.000 mẫu cân bằng, 12 thuộc tính số, một lần chia validation; nhãn Food.com có thể chồng lấn.
# Các notebook 00/04 mở giao diện HTML và tự nạp cây được chọn ở lần chạy này. Giao diện kiểm tra đủ 12 ô,
# còn cơ chế xử lý thiếu của C4.5 được demo riêng ở phần 1 để phân biệt lỗi nhập liệu với dữ liệu thiếu có chủ đích.
# Chạy `Mo_Giao_Dien_Demo.cmd` để mở form trực tiếp bằng trình duyệt nếu trình xem notebook không hỗ trợ widget.

# %% implementation-reference
print("Mã hàm chọn cấu hình đang được sử dụng:")
display(Code(inspect.getsource(select_configuration), language="python"))
