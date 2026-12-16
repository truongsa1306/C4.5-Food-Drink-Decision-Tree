# %% [markdown]
# ## Đánh giá chung độ chính xác, số nút và thời gian
#
# **Câu hỏi nghiên cứu.** Với cùng công thức Food.com, cây nào dự đoán đúng nhiều hơn mà vẫn gọn và trả kết quả nhanh hơn cây chưa hậu cắt tỉa?
#
# **Tiêu chí đã dùng khi chọn mô hình.** Nhóm chọn Macro-F1 trung bình cao nhất trên các fold validation ngoài để bốn nhóm món có vai trò ngang nhau. Khi bằng điểm, ưu tiên ít nút hơn. Quyết định được ghi vào `decision.json` trước khi chấm tập kiểm tra.
#
# **Phân tích bổ sung.** So với Unpruned, giữ những cây có số nút trung bình thấp hơn và thời gian dự đoán trung bình ngắn hơn, với Accuracy ít nhất bằng cây gốc. Trong số đó, ưu tiên Accuracy cao nhất, sau đó ít nút hơn rồi thời gian ngắn hơn. Nếu không có cây đạt, giữ cây gốc làm mốc. So sánh bằng số chưa làm tròn. Cách này coi độ chính xác là ưu tiên chính và cho phép kiểm tra độc lập với bảng test xem ba tiêu chí có ủng hộ lựa chọn ban đầu hay không.
#
# ### Đo lại trên từng fold validation
# Chạy sau phần định nghĩa thuật toán và đo tốc độ. Mỗi lượt dựng lại các cây từ đúng các RecipeId của tập học và tập chọn tham số. Mỗi cây chạy thử 3 lần. Sau đó nhóm đảo thứ tự cây ở mỗi vòng, bấm giờ riêng hàm `predict` trên cùng một lô validation. Các bước huấn luyện, đọc dữ liệu và tính Accuracy diễn ra ngoài khoảng đo.
# %% cv-benchmark-functions
def benchmark_validation(root, study, rounds=31, seed=42):
    """Dựng lại từng fold, giữ dự đoán theo RecipeId và số đo của từng lần gọi."""
    if rounds < 1:
        raise ValueError("Số lượt đo phải dương.")
    sample = pd.read_csv(root / "data/processed/food_model_sample.csv").set_index("RecipeId", verify_integrity=True)
    parts = pd.read_csv(study / "cv_partitions.csv")
    scores = pd.read_csv(study / "cv_scores.csv").set_index(["repeat", "fold", "method"], verify_integrity=True)
    final = pd.read_csv(study / "final_partitions.csv")
    development = set(final.loc[final.role.ne("test"), "RecipeId"])
    rng = np.random.default_rng(seed)
    measurements, predictions, checked = [], [], []
    for (rep, fold), group in parts.groupby(["repeat", "fold"]):
        if group.RecipeId.duplicated().any() or set(group.RecipeId) != development:
            raise ValueError("Sai phân vùng development hoặc lặp RecipeId trong một fold.")
        grow, inner, valid = [
            sample.loc[group.loc[group.role.eq(role), "RecipeId"]]
            for role in ("grow", "inner_validation", "outer_validation")
        ]
        models, _, _ = fit_families(grow[FEATURES], grow.Class.to_numpy(),
                                    inner[FEATURES], inner.Class.to_numpy())
        inputs = valid[FEATURES]
        labels = valid.Class.to_numpy()
        answers = valid[["Class"]].reset_index().assign(repeat=rep, fold=fold)
        for method, tree in models.items():
            for _ in range(3):
                pred = tree.predict(inputs)
            answers["pred::" + method] = pred
            correct = int(np.count_nonzero(pred == labels))
            nodes = tree.stats()["nodes"]
            original = scores.loc[(rep, fold, method)]
            if (nodes != original.nodes or len(valid) != original.n
                    or not np.isclose(correct / len(valid), original.accuracy, rtol=0, atol=1e-12)):
                raise ValueError(f"Kết quả dựng lại khác thí nghiệm gốc ở {rep}/{fold}, {method}.")
            checked.append((rep, fold, method, correct, len(valid), nodes, original.macro_f1))
        predictions.append(answers)
        for trial in range(1, rounds + 1):
            for position, method in enumerate(rng.permutation(list(models)), 1):
                tree = models[method]
                start = perf_counter_ns()
                pred = tree.predict(inputs)
                duration_ns = perf_counter_ns() - start
                if not np.array_equal(pred, answers["pred::" + method].to_numpy()):
                    raise ValueError(f"Dự đoán của {method} thay đổi giữa các lần đo.")
                measurements.append((rep, fold, method, trial, position, duration_ns / 1_000_000))
        print(f"Lần {rep} · fold {fold} · {len(valid)} món · {len(models)} cây × {rounds} lượt đo", flush=True)
    raw = pd.DataFrame(measurements, columns=["repeat", "fold", "method", "trial", "position", "ms"])
    checks = pd.DataFrame(checked, columns=["repeat", "fold", "method", "correct", "n", "nodes", "macro_f1"])
    if len(checks) != len(scores) or (raw.ms <= 0).any():
        raise ValueError("Thiếu kết quả kiểm tra hoặc thời gian đo không hợp lệ.")
    return raw, pd.concat(predictions, ignore_index=True), checks


# %% cv-benchmark-run
CV_ROUNDS = 31
cv_clock, cv_answers, cv_checks = benchmark_validation(timing_root, timing_dir, CV_ROUNDS, order_seed)
cv_measured = {
    "measured_utc": datetime.now(timezone.utc).isoformat(),
    "system": platform.system(), "machine": platform.machine(), "python": platform.python_version(),
    "clock": "perf_counter_ns", "warmups": 3, "rounds": CV_ROUNDS, "order_seed": order_seed,
    "study_locked_utc": json.loads((timing_dir / "decision.json").read_text(encoding="utf-8"))["locked_utc"],
}
cv_clock.to_csv(timing_dir / "cv_latency_samples.csv", index=False)
cv_answers.to_csv(timing_dir / "cv_validation_predictions.csv", index=False)
(timing_dir / "cv_latency_metadata.json").write_text(json.dumps(cv_measured, indent=2), encoding="utf-8")
print(f"Đã đối chiếu đúng số nút và Accuracy của {len(cv_checks)} cây. Tổng cộng {len(cv_clock)} lần bấm giờ.")
print("Khóa mô hình (UTC)", cv_measured["study_locked_utc"], "· Đo bổ sung (UTC)", cv_measured["measured_utc"])

# %% [markdown]
# ### Từ dự đoán từng món đến kết quả một fold
# Bảng đầu cho thấy nhãn thật và dự đoán trên cùng RecipeId. Bảng sau ghi thời gian của các cây ở cùng vòng đo. Mỗi vòng gọi từng cây một lần theo thứ tự ngẫu nhiên. Sửa hai biến bên dưới để kiểm tra một fold khác. Các tệp `cv_validation_predictions.csv` và `cv_latency_samples.csv` lưu đầy đủ từng dòng.
# %% raw-rows
print(f"{cv_answers.RecipeId.nunique()} RecipeId, {cv_answers.repeat.nunique()} lần chia, "
      f"{len(cv_answers)} lượt dự đoán cho mỗi phương pháp.")
lan_xem, fold_xem = 1, 1
example_answers = cv_answers.query("repeat == @lan_xem and fold == @fold_xem")
example_clock = cv_clock.query("repeat == @lan_xem and fold == @fold_xem")
example_methods = list(dict.fromkeys(["Unpruned", timing_selected, "CCP"]))
example_cols = ["RecipeId", "Class"] + ["pred::" + name for name in example_methods]
different = example_answers["pred::Unpruned"].ne(example_answers["pred::" + timing_selected])
print("Ví dụ các món mà hai cây dự đoán khác nhau" if different.any() else "Năm công thức đầu")
display((example_answers.loc[different] if different.any() else example_answers)[example_cols].head(5))
print("Các chỉ số bên dưới dùng toàn bộ", len(example_answers), "món của fold.")
print("Thời gian 5 vòng đầu, đơn vị ms/lô")
display(example_clock.pivot(index="trial", columns="method", values="ms").head(5).round(4))
for name in example_methods:
    hits = int(example_answers["Class"].eq(example_answers["pred::" + name]).sum())
    times = example_clock.loc[example_clock.method.eq(name), "ms"].sort_values().to_numpy()
    middle = times[(len(times)-1)//2 : len(times)//2 + 1]
    print(f"{name} · Accuracy = {hits}/{len(example_answers)} = {hits/len(example_answers):.4%}."
          f" Giá trị giữa sau khi sắp {len(times)} lượt (ms) = {middle}. Trung vị = {np.median(times):.4f} ms.")
# %% [markdown]
# ### So sánh từng cặp trên cùng dữ liệu
# - Accuracy mỗi fold = số món dự đoán đúng / số món của fold. Mỗi lần lặp chia lại cùng tập development, nên một món có thể xuất hiện ở cả hai lần lặp.
# - Số nút gồm nút quyết định và lá. Mỗi fold dựng một cây riêng, do đó trung bình số nút có thể là số thập phân.
# - Thời gian mỗi fold là trung vị các lần gọi trên cả lô. Lấy trung bình các trung vị đó để mỗi fold có cùng trọng số. Chỉ dùng bảng thời gian đo lặp lại cho phần đánh giá này.
# - Mức tăng Accuracy tính bằng điểm phần trăm. Tỷ lệ giảm nút hoặc thời gian = (giá trị gốc − giá trị sau cắt) / giá trị gốc × 100%. Số âm nghĩa là tăng.
# %% joint-functions
def validation_tradeoffs(clock, checks):
    keys = ["repeat", "fold", "method"]
    if "Unpruned" not in set(checks.method) or clock.empty or not np.isfinite(clock.ms).all() or (clock.ms <= 0).any():
        raise ValueError("Cần cây gốc và số đo thời gian dương, hữu hạn.")
    if clock.duplicated(keys + ["trial"]).any() or checks.duplicated(keys).any():
        raise ValueError("Số đo hoặc kết quả fold bị lặp.")
    medians = clock.groupby(keys).ms.agg(median_ms="median", trials="size").reset_index()
    folds = checks.merge(medians, on=keys, how="outer", validate="one_to_one")
    if (folds.isna().any().any() or folds.trials.nunique() != 1
            or folds.groupby(["repeat", "fold"]).size().ne(folds.method.nunique()).any()
            or folds.groupby(["repeat", "fold"]).n.nunique().ne(1).any()):
        raise ValueError("Các cây phải được đo đủ số vòng trên cùng các fold.")
    folds["accuracy"] = folds.correct / folds.n
    metrics = ["accuracy", "nodes", "median_ms"]
    base = folds.loc[folds.method.eq("Unpruned"), ["repeat", "fold"] + metrics]
    folds = folds.merge(base, on=["repeat", "fold"], suffixes=("", "_base"), validate="many_to_one")
    folds["better_accuracy"] = folds.accuracy > folds.accuracy_base
    folds["fewer_nodes"] = folds.nodes < folds.nodes_base
    folds["faster"] = folds.median_ms < folds.median_ms_base
    folds["better_all"] = folds.better_accuracy & folds.fewer_nodes & folds.faster
    by_method = folds.groupby("method")
    summary = by_method[metrics + ["macro_f1"]].mean()
    counts = by_method[["correct", "n", "better_accuracy", "fewer_nodes", "faster", "better_all"]].sum()
    summary = summary.join(counts)
    reference = summary.loc["Unpruned"]
    summary["delta_accuracy_pp"] = 100 * (summary.accuracy - reference.accuracy)
    summary["nodes_saved_pct"] = 100 * (1 - summary.nodes / reference.nodes)
    summary["time_saved_pct"] = 100 * (1 - summary.median_ms / reference.median_ms)
    summary["eligible"] = ((summary.nodes < reference.nodes) & (summary.median_ms < reference.median_ms)
                           & (summary.accuracy >= reference.accuracy))
    summary = summary.sort_values(["accuracy", "nodes", "median_ms"], ascending=[False, True, True])
    eligible = summary.index[summary.eligible]
    choice = eligible[0] if len(eligible) else "Unpruned"
    summary["joint_choice"] = summary.index == choice
    return folds, summary, choice


def paired_evidence(folds, method):
    pair = folds.pivot(index=["repeat", "fold"], columns="method", values=["correct", "nodes", "median_ms"])
    table = pd.DataFrame(index=pair.index)
    for metric, label in [("correct", "Đúng"), ("nodes", "Nút"), ("median_ms", "ms")]:
        for name in ["Unpruned", method]:
            values = pair[metric][name]
            table[label + " · " + ("gốc" if name == "Unpruned" else name)] = values if metric == "median_ms" else values.astype(int)
    display(table.round(4))
    rows = folds.loc[folds.method.eq(method)]
    same = int(rows.accuracy.eq(rows.accuracy_base).sum())
    print(f"{method} so với cây gốc trong {len(rows)} fold")
    print(f"Accuracy cao hơn {rows.better_accuracy.sum()} lần, bằng {same} lần, thấp hơn "
          f"{len(rows)-same-rows.better_accuracy.sum()} lần.")
    print(f"Ít nút hơn {rows.fewer_nodes.sum()} lần, nhanh hơn {rows.faster.sum()} lần, "
          f"tốt hơn đồng thời cả ba chỉ số {rows.better_all.sum()} lần.")
# %% paired-table
joint_folds, joint_summary, joint_choice = validation_tradeoffs(cv_clock, cv_checks)
joint_folds.to_csv(timing_dir / "cv_joint_folds.csv", index=False)
joint_summary.to_csv(timing_dir / "cv_joint_summary.csv")
paired_evidence(joint_folds, timing_selected)
# %% [markdown]
# ### Bảng quyết định trên validation
# Cột **Đạt** cho biết phương pháp có đủ ba điều kiện so với cây gốc. Cột **Cả 3** đếm số fold mà cả ba chỉ số cùng tốt hơn hẳn cây gốc. Một phương pháp có thể đứng đầu theo trung bình dù không dẫn đầu ở từng fold.
# %% joint-table
def show_joint_results(summary, folds, selected, choice):
    table = pd.DataFrame({
        "Đúng / lượt": summary.correct.astype(str) + "/" + summary.n.astype(str),
        "Accuracy (%)": 100 * summary.accuracy,
        "Macro-F1 (%)": 100 * summary.macro_f1,
        "Nút TB": summary.nodes,
        "ms/lô": summary.median_ms,
        "Cả 3": summary.better_all.astype(str) + "/" + str(len(folds) // len(summary)),
        "Đạt": summary.eligible.map({True: "Có", False: "Không"}),
    })
    table.loc["Unpruned", ["Cả 3", "Đạt"]] = "Mốc"
    display(table.round(4))
    base, chosen = summary.loc["Unpruned"], summary.loc[selected]
    print(f"Chọn theo Macro-F1 validation trước test → {selected} ({chosen.macro_f1:.4%}).")
    print(f"Đối chiếu thêm theo ba tiêu chí trên validation → {choice}.")
    print(f"Thế số cho {selected} so với Unpruned")
    if folds.n.nunique() == 1:
        print(f"Accuracy = {chosen.correct}/{chosen.n} = {chosen.accuracy:.4%}, "
              f"cây gốc = {base.correct}/{base.n} = {base.accuracy:.4%}.")
    print(f"Chênh lệch Accuracy = ({chosen.accuracy:.7f} − {base.accuracy:.7f}) × 100 "
          f"= {chosen.delta_accuracy_pp:+.4f} điểm phần trăm.")
    for name in ["Unpruned", selected]:
        group = folds.loc[folds.method.eq(name)]
        print(f"{name} · Số nút TB = {group.nodes.sum()}/{len(group)} = {group.nodes.mean():.1f}. "
              f"Thời gian TB = {group.median_ms.sum():.4f}/{len(group)} = {group.median_ms.mean():.5f} ms/lô.")
    print(f"Tỷ lệ giảm nút = ({base.nodes:.1f} − {chosen.nodes:.1f}) / {base.nodes:.1f} × 100 "
          f"= {chosen.nodes_saved_pct:.2f}%.")
    print(f"Tỷ lệ giảm thời gian = ({base.median_ms:.5f} − {chosen.median_ms:.5f}) / {base.median_ms:.5f} × 100 "
          f"= {chosen.time_saved_pct:.2f}%.")
    print("Số lượt dự đoán tính cả những lần lặp trên cùng công thức. Các fold có dữ liệu chồng lấp.")


show_joint_results(joint_summary, joint_folds, timing_selected, joint_choice)
# %% joint-chart
from pathlib import Path
from io import BytesIO
import json
import numpy as np
import pandas as pd
from IPython.display import Image, display
from matplotlib.figure import Figure


def plot_joint_validation(summary, folds, selected):
    fig = Figure(figsize=(11.6, 4.7), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    y = np.arange(len(summary))
    specs = [("accuracy", 100, "Accuracy (%) ↑", 2), ("nodes", 1, "Số nút ↓", 1),
             ("median_ms", 1, "Thời gian (ms/lô) ↓", 3)]
    for ax, (col, scale, title, digits) in zip(axes, specs):
        ax.set_title(title, color="#14334F", weight="bold", pad=12, fontsize=12)
        low, high = folds[col].min()*scale, folds[col].max()*scale
        span = max(high-low, 0.01)
        ax.axvline(summary.loc["Unpruned", col]*scale, color="#9E643F", ls="--", lw=1, zorder=1)
        for i, method in enumerate(summary.index):
            x = folds.loc[folds.method.eq(method), col].to_numpy()*scale
            mean = summary.loc[method, col]*scale
            color = "#00796C" if method == selected else "#9E5420" if method == "Unpruned" else "#244B72"
            if method == selected:
                ax.axhspan(i-.45, i+.45, color="#E1F5EF", zorder=0)
            ax.scatter(x, i + np.linspace(-.17, .17, len(x)), s=21, color=color, alpha=.35, edgecolors="none")
            ax.scatter(mean, i, marker="D", color=color, s=52, edgecolors="white", zorder=3)
            ax.text(1.0, i, f"{mean:.{digits}f}", transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=10, color=color, weight="bold")
        ax.set_xlim(low-.06*span, high+.34*span)
        ax.set_yticks(y, summary.index)
        ax.set_ylim(len(summary)-.5, -.5)
        ax.grid(axis="y", color="#E1E9EF", linewidth=.6)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=10)
    fig.supxlabel("Chấm tròn = từng fold     •     Hình thoi = trung bình     •     Nét đứt = trung bình của cây gốc",
                  fontsize=10, color="#29445C")
    return fig


def chart_inputs():
    # Khi trình chiếu sau khi mở lại Jupyter, vẽ lại từ số liệu gốc của lần đo đã lưu.
    if all(name in globals() for name in ("joint_summary", "joint_folds", "timing_selected")):
        return joint_summary, joint_folds, timing_selected
    directory = next((p / "outputs/pruning_study" for p in (Path.cwd(), *Path.cwd().parents)
                      if (p / "run.py").is_file()), None)
    if directory is None or not (directory / "cv_joint_summary.csv").is_file():
        raise FileNotFoundError("Mở notebook trong project rồi chạy đến hết phần đánh giá ba tiêu chí.")
    print("Vẽ lại từ bảng kết quả validation đã lưu trong project.")
    return (pd.read_csv(directory / "cv_joint_summary.csv", index_col="method"),
            pd.read_csv(directory / "cv_joint_folds.csv"),
            json.loads((directory / "decision.json").read_text(encoding="utf-8"))["selected_method"])


chart_summary, chart_folds, chart_selected = chart_inputs()
with BytesIO() as joint_png:
    plot_joint_validation(chart_summary, chart_folds, chart_selected).savefig(
        joint_png, format="png", dpi=145, facecolor="white"
    )
    display(Image(data=joint_png.getvalue()))
print(f"Dòng xanh là {chart_selected}. Đọc từ trái sang phải để đối chiếu độ chính xác, độ lớn và thời gian.")
# %% [markdown]
# ### Kiểm tra lại với các cây cuối cùng
# Sau khi khóa phương pháp, nhóm huấn luyện cây cuối trên phần development và kiểm tra trên các công thức đã tách riêng. Mỗi hàng dưới đây dùng đúng cùng một cây cho cả Accuracy, số nút và thời gian. Cột thời gian ghi trung vị trên tập kiểm tra. Kích thước lô và cây khác với validation nên chỉ so sánh các phương pháp trong cùng bảng.
# %% mep-settings
def explain_mep_size(study):
    cv_rows = pd.read_csv(study / "cv_scores.csv").query("method == 'MEP'").copy()
    cv_rows["m"] = cv_rows.parameters.map(lambda text: json.loads(text)["m"])
    final = pd.read_csv(study / "test_metrics.csv").query("method == 'MEP'").iloc[0]
    print("Vì sao số nút của MEP thay đổi giữa validation và test?")
    display(cv_rows.groupby("m").nodes.agg(["size", "mean", "min", "max"]).rename(
        columns={"size":"Số fold", "mean":"Nút TB", "min":"Ít nhất", "max":"Nhiều nhất"}).round(2))
    print(f"Trên validation, mỗi fold chọn m riêng bằng tập chọn tham số. Trung bình {cv_rows.nodes.mean():.1f} nút.")
    print(f"Cây cuối được học lại trên {final.grow_rows} món. Với {final.inner_rows} món chọn tham số, "
          f"nhóm thu được m = {json.loads(final.parameters)['m']:g} và cây có {final.nodes} nút.")
    print("Mỗi lần dự đoán thường chỉ đi qua một số nút. Tổng số nút chưa đủ để suy ra thời gian dự đoán.")


explain_mep_size(timing_dir)
# %% joint-holdout
def check_final_trees(study, timing, models, inputs):
    expected = pd.read_csv(study / "heldout_predictions.csv").set_index("RecipeId", verify_integrity=True)
    expected = expected.loc[inputs.index]
    result = timing[["accuracy", "nodes", "single_median_ms", "batch_median_ms"]].copy()
    for name, tree in models.items():
        preds = tree.predict(inputs)
        correct = int(np.count_nonzero(preds == expected.Class.to_numpy()))
        if (not np.array_equal(preds, expected["pred::" + name].to_numpy())
                or tree.stats()["nodes"] != result.loc[name, "nodes"]
                or not np.isclose(correct / len(inputs), result.loc[name, "accuracy"])):
            raise ValueError(f"Kiểm tra lại dữ liệu hoặc mô hình {name}.")
        result.loc[name, "correct"] = correct
    result["correct"] = result.correct.astype(int)
    result["n"] = len(inputs)
    base = result.loc["Unpruned"]
    result["delta_accuracy_pp"] = 100 * (result.accuracy - base.accuracy)
    result["nodes_saved_pct"] = 100 * (1 - result.nodes / base.nodes)
    result["time_saved_pct"] = 100 * (1 - result.batch_median_ms / base.batch_median_ms)
    return result


joint_test = check_final_trees(timing_dir, timing_summary, timing_models, timing_inputs)
joint_test.to_csv(timing_dir / "holdout_joint_summary.csv")
print("Mức tăng Accuracy và tỷ lệ giảm đều tính so với Unpruned.")
display(pd.DataFrame({
    "Đúng / tổng": joint_test.correct.astype(str) + "/" + joint_test.n.astype(str),
    "Acc (%)": joint_test.accuracy*100, "Nút": joint_test.nodes,
    "ms/món lẻ": joint_test.single_median_ms, "ms/lô": joint_test.batch_median_ms,
    "Δ Acc (điểm %)": joint_test.delta_accuracy_pp,
    "Giảm nút (%)": joint_test.nodes_saved_pct, "Giảm ms/lô (%)": joint_test.time_saved_pct,
}).round(4))
# %% [markdown]
# ### Kết luận từ ba tiêu chí và cách trình bày
# %% joint-conclusion
def explain_joint_results(summary, choice, holdout, selected, rounds, batch_size):
    ref, model = summary.loc["Unpruned"], summary.loc[selected]
    print(f"Nhóm em so sánh {len(summary)} phương án trên cùng dữ liệu Food.com. "
          f"Nhóm chọn {selected} cho cây C4.5 vì Macro-F1 trung bình trên validation cao nhất ({model.macro_f1:.2%}).")
    print(f"Nhóm đo {rounds} lần trên mỗi cây ở từng fold và lấy trung vị. "
          f"Với {selected}, Accuracy trung bình đạt {model.accuracy:.4%}, chênh {model.delta_accuracy_pp:+.3f} điểm "
          f"phần trăm so với cây gốc ({ref.accuracy:.4%}).")
    print(f"Số nút trung bình của cây gốc và {selected} lần lượt là {ref.nodes:.1f} và {model.nodes:.1f}. "
          f"Thời gian mỗi lô {batch_size} món lần lượt là {ref.median_ms:.3f} và {model.median_ms:.3f} ms.")
    if choice == selected:
        print(f"Khi yêu cầu cây gọn hơn, nhanh hơn cây gốc và ưu tiên Accuracy, kết quả cũng là {choice}.")
    else:
        print(f"Quy tắc bổ sung cho kết quả {choice}. Nhóm giữ {selected} đã chọn theo Macro-F1 trước test.")
    alternative = summary.sort_values(["nodes", "median_ms"]).iloc[0]
    print(f"Nếu ưu tiên ít nút, {alternative.name} có {alternative.nodes:.1f} nút, "
          f"{alternative.median_ms:.3f} ms/lô và Accuracy {alternative.accuracy:.4%}. "
          f"Chênh lệch Accuracy của {selected} so với {alternative.name} là "
          f"{100*(model.accuracy-alternative.accuracy):+.5f} điểm phần trăm "
          f"({int(model.correct - alternative.correct):+d} lượt đúng trên {int(model.n)} lượt).")
    base, final = holdout.loc["Unpruned"], holdout.loc[selected]
    print(f"Trên {int(final.n)} món kiểm tra, {selected} dự đoán đúng {int(final.correct)} món "
          f"so với {int(base.correct)} của cây gốc, dùng {int(final.nodes)} so với {int(base.nodes)} nút. "
          f"Trung vị mỗi lô là {final.batch_median_ms:.3f} so với {base.batch_median_ms:.3f} ms "
          f"({final.batch_median_ms - base.batch_median_ms:+.3f} ms).")
    best = holdout.accuracy.idxmax()
    row = holdout.loc[best]
    print(f"{best} có Accuracy cao nhất trên tập kiểm tra ({row.accuracy:.2%}), "
          f"{int(row.nodes)} nút và {row.batch_median_ms:.3f} ms/lô.")
    print("Tập kiểm tra chỉ dùng để đối chiếu. Chênh lệch nhỏ và thời gian có thể đổi theo lần chạy. "
          "Cần kiểm tra thêm trên dữ liệu mới trước khi khẳng định lợi thế ổn định.")


cv_batch_sizes = "–".join(map(str, sorted(joint_folds.n.unique())))
explain_joint_results(joint_summary, joint_choice, joint_test, timing_selected, int(joint_folds.trials.iloc[0]), cv_batch_sizes)
