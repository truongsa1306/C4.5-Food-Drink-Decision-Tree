# %% [markdown]
# ## Đo tốc độ dự đoán của từng cây
#
# Chạy các ô trong mục này để đo lại trên máy đang dùng. Tool nạp bảy cây đã được chốt trong nghiên cứu. Mỗi cây nhận cùng 400 công thức holdout với đúng 12 đầu vào. Trước khi đo, code đối chiếu nhãn dự đoán với kết quả đã lưu và chạy thử cả hai chế độ.
#
# - **Một món mỗi lần gọi** gần với thao tác nhập một món. Đo riêng từng món trong 400 công thức.
# - **400 món mỗi lần gọi** đo xử lý theo lô. Lặp 31 lượt cho mỗi cây. Thứ tự chạy các phương pháp được xáo bằng seed 42 để giảm ảnh hưởng do thứ tự.
# - Chỉ bấm giờ trong lời gọi **predict**, gồm chuyển đổi đầu vào và đưa ra nhãn. Nạp mô hình, chuẩn bị bảng, tính chỉ số, vẽ và hiển thị diễn ra ngoài khoảng đo.
# - **P95** là mốc mà khoảng 95% lần gọi nằm trong mức thời gian đó. **Hệ số tốc độ** lấy trung vị của cây chưa hậu cắt tỉa chia cho trung vị của cây đang xét. Lớn hơn 1 nghĩa là nhanh hơn trong lần đo. Chênh lệch nhỏ có thể thay đổi khi đo lại.
# - Cột **Thời gian dựng cây (s)** lấy từ lần huấn luyện cấu hình đã chọn trong thí nghiệm. Với các phương pháp hậu cắt tỉa, giá trị gồm dựng cây gốc và cắt tỉa theo cách tính của pipeline. Với CCP, pipeline tính cả thời gian tạo chuỗi cây con để lựa chọn.
# %% timing-functions
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from time import perf_counter_ns
import json
import os
import pickle
import platform
import sys

import numpy as np
import pandas as pd
from IPython.display import Image, display
from matplotlib.figure import Figure


def load_latency_inputs(root):
    """Load the project's own models and verify their holdout predictions."""
    study = root / "outputs/pruning_study"
    metrics = pd.read_csv(study / "test_metrics.csv").set_index("method")
    predictions = pd.read_csv(study / "heldout_predictions.csv").set_index("RecipeId", verify_integrity=True)
    recipes = pd.read_csv(root / "data/processed/food_model_sample.csv").set_index("RecipeId", verify_integrity=True)
    models = {}
    for method in metrics.index:
        slug = method.lower().replace("-", "_")
        with (study / "models" / f"{slug}.pkl").open("rb") as model_file:
            models[method] = pickle.load(model_file)

    features = models["Unpruned"].feature_names_
    inputs = recipes.loc[predictions.index, features]
    for method, model in models.items():
        if model.feature_names_ != features or not np.array_equal(
            model.predict(inputs), predictions[f"pred::{method}"].to_numpy()
        ):
            raise ValueError(f"Cây {method} không khớp kết quả trên holdout. Hãy chạy lại thí nghiệm.")
    return study, metrics, models, inputs


def measure_prediction_latency(models, inputs, batch_rounds=31, seed=42):
    """Time only predict calls, using the same dishes and interleaved model order."""
    if batch_rounds < 1 or inputs.empty:
        raise ValueError("Cần ít nhất một lượt đo và một công thức.")
    rng = np.random.default_rng(seed)
    methods = list(models)
    single_inputs = [(inputs.index[i], inputs.iloc[[i]]) for i in rng.permutation(len(inputs))]
    for model in models.values():
        for _ in range(3):
            model.predict(inputs)
            model.predict(single_inputs[0][1])

    rows = []
    for repeat in range(1, batch_rounds + 1):
        for method in rng.permutation(methods):
            model = models[method]
            start = perf_counter_ns()
            model.predict(inputs)
            elapsed_ms = (perf_counter_ns() - start) / 1_000_000
            rows.append((method, "batch", repeat, None, len(inputs), elapsed_ms))
        if repeat % 10 == 0 or repeat == batch_rounds:
            print(f"Lô {len(inputs)} món · {repeat}/{batch_rounds} lượt cho mỗi cây", flush=True)

    for repeat, (recipe_id, one_recipe) in enumerate(single_inputs, 1):
        for method in rng.permutation(methods):
            model = models[method]
            start = perf_counter_ns()
            model.predict(one_recipe)
            elapsed_ms = (perf_counter_ns() - start) / 1_000_000
            rows.append((method, "single", repeat, recipe_id, 1, elapsed_ms))
    print(f"Một món mỗi lần gọi · {len(single_inputs)} lượt cho mỗi cây", flush=True)
    samples = pd.DataFrame(rows, columns=["method", "mode", "repeat", "recipe_id", "batch_size", "elapsed_ms"])
    samples["recipe_id"] = samples["recipe_id"].astype("Int64")
    return samples


def summarize_prediction_latency(samples, metrics):
    rows = []
    batch_size = samples.loc[samples["mode"].eq("batch"), "batch_size"].iloc[0]
    for method in metrics.index:
        by_mode = samples.loc[samples["method"].eq(method)].groupby("mode")["elapsed_ms"]
        medians = by_mode.median()
        percentiles = by_mode.quantile(.95)
        rows.append({
            "method": method,
            "single_median_ms": medians["single"],
            "single_p95_ms": percentiles["single"],
            "batch_median_ms": medians["batch"],
            "batch_p95_ms": percentiles["batch"],
            "batch_recipes_per_second": 1000 * batch_size / medians["batch"],
        })
    summary = pd.DataFrame(rows).set_index("method")
    summary["single_speedup"] = summary.loc["Unpruned", "single_median_ms"] / summary["single_median_ms"]
    summary["batch_speedup"] = summary.loc["Unpruned", "batch_median_ms"] / summary["batch_median_ms"]
    return metrics[["nodes", "accuracy", "macro_f1", "fit_seconds"]].join(summary, validate="one_to_one")


def plot_prediction_latency(summary, selected, batch_size):
    fig = Figure(figsize=(11, 4.4), layout="constrained")
    axes = fig.subplots(1, 2)
    colors = ["#267D72" if name == selected else "#A8BAD0" for name in summary.index]
    for ax, mode, title in zip(axes, ("single", "batch"), ("1 món mỗi lần gọi", f"{batch_size} món mỗi lần gọi")):
        median = summary[f"{mode}_median_ms"]
        p95 = summary[f"{mode}_p95_ms"]
        y = np.arange(len(summary))
        ax.barh(y, median, color=colors, label="Trung vị")
        ax.scatter(p95, y, marker="|", color="#152C46", s=135, zorder=3, label="P95")
        ax.set_yticks(y, summary.index)
        ax.invert_yaxis()
        ax.set(xlabel="Thời gian mỗi lần gọi (ms)", title=title)
        ax.set_xlim(0, p95.max() * 1.17)
        ax.grid(axis="x", color="#DCE4EF", alpha=.7)
        ax.set_axisbelow(True)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    return fig


def explain_prediction_latency(summary, selected):
    baseline = summary.loc["Unpruned"]
    chosen = summary.loc[selected]
    print(f"{selected} dùng {chosen.nodes:.0f} nút, so với {baseline.nodes:.0f} nút ở cây chưa hậu cắt tỉa.")
    print(f"Một món: trung vị {chosen.single_median_ms:.3f} ms so với {baseline.single_median_ms:.3f} ms "
          f"({chosen.single_speedup:.2f}×). P95 lần lượt {chosen.single_p95_ms:.3f} và {baseline.single_p95_ms:.3f} ms.")
    print(f"Cả lô: trung vị {chosen.batch_median_ms:.2f} ms so với {baseline.batch_median_ms:.2f} ms "
          f"({chosen.batch_speedup:.2f}×). Thông lượng lần lượt {chosen.batch_recipes_per_second:,.0f} "
          f"và {baseline.batch_recipes_per_second:,.0f} món/giây.")
    print(f"Trung vị thấp nhất khi gọi một món: {summary.single_median_ms.idxmin()}. "
          f"Trung vị thấp nhất khi gọi theo lô: {summary.batch_median_ms.idxmin()}.")
    print("Dùng kết quả thời gian để so sánh cách vận hành. Việc chọn phương pháp vẫn dựa trên Macro-F1 validation.")
# %% run-timing
timing_root = Path.cwd()
while not (timing_root / "run.py").is_file() and timing_root != timing_root.parent:
    timing_root = timing_root.parent
sys.path.insert(0, str(timing_root))
timing_dir, timing_metrics, timing_models, timing_inputs = load_latency_inputs(timing_root)
BATCH_ROUNDS = 31  # Tăng số lượt nếu muốn đo kỹ hơn.
order_seed = 42
timing_samples = measure_prediction_latency(timing_models, timing_inputs, BATCH_ROUNDS, seed=order_seed)
timing_summary = summarize_prediction_latency(timing_samples, timing_metrics)
timing_selected = json.loads((timing_dir / "decision.json").read_text(encoding="utf-8"))["selected_method"]
timing_samples.to_csv(timing_dir / "latency_samples.csv", index=False)
timing_summary.to_csv(timing_dir / "latency_summary.csv")
timing_metadata = {
    "measured_utc": datetime.now(timezone.utc).isoformat(),
    "system": platform.system(),
    "machine": platform.machine(),
    "logical_cpus": os.cpu_count(),
    "python": platform.python_version(),
    "batch_rounds": BATCH_ROUNDS,
    "batch_size": len(timing_inputs),
    "single_calls_per_model": len(timing_inputs),
    "warmup_rounds_per_mode": 3,
    "order_seed": order_seed,
}
(timing_dir / "latency_metadata.json").write_text(json.dumps(timing_metadata, indent=2), encoding="utf-8")
# %% compare-timing
comparison_columns = {
    "nodes": "Số nút", "accuracy": "Accuracy (%)", "macro_f1": "Macro-F1 (%)",
    "fit_seconds": "Thời gian dựng cây (s)",
    "single_median_ms": "1 món · trung vị (ms)", "single_p95_ms": "1 món · p95 (ms)",
    "batch_median_ms": "Lô · trung vị (ms)", "batch_p95_ms": "Lô · p95 (ms)",
    "batch_recipes_per_second": "Thông lượng (món/s)", "batch_speedup": "Tốc độ lô so với cây gốc (×)",
}
timing_table = timing_summary[list(comparison_columns)].copy()
timing_table[["accuracy", "macro_f1"]] *= 100
display(timing_table.rename(columns=comparison_columns).round(4))
with BytesIO() as latency_png:
    plot_prediction_latency(timing_summary, timing_selected, len(timing_inputs)).savefig(
        latency_png, format="png", dpi=150, facecolor="white"
    )
    display(Image(data=latency_png.getvalue()))
print("Đo trên", timing_metadata["system"], timing_metadata["machine"], "· Python", timing_metadata["python"])
print("Thời điểm đo (UTC):", timing_metadata["measured_utc"])
print("Chi tiết từng lần đo: outputs/pruning_study/latency_samples.csv")
