# %% [markdown]
# ## Demo nhanh bảy cây ngay trong notebook 00
# Chạy riêng ô dưới để so sánh cùng một món ngay cả khi vừa mở lại Jupyter. Ô này dùng các cây đã huấn luyện trong project. Đổi `ma_thu` hoặc `cay_thu` rồi nhấn Shift+Enter. Mã 169872 cho thấy MEP sửa một dự đoán sai. Với 356053, cả cây gốc và MEP đều sai. Mã 153963 là Coffee Royal.
# %% compare-one-recipe
ma_thu = 169872
cay_thu = "MEP"  # Unpruned, Pre-pruning, REP, PEP, EBP, CCP hoặc MEP

def so_sanh_mot_mon(ma, phuong_an):
    from pathlib import Path
    import sys, pickle
    import pandas as pd
    from IPython.display import display
    root = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "run.py").is_file()), None)
    if root is None:
        print("Mở notebook trong thư mục project có run.py.")
        return
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    study = root / "outputs/pruning_study"
    labels = pd.read_csv(study / "heldout_predictions.csv").set_index("RecipeId")
    methods = pd.read_csv(study / "test_metrics.csv").method.tolist()
    if phuong_an not in methods or ma not in labels.index:
        print("Chọn một cây trong", methods, "và mã thuộc tập kiểm tra, ví dụ", labels.index[:4].tolist())
        return
    sample = pd.read_csv(root / "data/processed/food_model_sample.csv").set_index("RecipeId")
    recipe = sample.loc[ma]
    rows, route = [], []
    for method in methods:
        filename = method.lower().replace("-", "_") + ".pkl"
        with (study / "models" / filename).open("rb") as f:
            tree = pickle.load(f)
        x = recipe[tree.feature_names_].to_dict()
        result = tree.explain(x)
        predicted = result["prediction"]
        if predicted != labels.loc[ma, "pred::" + method]:
            raise ValueError(f"Dự đoán {method} không khớp thí nghiệm đã lưu.")
        rows.append([method, tree.stats()["nodes"], len(result["path"]), predicted,
                     "Đúng" if predicted == recipe.Class else "Sai"])
        if method == phuong_an:
            for step in result["path"]:
                route.append([step["node"], step["feature"], x[step["feature"]], step["rule"]])
    print(f"{recipe.Name} · RecipeId {ma} · Nhãn Food.com {recipe.Class}")
    display(pd.DataFrame(rows, columns=["Cây", "Tổng nút", "Số điều kiện đã xét", "Dự đoán", "Kết quả"]))
    print("Đường đi trên cây", phuong_an)
    display(pd.DataFrame(route, columns=["Nút", "Thuộc tính", "Giá trị của món", "Nhánh đã chọn"]))


so_sanh_mot_mon(ma_thu, cay_thu)
