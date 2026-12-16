"""The six slide stages, with real before/after records and no fitted-data leakage."""
from pathlib import Path
import numpy as np
import pandas as pd
from .data import CLASS_MAP, CLASS_ORDER, FEATURES, NUTRIENTS, SOURCE_COLUMNS, DATA_DICTIONARY

STAGE_NAMES = ["Cleaning", "Integration", "Transformation", "Feature engineering & selection", "Reduction", "Splitting"]


def prepare_food_data(raw_csv, project_root, max_per_class=500, random_state=42):
    if max_per_class < 1:
        raise ValueError("max_per_class must be positive")
    root, raw_csv = Path(project_root), Path(raw_csv)  # đường dẫn thư mục gốc và file  nguồn
    tables, processed = root / "outputs/tables", root / "data/processed"  # thư mục lưu bảng audit và dữ liệu đã xử lý
    tables.mkdir(parents=True, exist_ok=True)  # tạo thư mục nếu chưa tồn tại
    processed.mkdir(parents=True, exist_ok=True)  # tạo thư mục nếu chưa tồn tại
    header = pd.read_csv(raw_csv, nrows=0).columns.tolist()  # đọc header để kiểm tra cột của nguồn
    if set(SOURCE_COLUMNS) - set(header):
        raise ValueError("Food.com CSV is missing required columns")  # kiểm tra cột nguồn có đầy đủ không
    raw = pd.read_csv(raw_csv, usecols=SOURCE_COLUMNS, low_memory=False)  # đọc dữ liệu nguồn, chỉ lấy cột cần thiết
    missing = raw.isna().sum().rename("missing_count").to_frame()  # đếm số giá trị thiếu cho từng cột
    missing["missing_percent"] = missing.missing_count / len(raw) * 100  # tính phần trăm giá trị thiếu
    missing.to_csv(tables / "missingness_source_columns.csv", index_label="column")  # ghi bảng missingness cho từng cột nguồn
    # Define the task before the six stages. Out-of-scope categories are NOT dirt.
    categories = raw.RecipeCategory.astype("string").str.strip()  # chuẩn hóa cột RecipeCategory thành string và loại bỏ khoảng trắng thừa
    scope = raw.loc[categories.isin(CLASS_MAP)].copy()  # lọc ra các dòng thuộc các category trong CLASS_MAP, tạo bản sao để xử lý
    pd.DataFrame([{"source_rows": len(raw), "source_columns": len(header), "scope_rows": len(scope),
        "out_of_scope_rows": len(raw)-len(scope), "reason": "Bài toán chỉ nghiên cứu bốn category đã chọn; không coi category khác là dữ liệu bẩn."}]).to_csv(tables / "preprocessing_scope.csv", index=False)
    source_counts = categories.loc[scope.index].map(CLASS_MAP).value_counts().reindex(CLASS_ORDER, fill_value=0)
    source_counts.rename_axis("Class").reset_index(name="source_category_rows").to_csv(tables / "source_class_counts.csv", index=False)
    audits, snapshots = [], []
    trace_ids = set(scope.head(3).RecipeId) | {153963}

    def record(step, before, after, detail):
        audits.append({"step": step, "name": STAGE_NAMES[step-1], "rows_before": len(before),
            "rows_after": len(after), "rows_removed": len(before)-len(after),
            "columns_before": len(before.columns), "columns_after": len(after.columns), "detail": detail})
        for phase, frame in [("before", before), ("after", after)]:
            ids = set(frame.head(3).RecipeId) | trace_ids
            preview = frame.loc[frame.RecipeId.isin(ids)].head(15).copy()
            preview.insert(0, "phase", phase)
            preview.insert(0, "stage_name", STAGE_NAMES[step-1])
            preview.insert(0, "step", step)
            snapshots.append(preview)

    # 1. Cleaning: parse temporary probes to detect invalid raw values. Source
    # values are kept for before/after trace; numeric conversion is stage 3.
    probes = scope[NUTRIENTS].apply(pd.to_numeric, errors="coerce")  # chuyển đổi các cột dinh dưỡng sang số, lỗi sẽ trở thành NaN
    probes["PrepMinutes"] = pd.to_timedelta(scope.PrepTime, errors="coerce").dt.total_seconds()/60  # chuyển đổi PrepTime sang phút, lỗi sẽ trở thành NaN
    probes["CookMinutes"] = pd.to_timedelta(scope.CookTime, errors="coerce").dt.total_seconds()/60  # chuyển đổi CookTime sang phút, lỗi sẽ trở thành NaN
    flags = pd.DataFrame({"duplicate_id": scope.RecipeId.duplicated(keep="first"),  # cờ cho các dòng có RecipeId trùng lặp, giữ dòng đầu tiên
        "missing_id": scope.RecipeId.isna(),
        "missing_or_unparseable": probes[FEATURES].isna().any(axis=1),
        "infinite": np.isinf(probes[FEATURES]).any(axis=1),
        "negative": probes[FEATURES].lt(0).any(axis=1),
        "invalid_servings": probes.RecipeServings.le(0)}, index=scope.index)
    invalid = flags.any(axis=1)
    cleaned = scope.loc[~invalid].copy()
    cleaned["Name"] = cleaned.Name.astype("string").str.strip()
    cleaned["RecipeCategory"] = cleaned.RecipeCategory.astype("string").str.strip()
    trace_ids |= set(cleaned.head(3).RecipeId)
    rejected = scope.loc[invalid].head(20).join(flags)
    rejected.to_csv(tables / "cleaning_rejected_examples.csv", index=False)
    flags.sum().rename_axis("reason").reset_index(name="flagged_rows").to_csv(tables / "cleaning_reason_counts.csv", index=False)
    record(1, scope, cleaned, "Chuẩn hóa khoảng trắng; bỏ RecipeId trùng/thiếu, feature thiếu hoặc không parse được, vô cực, số âm, khẩu phần <= 0. Cờ lỗi có thể chồng lấp. Không cắt ngọn outlier chỉ vì giá trị lớn; không điền bằng thống kê toàn dữ liệu.")

    # 2. Integration: a single source file. The actual join adds the controlled
    # category dictionary; do not pretend an external dataset was integrated.
    mapping = pd.DataFrame(CLASS_MAP.items(), columns=["RecipeCategory", "Class"])
    integrated = cleaned.merge(mapping, on="RecipeCategory", how="left", validate="many_to_one", sort=False)
    if len(integrated) != len(cleaned) or integrated.Class.isna().any():
        raise ValueError("Category integration changed cardinality or lost a label")
    record(2, cleaned, integrated, "Chỉ có một CSV nguồn. Ghép bảng ánh xạ 4 category -> Class bằng RecipeCategory, kiểm tra many-to-one và không tăng/mất dòng. Không giả định đã tích hợp reviews hay nguồn bên ngoài.")

    # 3. Transformation: deterministic units/types, no fitted normalization.
    transformed = integrated.copy()
    for column in NUTRIENTS:
        transformed[column] = pd.to_numeric(transformed[column], errors="raise")
    transformed["PrepMinutes"] = pd.to_timedelta(transformed.PrepTime).dt.total_seconds()/60
    transformed["CookMinutes"] = pd.to_timedelta(transformed.CookTime).dt.total_seconds()/60
    record(3, integrated, transformed, "Đổi ISO-8601 PrepTime/CookTime sang phút; đổi trường dinh dưỡng và khẩu phần sang số. Cây dùng thứ tự/ngưỡng nên không cần chuẩn hóa z-score. Giữ cột nguồn để đối chiếu.")

    # 4. Feature engineering and fixed, domain-driven selection before split.
    engineered = transformed.copy()
    engineered["TotalMinutes_candidate"] = engineered.PrepMinutes + engineered.CookMinutes
    decisions = [{"feature": f, "selected": True, "reason": "Thuộc tính số đầu vào; định nghĩa cố định, không dựa nhãn test"} for f in FEATURES]
    decisions += [{"feature": "TotalMinutes_candidate", "selected": False, "reason": "Tổng chính xác PrepMinutes + CookMinutes; ứng viên suy ra, giữ hai thời gian gốc để giải thích"},
        {"feature": "RecipeCategory/Class", "selected": False, "reason": "Nguồn tạo nhãn/nhãn; đưa vào X gây rò rỉ"},
        {"feature": "RecipeId/Name", "selected": False, "reason": "Chỉ dùng truy vết, không học quy tắc theo mã hoặc tên"}]
    pd.DataFrame(decisions).to_csv(tables / "feature_selection_decisions.csv", index=False)
    record(4, transformed, engineered, "Tạo ứng viên TotalMinutes = PrepMinutes + CookMinutes. Chọn cố định 12 feature theo nội dung và yêu cầu cây; loại nhãn/ID/tên. Chưa dùng kiểm định hoặc importance trên toàn dữ liệu để chọn feature; kiểm tra định lượng chỉ làm trên grow sau splitting.")

    # 5. Reduction: remove unused columns, preserve full clean cohort, sample.
    eligible = engineered[["RecipeId", "Name", "RecipeCategory", "Class", *FEATURES]].sort_values("RecipeId", kind="mergesort").reset_index(drop=True)
    eligible.to_csv(processed / "food_cleaned.csv", index=False)
    counts = eligible.Class.value_counts().reindex(CLASS_ORDER, fill_value=0).rename_axis("Class").reset_index(name="eligible_rows")
    counts.to_csv(tables / "eligible_class_counts.csv", index=False)
    picked = [group.sample(n=min(max_per_class, len(group)), random_state=random_state)
              for label in CLASS_ORDER if len(group := eligible.loc[eligible.Class.eq(label)])]
    if not picked:
        raise ValueError("No valid Food.com rows")
    sample = pd.concat(picked, ignore_index=True).sample(frac=1, random_state=random_state).reset_index(drop=True)
    sample.to_csv(processed / "food_model_sample.csv", index=False)
    record(5, engineered, sample, f"Giảm cột về 12 feature + metadata; lấy tối đa {max_per_class} mẫu/lớp, seed={random_state}. Giữ cohort đầy đủ trong food_cleaned.csv. Không dùng PCA/LDA; mẫu cân bằng không phản ánh tỷ lệ lớp ngoài đời.")

    # 6. Splitting: deterministic stratification and explicit row identities.
    from .validation_selection import make_partitions
    parts = make_partitions(sample.Class.to_numpy(), random_state)
    split = sample.copy()
    split["Partition"] = ""
    for role in ["development", "test"]:
        split.loc[parts[role], "Partition"] = role
    if split.Partition.eq("").any() or split.RecipeId.duplicated().any():
        raise ValueError("Non-disjoint or incomplete split")
    split[["RecipeId", "Class", "Partition"]].to_csv(processed / "food_splits.csv", index=False)
    record(6, sample, split, "Chia phân tầng: test 20%; development 80%. CV nghiên cứu chỉ chạy trong development, các tập grow/inner-validation/outer-validation được ghi riêng theo từng fold. Cùng RecipeId chỉ ở một tập trong mỗi lượt. Không fit scaler, imputer hoặc chọn feature học từ dữ liệu trước split.")
    train = sample.iloc[parts["grow"]][FEATURES]
    train.describe().T.to_csv(tables / "grow_feature_statistics.csv", index_label="feature")
    train.corr().to_csv(tables / "grow_feature_correlations.csv", index_label="feature")
    sample.Class.value_counts().reindex(CLASS_ORDER, fill_value=0).rename_axis("Class").reset_index(name="model_sample_rows").to_csv(tables / "model_sample_class_counts.csv", index=False)
    pd.DataFrame(DATA_DICTIONARY, columns=["column", "meaning", "unit_or_origin", "model_role"]).to_csv(tables / "data_dictionary.csv", index=False)
    audit = pd.DataFrame(audits)
    audit.to_csv(tables / "preprocessing_audit.csv", index=False)
    snapshots = pd.concat(snapshots, ignore_index=True, sort=False)
    snapshots.to_csv(tables / "preprocessing_before_after.csv", index=False)
    snapshots.loc[snapshots.phase.eq("after")].to_csv(tables / "preprocessing_stage_examples.csv", index=False)
    return sample, audit, counts
