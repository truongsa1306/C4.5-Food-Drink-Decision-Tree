"""Read-only checks on recipe identities, recorded contents and split boundaries."""
import unicodedata
import pandas as pd

from .data import FEATURES
from .experiment import stratified_split_indices, stratified_kfold_indices


TEXT_FIELDS = ["RecipeIngredientParts", "RecipeIngredientQuantities", "RecipeInstructions"]


def identity_counts(frame):
    ids = frame["RecipeId"]
    return {"Dòng": len(frame), "Mã riêng": ids.nunique(), "Thiếu mã": ids.isna().sum(),
            "Lặp mã sau lần đầu": ids.dropna().duplicated().sum()}


def repeated_counts(frame, keys):
    sizes = frame.groupby(keys, sort=False, dropna=False).size()
    matches = sizes[sizes > 1]
    return {"Nhóm khớp": len(matches), "Dòng trong nhóm": int(matches.sum()),
            "Lặp sau dòng đầu": int(matches.sum() - len(matches))}


def input_counts(frame):
    # RecipeId, Name và nhãn không tham gia khóa so khớp.
    if frame[FEATURES].isna().any().any():
        raise ValueError("Cần đủ 12 số để so khớp chính xác")
    labels = frame.groupby(FEATURES, sort=False)["RecipeCategory"].nunique()
    return {"Dòng": len(frame), **repeated_counts(frame, FEATURES),
            "Nhóm khác nhãn": int((labels > 1).sum()),
            "Dòng có 9 số dinh dưỡng bằng 0": int(frame[FEATURES[:9]].eq(0).all(axis=1).sum())}


def recipe_text(raw_csv, ids):
    # Chỉ nạp văn bản để đối chiếu. Không đưa nội dung hoặc tác giả vào mô hình.
    cols = ["RecipeId", *TEXT_FIELDS]
    if not set(cols).issubset(pd.read_csv(raw_csv, nrows=0).columns):
        return None
    selected = set(ids)
    chunks = pd.read_csv(raw_csv, usecols=cols, chunksize=10000, keep_default_na=False)
    records = pd.concat([c.loc[c.RecipeId.isin(selected)].copy() for c in chunks],
                        ignore_index=True).drop_duplicates("RecipeId", keep="first")
    if set(records.RecipeId) != selected:
        raise ValueError("Thiếu mã khi nối nội dung công thức")
    return records


def text_counts(records):
    def normalize(value):
        return " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    text = records[TEXT_FIELDS].fillna("").apply(lambda column: column.map(normalize))
    valid = text.loc[~text.isin(["", "na"]).any(axis=1)]
    return {"Thiếu văn bản": len(text)-len(valid), "Đủ 3 trường": len(valid),
            **repeated_counts(valid, TEXT_FIELDS)}


def audit_partitions(frame, seed, folds):
    """Dựng lại các vai trò của pruning_study trước khi học, không đọc kết quả cũ."""
    if frame.RecipeId.isna().any() or not frame.RecipeId.is_unique:
        raise ValueError("RecipeId phải duy nhất và đầy đủ")
    y = frame.Class.to_numpy(dtype=object)
    dev, test = stratified_split_indices(y, .2, seed)
    grow, inner = stratified_split_indices(y[dev], .2, seed + 204)
    final = frame.copy()
    final["role"] = "test"
    final.loc[final.index[dev[grow]], "role"] = "grow"
    final.loc[final.index[dev[inner]], "role"] = "inner_validation"
    if set(final.loc[final.role.eq("test"), "RecipeId"]) != set(frame.iloc[test].RecipeId):
        raise ValueError("Phân vùng test không khớp")
    rounds = {}
    for repeat, repeat_seed in enumerate((seed, seed + 95), 1):
        for fold, (train, valid) in enumerate(stratified_kfold_indices(y[dev], folds, repeat_seed), 1):
            g, i = stratified_split_indices(y[dev[train]], .2, repeat_seed + fold)
            roles = [("grow", dev[train[g]]), ("inner_validation", dev[train[i]]),
                     ("outer_validation", dev[valid])]
            current = pd.concat([frame.iloc[idx].assign(role=role) for role, idx in roles])
            if not current.RecipeId.is_unique or set(current.RecipeId) != set(frame.iloc[dev].RecipeId):
                raise ValueError("Có mã trùng, thiếu mã hoặc lẫn test trong lượt đánh giá")
            rounds[repeat, fold] = current
    return final, rounds


def split_overlap(a, b):
    ids = set(a.RecipeId).intersection(b.RecipeId)
    common = set(a.x_id).intersection(b.x_id)
    return {"Mã chung": len(ids), "Bộ số chung": len(common),
            "Dòng bên B khớp": int(b.x_id.isin(common).sum())}


def separate_inputs(frame):
    """Chỉ tạm loại ở phía học. Test không tham gia so khớp để sửa tập huấn luyện."""
    grow = frame.loc[frame.role.eq("grow")]
    inner = frame.loc[frame.role.eq("inner_validation")]
    outer = frame.loc[frame.role.eq("outer_validation")]
    g = grow.loc[~grow.x_id.isin(set(inner.x_id) | set(outer.x_id))]
    i = inner.loc[~inner.x_id.isin(outer.x_id)]
    return g, i, outer
