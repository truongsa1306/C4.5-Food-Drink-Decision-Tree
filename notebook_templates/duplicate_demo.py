# %% [markdown]
# ### 1.1 · Một mã công thức có xuất hiện nhiều lần?
# Mỗi dòng đại diện cho một công thức Food.com. Đếm từng mã **RecipeId** trước và sau khi lọc.
# Với một mã xuất hiện ba lần, cột cuối ghi hai lần lặp. Mã bị thiếu được đếm riêng.

# %% identities
id_check = pd.DataFrame.from_dict({name: identity_counts(frame) for name, frame in
    [("Nguồn", raw), ("Bốn nhóm món", scope), ("Sau Cleaning", cleaned)]}, orient="index")
display(id_check)
print("Dòng bị loại vì có ít nhất một cờ lỗi", int(invalid.sum()))
print("Trong đó có cờ trùng RecipeId", int(flags.duplicate_id.sum()))
print("Dòng gặp nhiều cờ cùng lúc", int(flags.sum(axis=1).gt(1).sum()))

# %% [markdown]
# ### 1.2 · Hai món có thể giống cả 12 đầu vào không?
# So sánh chính xác 9 số dinh dưỡng, phút chuẩn bị, phút nấu và số khẩu phần. Dùng bản tạm đã đổi đơn vị
# để kiểm tra, giữ nguyên các cột nguồn. Không ghép mã, tên hay nhãn vào khóa so sánh.
# Một nhóm có ba món sẽ đóng góp ba dòng trong nhóm và hai lần lặp sau dòng đầu.

# %% features
audit_clean = cleaned[["RecipeId", "Name", "RecipeCategory"]].join(probes.loc[cleaned.index, FEATURES])
display(pd.DataFrame([input_counts(audit_clean)], index=["Sau Cleaning"]).T)
n_labels = audit_clean.groupby(FEATURES, sort=False).RecipeCategory.transform("nunique")
conflicts = audit_clean.loc[n_labels.gt(1)]
if not conflicts.empty:
    anchor = conflicts.loc[conflicts.RecipeId.eq(60398)]
    row = (anchor if not anchor.empty else conflicts).iloc[0]
    pair = conflicts.loc[conflicts[FEATURES].eq(row[FEATURES]).all(axis=1)]
    display(pair[["RecipeId", "Name", "RecipeCategory"]].reset_index(drop=True))
    display(pair.set_index("RecipeId")[FEATURES].T)
    print("Cùng đầu vào, khác nhãn. Nếu chỉ thấy 12 số này, cây sẽ đi cùng một đường.")
else:
    print("Không có nhóm cùng 12 số nhưng khác nhãn.")

# %% [markdown]
# ### 1.3 · Đối chiếu nội dung công thức
# Đọc thêm nguyên liệu, định lượng và hướng dẫn. Chuẩn hóa Unicode, chữ hoa/thường và khoảng trắng,
# giữ nguyên thứ tự nguyên liệu. Chỉ so sánh khi đủ ba trường. Đây là phép kiểm tra riêng với 12 số ở trên.
# Khớp nội dung là dấu hiệu để xem xét nguồn gốc. Không tự động xóa các mã khác nhau.

# %% contents
audit_text = recipe_text(raw_csv, cleaned.RecipeId)
if audit_text is not None:
    display(pd.DataFrame([text_counts(audit_text)], index=["Sau Cleaning"]))
    if not conflicts.empty:
        display(pair[["RecipeId", "Name"]].merge(audit_text, on="RecipeId", validate="one_to_one")
                [["RecipeId", "Name", "RecipeIngredientParts"]])
else:
    print("CSV thiếu trường văn bản. Chưa kiểm tra được nội dung công thức.")
print("Sau đối chiếu vẫn giữ", len(cleaned), "dòng. Các cột dùng kiểm tra không đưa vào cây.")

# %% [markdown]
# ### 6.1 · Kiểm tra lại trên mẫu thực sự đưa vào mô hình
# **X** là bộ 12 số mà cây nhìn thấy. Mỗi bộ số được gán một mã tạm x_id chỉ để đếm.
# Đọc lại đúng CSV mà nghiên cứu cắt tỉa sử dụng. Xem từng cặp, vai trò và nguyên liệu để giải thích
# vì sao giống số liệu vẫn có thể là hai công thức khác nhau.

# %% sample
audit_sample = pd.read_csv(processed / "food_model_sample.csv")
pd.testing.assert_frame_equal(audit_sample, sample, check_dtype=False)
display(pd.DataFrame([identity_counts(audit_sample)], index=["Mẫu mô hình"]))
display(pd.DataFrame([input_counts(audit_clean), input_counts(audit_sample)],
                     index=["Sau Cleaning", "Mẫu mô hình"]).T)
if audit_text is not None:
    sample_text = audit_text.loc[audit_text.RecipeId.isin(audit_sample.RecipeId)]
    display(pd.DataFrame([text_counts(sample_text)], index=["Mẫu mô hình"]))
audit_sample["x_id"] = audit_sample.groupby(FEATURES, sort=False).ngroup()
audit_final, audit_cv = audit_partitions(audit_sample, random_state, int(os.getenv("C45_FOLDS", "5")))
matches = audit_final.loc[audit_final.x_id.duplicated(keep=False)].sort_values(["x_id", "RecipeId"])
display(matches[["x_id", "RecipeId", "Name", "Class", "role"]].reset_index(drop=True))
if not matches.empty:
    display(matches.set_index("RecipeId")[FEATURES].T)
    if audit_text is not None:
        details = matches[["RecipeId", "Name"]].merge(sample_text, on="RecipeId", validate="one_to_one")
        with pd.option_context("display.max_colwidth", 170):
            display(details[["RecipeId", "RecipeIngredientParts", "RecipeIngredientQuantities"]])
            display(details[["RecipeId", "RecipeInstructions"]].assign(
                RecipeInstructions=details.RecipeInstructions.str.slice(0, 160)))

# %% [markdown]
# ### 6.2 · Hai phía của mỗi lần chia có chung dữ liệu nào?
# Development dùng để phát triển mô hình. Trong lần học cuối, grow dùng dựng cây và inner dùng chọn tham số.
# Test được giữ riêng. Đếm cả mã chung lẫn bộ số chung vì hai phép kiểm tra trả lời hai câu hỏi khác nhau.

# %% final
audit_dev = audit_final.loc[audit_final.role.ne("test")]
audit_test = audit_final.loc[audit_final.role.eq("test")]
audit_grow = audit_dev.loc[audit_dev.role.eq("grow")]
audit_inner = audit_dev.loc[audit_dev.role.eq("inner_validation")]
for name, subset in [("development", audit_dev), ("test", audit_test)]:
    assert set(split.loc[split.Partition.eq(name), "RecipeId"]) == set(subset.RecipeId)
boundary = pd.DataFrame([{"A / B": name, "Dòng A": len(a), "Dòng B": len(b), **split_overlap(a, b)}
    for name, a, b in [("Development / Test", audit_dev, audit_test),
                       ("Grow / Inner", audit_grow, audit_inner)]])
display(boundary)
assert boundary["Mã chung"].eq(0).all()
print("Mã bên grow có đầu vào khớp với inner",
      audit_grow.loc[audit_grow.x_id.isin(audit_inner.x_id), "RecipeId"].tolist())

# %% [markdown]
# ### 6.3 · Kiểm tra từng lượt cross-validation
# G là grow, I là inner và V là outer validation dùng chấm điểm. Mỗi lần lặp chia development
# thành các fold. Kiểm tra từng fold độc lập vì một công thức có thể đổi vai trò giữa các lượt.

# %% cv
def check_folds(rounds):
    rows = []
    for (repeat, fold), current in rounds.items():
        g, i, v = [current.loc[current.role.eq(role)]
                   for role in ["grow", "inner_validation", "outer_validation"]]
        gi, gv, iv = split_overlap(g, i), split_overlap(g, v), split_overlap(i, v)
        rows.append({"Lặp": repeat, "Fold": fold, "G": len(g), "I": len(i), "V": len(v),
                     "Mã chung": gi["Mã chung"] + gv["Mã chung"] + iv["Mã chung"],
                     "X G–I": gi["Bộ số chung"], "X G–V": gv["Bộ số chung"], "X I–V": iv["Bộ số chung"],
                     "Dòng V khớp G hoặc I": split_overlap(pd.concat([g, i]), v)["Dòng bên B khớp"]})
    return pd.DataFrame(rows)

# %% cv-output
overlaps = check_folds(audit_cv)
display(overlaps)
outer_matches = overlaps["Dòng V khớp G hoặc I"]
print("Lượt có X khớp giữa hai phía", outer_matches.gt(0).sum(), "/", len(overlaps))
print("Lượt dự đoán ngoài có X khớp", outer_matches.sum(), "/", overlaps.V.sum(),
      f"({100*outer_matches.sum()/overlaps.V.sum():.4f}%)")
print("Mẫu số đếm lượt dự đoán. Mỗi công thức development được chấm một lần trong mỗi lần lặp.")
if not matches.empty:
    positions = pd.DataFrame({key: frame.set_index("RecipeId").role.reindex(matches.RecipeId)
                              for key, frame in audit_cv.items()}).T
    positions.index.names = ["Lặp", "Fold"]
    display(positions.fillna("test").replace({"grow":"G", "inner_validation":"I", "outer_validation":"V"}))

# %% [markdown]
# **Cách đọc.** Trùng 12 số chưa chứng minh có sao chép. Nhóm giữ nguyên dữ liệu chính.
# Sau khi huấn luyện trong notebook 00, mục **6.4** đối chiếu các phân vùng này với nhật ký thực tế
# rồi thử tách các bộ số trùng để đo ảnh hưởng đến lựa chọn phương pháp và dự đoán.
