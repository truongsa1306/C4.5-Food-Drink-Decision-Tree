# %% [markdown]
# ### 6.4 · Đối chiếu sau huấn luyện — kết quả có phụ thuộc vào các bộ số trùng?
# Giữ nguyên người chấm và bộ câu hỏi ở mỗi lượt, tức giữ nguyên tất cả các mẫu outer validation.
# Nếu cùng X xuất hiện ở nhiều phía, ưu tiên giữ ở outer rồi inner rồi grow. Các món cùng phía vẫn được giữ.
# Đây là thí nghiệm phụ. Tập test không tham gia quyết định bỏ dòng hay chọn phương pháp.

# %% verify
def verify_roles(expected, logged):
    cols = ["Class", "role"]
    pd.testing.assert_frame_equal(expected.set_index("RecipeId")[cols].sort_index(),
                                  logged.set_index("RecipeId")[cols].sort_index())

# %% verify-call
verify_roles(audit_final, pd.read_csv(OUT / "final_partitions.csv"))
logged_cv = pd.read_csv(OUT / "cv_partitions.csv").groupby(["repeat", "fold"])
assert set(audit_cv) == set(logged_cv.groups)
for key, logged in logged_cv:
    verify_roles(audit_cv[key], logged)
print("Đã đối chiếu từng mã, nhãn và vai trò ở", len(audit_cv), "lượt CV và lần học cuối.")

# %% paired
def fit_check(grow, inner):
    return fit_families(grow[FEATURES], grow.Class.to_numpy(),
                        inner[FEATURES], inner.Class.to_numpy())

# %% compare
def sensitivity_cv(rounds):
    rows, exclusions = [], []
    for (repeat, fold), frame in rounds.items():
        g, i, v = separate_inputs(frame)
        assert not (set(g.x_id) & set(i.x_id) or (set(g.x_id) | set(i.x_id)) & set(v.x_id))
        removed_g = sorted(set(frame.loc[frame.role.eq("grow"), "RecipeId"]) - set(g.RecipeId))
        removed_i = sorted(set(frame.loc[frame.role.eq("inner_validation"), "RecipeId"]) - set(i.RecipeId))
        exclusions.append([repeat, fold, removed_g, removed_i, len(v)])
        trees, _, _ = fit_check(g, i)
        for name, tree in trees.items():
            score = score_model(tree, v[FEATURES], v.Class.to_numpy())[0]
            rows.append([repeat, fold, name, score["macro_f1"], score["nodes"]])
    return (pd.DataFrame(rows, columns=["repeat", "fold", "method", "macro_f1", "nodes"]),
            pd.DataFrame(exclusions, columns=["Lặp", "Fold", "Tạm bỏ ở grow", "Tạm bỏ ở inner", "Giữ ở outer"]))

# %% compare-output
controlled_cv, exclusions = sensitivity_cv(audit_cv)
display(exclusions)
original_cv = pd.read_csv(OUT / "cv_scores.csv")
keys = ["repeat", "fold", "method"]
assert set(map(tuple, original_cv[keys].values)) == set(map(tuple, controlled_cv[keys].values))
paired_cv = original_cv[keys + ["macro_f1", "nodes"]].merge(
    controlled_cv, on=keys, validate="one_to_one", suffixes=("_original", "_check"))
means = paired_cv.groupby("method").mean().reset_index()
def rank_check(mode):
    return means.sort_values(["macro_f1_" + mode, "nodes_" + mode, "method"],
                             ascending=[False, True, True]).iloc[0].method
assert rank_check("original") == decision["selected_method"]
check_choice = rank_check("check")
comparison = means.set_index("method")[["macro_f1_original", "macro_f1_check"]].mul(100)
comparison.columns = ["Macro-F1 gốc (%)", "Đối chiếu (%)"]
comparison["Chênh lệch (điểm %)"] = comparison.iloc[:, 1] - comparison.iloc[:, 0]
display(comparison.sort_values("Macro-F1 gốc (%)", ascending=False).round(5))
print("Phương pháp gốc", decision["selected_method"], "· Sau đối chiếu", check_choice)

# %% [markdown]
# **So từng dự đoán trên test.** Chỉ tách X giữa grow và inner của tập development.
# So nhãn dự đoán cũ và mới theo RecipeId để phát hiện cả trường hợp số đúng bằng nhau nhưng sai ở các món khác nhau.

# %% final-check
def sensitivity_test(dev_frame, test_frame, prediction_file):
    g, i, _ = separate_inputs(dev_frame)
    print("Số dòng grow", dev_frame.role.eq("grow").sum(), "→", len(g), "· Inner", len(i), "· Test", len(test_frame))
    print("Mã tạm bỏ ở lần học cuối", sorted(set(dev_frame.RecipeId) - set(g.RecipeId) - set(i.RecipeId)))
    trees, _, info = fit_check(g, i)
    reference = pd.read_csv(prediction_file).set_index("RecipeId", verify_integrity=True).loc[test_frame.RecipeId]
    truth = test_frame.Class.to_numpy()
    assert np.array_equal(reference.Class.to_numpy(), truth)
    rows = []
    for name, tree in trees.items():
        old = reference["pred::" + name].to_numpy()
        score, new, *_ = score_model(tree, test_frame[FEATURES], truth)
        rows.append([name, int((old != new).sum()), int((truth == new).sum()),
                     score["accuracy"]*100, score["macro_f1"]*100, score["nodes"]])
    return pd.DataFrame(rows, columns=["Phương pháp", "Đổi dự đoán", "Đúng", "Accuracy (%)",
                                       "Macro-F1 (%)", "Số nút"]), info

# %% final-check-output
matched_test, check_info = sensitivity_test(audit_dev, audit_test, OUT / "heldout_predictions.csv")
display(matched_test.round(5))
print("Tham số sau đối chiếu", check_choice, check_info[check_choice]["parameters"])
print("Số nhãn dự đoán thay đổi của phương pháp đã chọn ban đầu",
      matched_test.set_index("Phương pháp").loc[decision["selected_method"], "Đổi dự đoán"])

# %% [markdown]
# Kết quả chỉ đo ảnh hưởng của các bộ 12 số **khớp chính xác** trong lần chạy này.
# Hai công thức viết khác nhau nhưng gần giống vẫn có thể lọt qua. Nhãn dự đoán giữ nguyên cũng chưa
# bảo đảm điểm xác suất tại lá giống nhau. Test đã từng được sử dụng ở các phiên bản trước của đồ án.
