# %% [markdown]
# ### Xem món vừa nhập trên giao diện đi qua cây
# Mở giao diện từ notebook này, dự đoán một món rồi quay lại chạy ô dưới. Mỗi lần thử món mới chỉ cần chạy lại ô này. Khi chưa có lịch sử, ô dùng Coffee Royal để minh họa.
# %% show-current-route
if demo_ui["history"]:
    lan_thu = demo_ui["history"][-1]
    cay_da_dung = demo_context["models"][lan_thu["model"]]
    print(DEMO_MODELS[lan_thu["model"]][0])
    vet = theo_doi_mon(cay_da_dung, lan_thu["name"] or "Món vừa nhập", lan_thu["raw"], lan_thu["true_label"])
    if vet: assert vet["prediction"] == lan_thu["result"]["prediction"]
else:
    print("Chưa nhận món từ giao diện. Dưới đây là ví dụ có sẵn trong dữ liệu.")
    vi_du = demo_context["holdout"]
    vi_du = vi_du.loc[vi_du.RecipeId.eq(153963)].iloc[0] if vi_du.RecipeId.eq(153963).any() else vi_du.iloc[0]
    vet = theo_doi_mon(demo_context["models"].get("pruned", demo_context["models"]["unpruned"]),
                       vi_du["Name"], vi_du[FEATURES], vi_du["Class"])
