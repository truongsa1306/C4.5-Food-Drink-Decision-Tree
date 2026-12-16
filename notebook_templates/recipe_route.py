# %% [markdown]
# ### Thêm một món và theo dõi đường đi đến lá
# Cây đã học xong. Thử một món chỉ gọi dự đoán, không đưa món đó vào tập huấn luyện. Tên món và nhãn đối chiếu chỉ dùng để xem kết quả.
# Mỗi dòng dưới đây ứng với một nút thật. Đường màu cam là nhánh được chọn. Với đường đi dài, hình tiếp theo bắt đầu từ nút cuối của hình trước. Bảng bên dưới ghi đủ mã nút đến tận lá.
# %% trace-decision
def theo_doi_mon(cay, ten_mon, du_lieu, nhan_that=None):
    """Dùng đúng 12 giá trị hợp lệ. Không đưa tên món, RecipeId hoặc nhãn vào cây."""
    gia_tri, loi = validate_demo_input(du_lieu)
    if nhan_that not in (None, '', *cay.classes_): loi['Class'] = 'Nhãn đối chiếu không có trong bốn lớp.'
    if loi:
        print("Chưa dự đoán. Hãy sửa các trường sau.")
        for thong_bao in loi.values(): print("-", thong_bao)
        return None
    X_mon = pd.DataFrame([gia_tri], columns=cay.feature_names_)
    du_doan = str(cay.predict(X_mon)[0])
    giai_thich = cay.explain(gia_tri)
    nut, cac_nut, buoc = cay.root, [cay.root.node_id], []
    for nhanh in giai_thich["path"]:
        assert nut.node_id == nhanh["node"] and not nhanh.get("missing_routed", False)
        cot = nut.feature
        so = gia_tri[cot]
        trai = so <= nut.threshold
        tiep = nut.left if trai else nut.right
        phep = "≤" if trai else ">"
        ten, don_vi, _ = DEMO_FIELDS[cot]
        buoc.append({"Bước":len(buoc)+1, "Nút":nut.node_id, "Thuộc tính":f"{ten} ({don_vi})",
                     "So sánh":f"{so_chinh_xac(so)} {phep} {so_chinh_xac(nut.threshold)}",
                     "Rẽ":"Trái" if trai else "Phải", "Đến nút":tiep.node_id,
                     "Mẫu đi qua":f"{tiep.n_samples:g} / {nut.n_samples:g}"})
        nut = tiep
        cac_nut.append(nut.node_id)
    assert nut.is_leaf and du_doan == nut.prediction == giai_thich["prediction"]
    if "leaves" in giai_thich: assert [l["node"] for l in giai_thich["leaves"]] == [nut.node_id]
    print(ten_mon, "→", du_doan)
    display(pd.DataFrame([{"Thuộc tính":DEMO_FIELDS[k][0], "Đơn vị":DEMO_FIELDS[k][1],
                           "Giá trị":gia_tri[k]} for k in cay.feature_names_]))
    ve_cay(cay,"Đường đi của món qua các nút đầu tiên", duong_di=cac_nut)
    for bac in range(3, len(cac_nut)-1, 3):
        ve_cay(cay, f"Đi tiếp từ {cac_nut[bac]}  ·  nhánh màu cam dẫn tới lá",
               goc=cac_nut[bac], duong_di=cac_nut[bac:])
    if buoc: display(pd.DataFrame(buoc).set_index("Bước"))
    print(" → ".join(cac_nut))
    dem = nut.class_counts
    phan_bo = pd.DataFrame({"Lớp":cay.classes_,"Mẫu huấn luyện tại lá":[dem.get(k,0) for k in cay.classes_],
                            "Tỷ lệ tại lá (%)":cay.predict_proba(X_mon)[0]*100})
    display(phan_bo.round(2))
    print(f"Lá {nut.node_id} có {dem[du_doan]:g}/{nut.n_samples:g} mẫu thuộc {du_doan} "
          f"({dem[du_doan]/nut.n_samples:.2%}). Cây chọn lớp chiếm tỷ lệ cao nhất tại lá.")
    print("Tỷ lệ này mô tả các mẫu học ở lá, không phải độ chính xác trên tập kiểm tra.")
    if nhan_that:
        print(f"Nhãn đối chiếu: {nhan_that}.", "Dự đoán đúng." if nhan_that == du_doan else "Dự đoán sai.")
    else:
        print("Món tự nhập chưa có nhãn đối chiếu.")
    return {"prediction":du_doan, "path":buoc, "leaf":nut.node_id, "nodes":cac_nut}
# %% [markdown]
# #### Thử một công thức Food.com
# Đổi `ma_mon` để tra công thức khác trong mẫu. Đọc từng dòng từ trên xuống, chẳng hạn **0 ≤ 9,1** nghĩa là món có 0 g đạm, nên cây đi sang trái.
# %% trace-real
ma_mon = 153963
du_lieu_mon = pd.read_csv(ROOT / "data/processed/food_model_sample.csv").set_index("RecipeId", verify_integrity=True)
if ma_mon not in du_lieu_mon.index:
    print("Không tìm thấy mã trong mẫu. Ví dụ các mã hiện có:", du_lieu_mon.index[:5].tolist())
else:
    mon_goc = du_lieu_mon.loc[ma_mon]
    ket_qua_that = theo_doi_mon(cay, mon_goc["Name"], mon_goc[FEATURES].to_dict(), mon_goc["Class"])
# %% [markdown]
# #### Tự nhập món mới ngay trong notebook
# Thay tên và 12 số trong ô dưới rồi bấm **Shift+Enter**. Ví dụ dùng các số của Coffee Royal, mã 153963, và đổi riêng ProteinContent từ 0 thành 12 g để quan sát nhánh đầu tiên đổi hướng. Đây là thử nghiệm thay đổi đầu vào, không dùng để tính điểm báo cáo.
# %% submit-dish
ten_mon = "Món tự nhập"
mon_moi = {
    "Calories": 99.9,             # kcal
    "FatContent": 0,             # chất béo (g)
    "SaturatedFatContent": 0,    # chất béo bão hòa (g)
    "CholesterolContent": 0,     # mg
    "SodiumContent": 0.3,        # natri (mg)
    "CarbohydrateContent": 4.2,  # g
    "FiberContent": 0,           # chất xơ (g)
    "SugarContent": 4.2,         # đường (g)
    "ProteinContent": 12,        # g, đã đổi từ 0 thành 12 để thử nhánh khác
    "PrepMinutes": 5,
    "CookMinutes": 5,
    "RecipeServings": 1          # số khẩu phần, phải lớn hơn 0
}
ket_qua_moi = theo_doi_mon(cay, ten_mon, mon_moi)
# %% [markdown]
# #### Thử đầu vào sai
# Nếu số khẩu phần bằng 0, hàm báo lỗi trước khi đưa món vào cây.
# %% invalid-dish
thu_loi = theo_doi_mon(cay, "Kiểm tra nhập sai", {**mon_moi, "RecipeServings": 0})
assert thu_loi is None
