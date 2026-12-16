# %% show-learned-trees
phuong_phap = decision["selected_method"]
cay = demo_models[phuong_phap]
for ten_cay in dict.fromkeys(["Unpruned", phuong_phap]):
    mo_hinh = demo_models[ten_cay]
    mo_ta = "Cây trước hậu cắt tỉa" if ten_cay == "Unpruned" else "Cây được chọn bằng kiểm định chéo"
    ve_cay(mo_hinh, f"{mo_ta}  ·  {ten_cay}")
    # Dựng SVG ngay từ cây trong bộ nhớ để xem toàn bộ các tầng.
    svg = tree_svg(mo_hinh, path=None, title=f"{mo_ta} · {ten_cay}")
    display(HTML(f'<details><summary>Mở toàn bộ cây {ten_cay} và cuộn để xem từng nhánh</summary>'
                 f'<div style="overflow:auto;max-height:620px;max-width:100%">{svg}</div></details>'))
print("Chênh lệch số nút so với cây chưa hậu cắt tỉa:", cay.stats()["nodes"]-demo_models["Unpruned"].stats()["nodes"])
