# %% [markdown]
# ### Xem cây ngay sau khi huấn luyện
# Code bên dưới tự vẽ từ các nút của cây đang dùng. Nút và đường màu cam thay đổi theo 12 giá trị món vừa nhập.
# Mỗi ô cho biết câu hỏi tại nút và số mẫu học đi qua. Đi trái nếu giá trị **≤ ngưỡng**, sang phải nếu **> ngưỡng**. Ô xanh lá là lá dự đoán. Dấu **…** cho biết nhánh vẫn tiếp tục ở dưới. Dùng `ve_cay(cay, goc="...")` để phóng to cây con theo mã nút.
# %% draw-tree
import io
from matplotlib.figure import Figure
from IPython.display import display, Image, HTML

TEN_THUOC_TINH = {
    "Calories":"Năng lượng", "FatContent":"Chất béo", "SaturatedFatContent":"Béo bão hòa",
    "CholesterolContent":"Cholesterol", "SodiumContent":"Natri", "CarbohydrateContent":"Carb",
    "FiberContent":"Chất xơ", "SugarContent":"Đường", "ProteinContent":"Đạm",
    "PrepMinutes":"Chuẩn bị", "CookMinutes":"Nấu", "RecipeServings":"Khẩu phần"
}

def so_chinh_xac(x):
    # Giữ đủ chữ số khi so sánh sát ngưỡng.
    return str(int(x)) if float(x).is_integer() else str(float(x))

def hien_hinh(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    display(Image(data=buf.getvalue(), width=1080))

def ve_cay(cay, ten="Cây quyết định", goc=None, duong_di=()):
    """Vẽ trực tiếp từ các nút của mô hình. Chỉ giới hạn khung nhìn, không cắt cây."""
    def tim(n):
        if n.node_id == goc: return n
        if n.is_leaf: return None
        return tim(n.left) or tim(n.right)
    dau = cay.root if goc is None else tim(cay.root)
    if dau is None:
        raise ValueError(f"Không tìm thấy nút {goc}.")
    chon = set(duong_di)
    fig = Figure(figsize=(14.8, 5.45))
    ax = fig.subplots()
    ax.set(xlim=(0, 16), ylim=(-0.55, 3.54))
    ax.axis("off")
    ax.set_title(ten, fontsize=17, color="#17324D", pad=12, weight="bold")
    def ve(n, x, y, rong, bac):
        la, dung = n.is_leaf, bac == 3
        noi_bat = n.node_id in chon
        if not la and not dung:
            for con, huong, dau_so in [(n.left,-1,"≤"), (n.right,1,">")]:
                x2 = x + huong*rong/4
                theo = noi_bat and con.node_id in chon
                mau = "#B54D00" if theo else "#748AA4"
                ax.plot([x,x,x2,x2], [y,y-.47,y-.47,y-1], color=mau,
                        linewidth=2.8 if theo else 1.15, zorder=0.5 if theo else 0)
                ax.text((x+x2)/2, y-.47, dau_so, ha="center", va="center",
                        fontsize=13, weight="bold", color=mau, backgroundcolor="white")
                ve(con,x2,y-1,rong/2,bac+1)
        cau = n.prediction if la else f"{TEN_THUOC_TINH[n.feature]} ≤ {so_chinh_xac(n.threshold)}"
        # Trong cây con, rút gọn mã ở các nút con theo tiền tố của nút đầu.
        ma = n.node_id if goc is None or bac == 0 else "…" + n.node_id[len(goc):]
        dong = f"{ma} · n={n.n_samples:g}" + (" …" if dung and not la else "")
        nen, vien = ("#E0F3E8","#22734C") if la else ("#EDF4FE","#4074A1")
        if noi_bat: nen,vien = "#FFEFCE","#B54D00"
        ax.text(x,y,cau+"\n"+dong,fontsize=8.4 if dung else 10.5,ha="center",va="center",
                linespacing=1.48, color="#123140", bbox=dict(boxstyle="round,pad=.38",
                facecolor=nen,edgecolor=vien, linewidth=2.2 if noi_bat else 1.1))
    ve(dau,8,3,16,0)
    hien_hinh(fig)
    if goc is not None: return
    st=cay.stats()
    print(f"Toàn cây có {st['nodes']} nút, {st['leaves']} lá, độ sâu tối đa {st['depth']}.")
