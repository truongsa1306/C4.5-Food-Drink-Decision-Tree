# C4.5-Food-Drink-Decision-Tree

Project của Nhóm 1 xây dựng cây quyết định C4.5-like có thể giải thích, chạy trên dữ liệu Food.com thật và so sánh với các bộ phân loại cơ sở. Notebook trình bày sáu bước tiền xử lý, nguồn công thức, kết quả cross-validation và holdout, cùng giao diện nhập dữ liệu để thử dự đoán.

Repository gồm mã nguồn Python, năm notebook có output, các bảng/biểu đồ kết quả, mô hình đã học và dữ liệu xử lý phục vụ demo. Các file báo cáo, kịch bản thuyết trình và dữ liệu thô được quản lý riêng ngoài Git.

## Thành viên

| Thành viên | MSSV |
|---|---|
| Nguyễn Văn Trường Sa | 24110317 |
| Thạch Kim Đồng | 24110203 |
| Phạm Nhật Tân | 24110323 |

## Dữ liệu và kết quả chính

Project dùng Food.com Recipes and Reviews, gồm 522,517 dòng và 28 cột trong bản CSV hiện có. Sau lọc chất lượng, 75,403 dòng thuộc bốn nhóm mục tiêu còn hợp lệ; mẫu cân bằng nghiên cứu có 2,000 dòng, 500 dòng mỗi lớp và 12 feature số. RecipeId, Name và trường tạo nhãn không được dùng làm đầu vào.

Nguồn dữ liệu: [Kaggle](https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews). Bản CSV mirror: [Hugging Face](https://huggingface.co/datasets/untitledwebsite123/food-recipes). SHA-256 của CSV có trong outputs/run_metadata.json.

Trong lần đánh giá được lưu cùng project, C4.5-like Gain Ratio đạt Macro-F1 70.04% và macro ROC-AUC One-vs-Rest 87.63% qua 5-fold cross-validation; trên holdout chưa dùng để fit, Macro-F1 là 70.62% và macro ROC-AUC là 88.08%. Random Forest tự cài đặt với 10 cây CART đạt macro ROC-AUC 92.79% CV và 92.16% holdout. Đây là số đo của split và mẫu cân bằng hiện tại. ROC-AUC dùng tỷ lệ lớp tại các lá làm điểm xếp hạng; đây chưa phải xác suất đã hiệu chuẩn.

Các artifact mới gồm bảng ROC theo ngưỡng (TP, FP, TPR, FPR), AUC One-vs-Rest từng lớp và biểu đồ ROC. Báo cáo cũng đối chiếu cây chưa cắt với Reduced-Error Pruning; pruning dùng tập riêng trong train và không phải pessimistic-error pruning của C4.5 gốc.

## Mở và chạy

Lấy project và mở thư mục trong Codex, VS Code hoặc JupyterLab:

```powershell
git clone https://github.com/truongsa1306/C4.5-Food-Drink-Decision-Tree.git
cd C4.5-Food-Drink-Decision-Tree
```

Trên Windows, tạo môi trường và cài thư viện:

```powershell
$demoEnv = Join-Path $env:LOCALAPPDATA "C45Food\venv"
py -3.13 -m venv $demoEnv
& "$demoEnv\Scripts\python.exe" -m pip install -r requirements.txt
& "$demoEnv\Scripts\python.exe" -m ipykernel install --prefix $demoEnv --name python3 --display-name "Python (C4.5 Food)"
```

**Demo nhanh:** mở `notebooks/04_C45_Live_Demo.ipynb` và Run All, hoặc chạy `Mo_Demo_Notebook.cmd`. Các model, dữ liệu mẫu và bảng kết quả cần cho giao diện đã có trong repository.

**Chạy lại pipeline đầy đủ:** tải `recipes.csv` theo [hướng dẫn nguồn dữ liệu](data/DATA_SOURCE.md), đặt vào `data/raw/recipes.csv`, rồi chạy:

```powershell
& "$env:LOCALAPPDATA\C45Food\venv\Scripts\python.exe" run.py --per-class 500 --folds 5 --seed 42
```

Nếu chuyển CSV sang vị trí khác, truyền `--csv <duong-dan-recipes.csv>`. Pipeline cập nhật dữ liệu xử lý, bảng số liệu, biểu đồ và notebook từ lần chạy mới; các notebook được thực thi ở cuối để đầu ra được lưu ngay trong file `.ipynb`.

Chạy các kiểm tra:

```powershell
& "$env:LOCALAPPDATA\C45Food\venv\Scripts\python.exe" -m unittest discover -s tests -v
```

## Thứ tự review

### Demo có giao diện nhập liệu

Mở **`notebooks/04_C45_Live_Demo.ipynb`** và chọn **Run All**, rồi kéo đến **Giao diện thử thuật toán C4.5**. Giao diện cũng nằm cuối notebook tổng hợp 00. Các hàm kiểm tra, dự đoán, tạo giao diện và lưu kết quả đều nằm trong ô code của notebook, có ô gọi hàm ngay sau phần định nghĩa.

Nếu dùng JupyterLab trên Windows:

```powershell
$demoEnv = Join-Path $env:LOCALAPPDATA "C45Food\venv"
& "$demoEnv\Scripts\python.exe" -m ipykernel install --prefix $demoEnv --name python3 --display-name "Python (C4.5 Food)"
& "$demoEnv\Scripts\python.exe" -m jupyterlab notebooks/04_C45_Live_Demo.ipynb
```

Mở nhanh bằng `Mo_Demo_Notebook.cmd` sau khi cài môi trường. Dùng đường dẫn môi trường ngắn trong LocalAppData để tránh lỗi giới hạn độ dài đường dẫn trên Windows.

Trong VS Code, chọn kernel `%LOCALAPPDATA%\C45Food\venv\Scripts\python.exe`, cài extension Jupyter, rồi Run All. Widget cần kernel đang chạy; output tĩnh vẫn cho xem bảng ca mẫu đã thực thi. Nếu thiếu `ipywidgets`, cài lại `requirements.txt` bằng đúng Python của kernel và khởi động lại kernel.

1. Chọn cây chưa cắt hoặc sau Reduced-Error Pruning.
2. Chọn ca Food.com dự đoán đúng/sai để điền nhanh hoặc chọn **Tự nhập**. Mỗi ô có placeholder và đơn vị; nhập đủ 12 số, không kèm đơn vị. Dấu phẩy thập phân được chấp nhận; khẩu phần phải lớn hơn 0.
3. Bấm **Dự đoán & thêm case**. Form hiển thị lỗi tại từng ô, hoặc nhãn dự đoán, điểm lớp tại lá và đường đi của cây.
4. Dùng ca bỏ trống, số âm, khẩu phần 0, chữ, NaN, vô cực để kiểm tra lỗi nhập. Ca **Fail mô hình** là một món holdout thật dự đoán sai; ca **Fail nhập liệu** không gọi mô hình.
5. Bấm **Nhập mẫu mới** để thử tiếp. Lịch sử giữ cả ca đúng, sai, chưa có nhãn và lỗi nhập. **Lưu CSV + JSON** tạo file mới trong `outputs/demo/` với đầu vào và kết quả; JSON có thêm điểm lớp và đường đi.
6. Chạy lại ô **Giữ kết quả thử ngay trong notebook** rồi Ctrl+S để lưu bảng lịch sử trong `.ipynb`. Lưu lịch sử trước khi khởi động lại kernel.

Nhãn thật là tùy chọn. Sửa một đặc trưng của món mẫu sẽ xóa nhãn đối chiếu cũ; chỉ chọn lại khi có nhãn đã xác nhận. Ca kiểm tra sửa dữ liệu được ghi rõ nguồn giả định và không đưa vào metrics của báo cáo. `outputs/demo/example_case_results.csv` chứa kết quả chạy các ca có sẵn trên cả hai cây; đây là kiểm tra demo, không phải ước lượng accuracy. Điểm tại lá chưa được hiệu chuẩn.

Mẫu mới dùng để thử dự đoán với mô hình đã học; dữ liệu huấn luyện được quản lý bằng pipeline. Mã nguồn tạo các ô giao diện nằm ở `notebook_templates/interactive_demo.py`, và `make_notebooks.py` nhúng toàn bộ code vào notebook khi tái tạo. Thành phần nhập liệu dùng [ipywidgets](https://ipywidgets.readthedocs.io/en/stable/examples/Widget%20List.html).

### Tài liệu và mã nguồn

1. `notebooks/04_C45_Live_Demo.ipynb` — giao diện thử ca đúng/sai, tự nhập dữ liệu, giải thích cây và lưu lịch sử.
2. `notebooks/00_Full_Project_Demo.ipynb` — demo toàn bộ quy trình với các output đã lưu.
3. `notebooks/01_Data_Preprocessing.ipynb` — dữ liệu trước/sau sáu bước; cần CSV gốc để chạy lại phần đối chiếu dòng nguồn.
4. `notebooks/02_C45_Formula_And_Tree.ipynb` và `notebooks/03_Cross_Validation_And_Comparison.ipynb` — công thức, cây và đánh giá.
5. `src/data.py`, `src/c45.py`, `src/experiment.py` — tiền xử lý, mô hình và thí nghiệm.
6. `src/visualization.py`, `src/report.py` — mã tạo biểu đồ và tổng hợp kết quả khi chạy pipeline.
7. `outputs/tables/`, `outputs/figures/`, `outputs/models/` — kết quả thực và model dùng cho notebook.
8. `notebook_templates/`, `make_notebooks.py`, `execute_notebooks.py` — tạo notebook và lưu output thực thi.

![Giao diện demo nhập dữ liệu](outputs/demo/form_placeholder_preview.png)

## Phạm vi và giới hạn

Cây được cài đặt theo hướng C4.5-like: dùng ngưỡng nhị phân cho feature số, bộ lọc average-gain đơn giản và Gain Ratio. Project chưa triển khai đầy đủ C4.5 Release 8, gồm phân nhánh phân loại nhiều giá trị, xử lý giá trị thiếu bằng fractional weighting và mọi heuristic nguyên bản. Phần pruning là Reduced-Error Pruning trên tập pruning riêng; nó khác cách cắt tỉa pessimistic và subtree raising của C4.5 gốc.

Nhãn là category Food.com gán cho recipe, không phải chuẩn ẩm thực phổ quát. Mẫu cân bằng giúp so sánh các lớp, nhưng không phản ánh tỷ lệ category ngoài đời.
