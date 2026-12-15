# C4.5-Food-Drink-Decision-Tree

Đồ án cuối kỳ **Nhóm 1**: phân loại món ăn trên dữ liệu Food.com thật, nghiên cứu C4.5 và các phương pháp cắt tỉa. Toàn bộ code xử lý, xây cây, cắt tỉa, tính metric và chạy thí nghiệm nằm trong các ô notebook Jupyter có kết quả đã lưu. Các file `src` giữ bản tương ứng cho giao diện và kiểm thử tái sử dụng.

| Thành viên | MSSV |
|---|---|
| Nguyễn Văn Trường Sa | 24110317 |
| Thạch Kim Đồng | 24110203 |
| Phạm Nhật Tân | 24110323 |

## Mở notebook để review

**Bắt đầu bằng [00_Full_Project_Demo.ipynb](notebooks/00_Full_Project_Demo.ipynb)** hoặc mở `Mo_Toan_Bo_Notebook.cmd`. Mỗi bước tiền xử lý có ô chạy, số dòng trước/sau và mẫu thật. Chạy lần lượt các ô hoặc Run All rồi Ctrl+S để lưu output mới.

| Notebook | Nội dung |
|---|---|
| [00 — Toàn bộ đồ án](notebooks/00_Full_Project_Demo.ipynb) | Sáu bước, xây cây, cắt tỉa, validation, đánh giá, giải thích và demo nhập liệu |
| [01 — Tiền xử lý](notebooks/01_Data_Preprocessing.ipynb) | Code sáu bước, dữ liệu ban đầu/trước/sau, dòng bị loại, theo dõi cùng RecipeId |
| [06 — Nghiên cứu cắt tỉa](notebooks/06_Pruning_Methods_Study.ipynb) | Code cây và năm họ hậu cắt tỉa; thí nghiệm thật, công thức thế số, confusion matrix, ROC-AUC |
| [04 — Giao diện demo](notebooks/04_C45_Live_Demo.ipynb) | Form placeholder, ca đúng/sai, giải thích đường đi và lưu lịch sử |
| 02, 03, 05 | Thí nghiệm trước, được ghi rõ để truy vết; không dùng thay kết luận mới ở 06 |

Ô định nghĩa hàm/lớp không có output là bình thường; kết quả xuất hiện ở ô gọi hàm và chạy giai đoạn. Notebook 00/06 mặc định **huấn luyện lại thật**. Notebook 00/01 cần CSV nguồn để Run All; output đã lưu vẫn đọc được khi chưa có CSV. Sau khi sửa code, chạy các ô phụ thuộc theo thứ tự. `make_notebooks.py` dựng lại notebook từ `src` và `notebook_templates`, thay nội dung chỉnh tay.

## Sáu bước tiền xử lý dữ liệu

**Cleaning → Integration → Transformation → Feature engineering & selection → Reduction → Splitting.**

1. Cleaning: kiểm tra ID, trùng, thiếu/không hợp lệ, số âm/vô cực và khẩu phần. Giữ giá trị nguồn để đối chiếu; không tự coi mọi giá trị lớn là lỗi.
2. Integration: ghép ánh xạ category sang Class theo many-to-one; chỉ có một CSV nguồn, không giả định đã ghép reviews.
3. Transformation: chuyển thời gian ISO thành phút và các trường số; hiện cột gốc và cột mới.
4. Feature engineering & selection: tạo tổng thời gian ứng viên, giữ 12 feature cố định; loại nhãn/ID/tên khỏi X. Không chọn feature bằng test.
5. Reduction: chọn cột, lấy mẫu cân bằng 500 dòng/lớp; lưu cohort sạch đầy đủ. Không đưa bài PCA/LDA vào đồ án.
6. Splitting: chia phân tầng, seed cố định, không trùng RecipeId giữa các tập. Thống kê cần học phải chỉ dùng train.

CSV có **522.517 dòng, 28 cột**. Phạm vi bốn category có **142.079** dòng; sau Cleaning còn **75.403**, mẫu nghiên cứu **2.000**. Cohort đủ 12 feature có thể gây thiên lệch chọn mẫu, không phải điều kiện bắt buộc của C4.5.

Nguồn: [Kaggle Food.com](https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews), [mirror Hugging Face](https://huggingface.co/datasets/untitledwebsite123/food-recipes). Tải theo [DATA_SOURCE.md](data/DATA_SOURCE.md). Nhãn là category Food.com; mẫu cân bằng không phản ánh tỷ lệ món ngoài đời.

## So sánh cắt tỉa hiện tại

So sánh **Unpruned, Pre-pruning, REP, PEP, EBP, CCP, MEP**. Các họ hậu cắt tỉa bắt đầu từ bản sao cùng cây C4.5 R8 trên cùng grow.

- Development 1.600, holdout 400. Hai lần 5-fold development, seed 42/137; mỗi lượt gồm 1.024 grow, 256 inner-validation, 320 outer-validation.
- Thử cấu hình trên inner-validation; chọn họ phương pháp theo macro-F1 outer-validation trung bình. Hòa thì ưu tiên ít nút. Pre-pruning thử 9 cấu hình; EBP CF 0,10/0,25/0,40; MEP m 1/4/10; CCP toàn weakest-link path.
- Khóa phương pháp trước test. Fit cuối trên 1.280 grow và 320 inner-validation rồi chấm test. Holdout đã dùng trong báo cáo trước, không phải test mới độc lập với lịch sử phát triển.

| Phương pháp | CV macro-F1 ± SD (%) | Test accuracy (%) | Test macro-F1 (%) | Test macro-AUC (%) | Nút cuối |
|---|---:|---:|---:|---:|---:|
| Unpruned | 68,97 ± 2,44 | 68,00 | 68,02 | 82,96 | 217 |
| Pre-pruning | 70,25 ± 1,57 | 70,00 | 69,81 | 86,04 | 71 |
| REP | 70,16 ± 1,98 | 67,25 | 67,05 | 84,46 | 119 |
| PEP | 69,53 ± 2,25 | 69,50 | 69,73 | 83,47 | 153 |
| EBP | 69,53 ± 2,35 | 68,50 | 68,48 | 83,09 | 187 |
| CCP | 70,28 ± 1,88 | 68,00 | 68,02 | 82,96 | 217 |
| MEP | **70,35 ± 1,87** | 68,25 | 68,22 | 82,76 | 205 |

**Chọn MEP theo validation.** Test accuracy tăng 0,25 điểm phần trăm (272→273/400), macro-F1 tăng khoảng 0,20 điểm, số nút giảm 5,53%; AUC giảm khoảng 0,20 điểm. Paired bootstrap 2.000 lần cho khoảng chênh lệch macro-F1 chứa 0; McNemar exact p=1. Chưa đủ bằng chứng khẳng định cải thiện chắc chắn. MEP chỉ hơn CCP khoảng 0,072 điểm CV macro-F1. Các fold chồng lấp dữ liệu nên SD chỉ mô tả độ phân tán. Pre-pruning thắng test nhưng không dùng test để đổi lựa chọn. CCP đã chạy đường cắt; validation cuối chọn bước 0 nên giữ cây gốc.

Notebook 06 có confusion matrix, TP/FP/FN/TN, Accuracy/Precision/Recall/F1 thế số, ROC One-vs-Rest, bảng ngưỡng và diện tích từng hình thang, thời gian, nút/lá/độ sâu, chênh lệch train-test. Điểm lớp tại lá chưa phải xác suất hiệu chuẩn.

Kết quả/provenance ở `outputs/pruning_study/`: quyết định và checksum, CV/test scores, điểm mọi cấu hình, phân chia RecipeId, dự đoán từng mẫu, nhật ký, model và biểu đồ. Số trong README là lần chạy mặc định; nếu đổi dữ liệu/cấu hình, dùng output notebook mới.

## Phạm vi triển khai

`src/c45_original.py` cài phân nhánh số/category, gain điều chỉnh khi thiếu, fractional routing, chi phí ngưỡng R8, lọc gain trung bình và thu gọn không giảm lỗi train. `src/pruning.py` bổ sung các phương pháp; EBP có thay subtree bằng lá và subtree raising với phân phối lại mẫu tại cha. REP cắt theo số lỗi validation không tăng, khác cắt tỉa gốc C4.5. CCP dùng misclassification risk trên cây C4.5, không phải Gini-CCP của CART. MEP dùng prior đồng đều và chọn m bằng validation.

Tham khảo [Quinlan 1996](https://www.cs.cmu.edu/afs/cs/project/jair/pub/volume4/quinlan96a.pdf), [mã R8 của tác giả](https://www.rulequest.com/Personal/c4.5r8.tar.gz), [tổng quan pruning](https://www.ise.bgu.ac.il/faculty/liorr/hbchap9.pdf). Không đưa mã C ngoài vào repo. Chưa xác nhận tương đương từng bit với chương trình C lịch sử; chưa có subset tests, windowing, chuyển cây thành luật tối ưu. Unpruned vẫn có thu gọn khi dựng cây R8. Fixture category/missing/raising là dữ liệu minh họa kiểm thử, không phải kết quả Food.com.

Bản **C4.5-like trước** ở `src/c45.py`, `outputs/tables`, `outputs/models` và notebook 02/03 giữ riêng, có REP đơn giản; số đó không phải kết quả thuật toán mới. Notebook 05 lưu thí nghiệm C4.5 R8 + REP trên một validation split. Báo cáo Word/kịch bản và CSV thô không đưa lên Git.

## Chạy trên Windows

```powershell
$demoEnv = Join-Path $env:LOCALAPPDATA "C45Food\venv"
py -3.13 -m venv $demoEnv
& "$demoEnv\Scripts\python.exe" -m pip install -r requirements.txt
& "$demoEnv\Scripts\python.exe" -m ipykernel install --prefix $demoEnv --name python3 --display-name "Python (C4.5 Food)"
& "$demoEnv\Scripts\python.exe" -m jupyterlab notebooks/00_Full_Project_Demo.ipynb
```

VS Code: chọn kernel `%LOCALAPPDATA%\C45Food\venv\Scripts\python.exe`, Run All. Giữ kernel hoạt động khi dùng form; nếu link output cũ hết phiên, chạy lại ô mở giao diện. Có thể mở `Mo_Giao_Dien_Demo.cmd` độc lập. Giao diện HTML/trình duyệt tránh lỗi MIME widget ở trình xem không hỗ trợ widgets.

Form có 12 placeholder/đơn vị, ca thật đúng/sai, lỗi nhập, đường đi cây, điểm lớp và xuất CSV/JSON. Sửa dữ liệu món mẫu sẽ xóa nhãn đối chiếu cũ. Server chỉ nghe 127.0.0.1, API có token phiên. Mẫu nhập tay không tự đưa vào training hoặc metrics.

```powershell
# Cập nhật thí nghiệm cũ và mới, dựng notebook rồi thực thi lưu output.
& "$demoEnv\Scripts\python.exe" run.py --per-class 500 --folds 5 --seed 42
# Kiểm thử cơ chế, công thức, chia tập và giao diện.
& "$demoEnv\Scripts\python.exe" -m unittest discover -s tests -v
```

Pipeline đầy đủ chạy lại nghiên cứu trong 00/06 để lưu output nên lâu hơn chạy riêng notebook. `--csv` nhận vị trí CSV khác. Thí nghiệm cố định test-size 0,2 để phân chia nhất quán. Chỉnh thiết lập ở ô đầu notebook khi thực nghiệm khác và ghi rõ thay đổi.

![Giao diện demo](outputs/demo/form_placeholder_preview.png)
