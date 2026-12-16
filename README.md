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

### Xem cây và thử món mới

- Khi thuyết trình chỉ cần mở **00_Full_Project_Demo.ipynb**. Có thể chạy riêng ô 126 để vẽ lại biểu đồ ba tiêu chí từ bảng số liệu đã lưu và ô 156 để thử cùng một món trên bảy cây, kể cả sau khi khởi động lại kernel. Số ô theo bản đã lưu. Khi số thứ tự thay đổi, tìm `plot_joint_validation` hoặc `ma_thu =`.
- Ở ô 156, thay `ma_thu` bằng 169872, 356053 hoặc 153963 và đặt `cay_thu` thành Unpruned, Pre-pruning, REP, PEP, EBP, CCP hoặc MEP. Ô chạy dự đoán và hiển thị các nhánh. Ô 141 giải thích từng cách cắt, kể cả khi CCP chọn giữ nguyên cây gốc.
- Để thực nghiệm lại từ đầu, dùng CSV Food.com và chạy toàn bộ notebook. Thời gian đo mới thay đổi theo máy và được ghi lại. Các ca đúng, sai và nhập liệu không hợp lệ trong bảng thử giao diện được kiểm tra riêng với từng cây.

- Trong [notebook 00](notebooks/00_Full_Project_Demo.ipynb), tìm **Xem cây ngay sau khi huấn luyện** để xem cây trước và sau cắt tỉa. Bên dưới mỗi hình có thể mở sơ đồ đầy đủ để cuộn qua các nút.
- Các hàm vẽ nằm trong notebook. Khi chạy ô, cây được vẽ từ mô hình đang dùng, còn biểu đồ được vẽ từ bảng số liệu của thí nghiệm. Jupyter lưu hình vừa sinh cùng kết quả của ô.
- Tìm **Tự nhập món mới ngay trong notebook**, sửa tên món và 12 giá trị rồi chạy ô bằng **Shift+Enter**. Hình tô màu cam cho biết nhánh được chọn. Bảng liệt kê giá trị, ngưỡng, hướng rẽ và mã nút đến tận lá dự đoán.
- Để thử nhanh từ giao diện, mở [notebook 04](notebooks/04_C45_Live_Demo.ipynb) bằng `Mo_Demo_Notebook.cmd`. Sau khi dự đoán trên giao diện, quay lại chạy ô **Xem món vừa nhập trên giao diện đi qua cây**.
- Trên máy đã xuất kết quả, mở [HTML](outputs/notebook_review/C45_Notebook.html) để xem mã, kết quả từng ô và sơ đồ cây đầy đủ, hoặc mở [PDF](outputs/notebook_review/C45_Notebook.pdf) để đọc và in.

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

### Thời gian dự đoán đo trực tiếp

Trong [notebook 00](notebooks/00_Full_Project_Demo.ipynb) hoặc [notebook 06](notebooks/06_Pruning_Methods_Study.ipynb), chạy các ô ở mục **Đo tốc độ dự đoán của từng cây** để đo lại. Code chạy thử trước, sau đó đo 400 lần gọi từng món và 31 lần gọi cả lô 400 món cho mỗi cây. Đồng hồ đo thời gian của hàm dự đoán. P95 là mốc bao phủ khoảng 95% lần gọi. Thông lượng theo lô bằng số món chia cho trung vị thời gian tính bằng giây.

| Phương pháp | Nút | 1 món trung vị / P95 (ms) | 400 món trung vị / P95 (ms) | Món/giây theo lô |
|---|---:|---:|---:|---:|
| Unpruned | 217 | 2,604 / 4,208 | 24,69 / 30,90 | 16.198 |
| Pre-pruning | 71 | 2,623 / 4,137 | **20,84** / 26,10 | **19.198** |
| REP | 119 | **2,597** / 4,125 | 23,91 / 31,02 | 16.730 |
| PEP | 153 | 2,664 / 4,574 | 23,06 / 29,86 | 17.344 |
| EBP | 187 | 2,631 / 4,309 | 24,01 / 32,00 | 16.662 |
| CCP | 217 | 2,676 / 4,439 | 26,09 / 33,86 | 15.333 |
| MEP | 205 | 2,656 / 4,413 | 25,13 / 32,26 | 15.916 |

Trong lần đo ngày 16/12/2026 trên Windows, Pre-pruning xử lý theo lô nhanh hơn cây chưa hậu cắt tỉa khoảng 1,19 lần về thông lượng. Với từng món, trung vị của REP và cây chưa hậu cắt tỉa chỉ chênh 0,007 ms. MEP giảm 12 nút, còn độ trễ theo lô xấp xỉ cây chưa hậu cắt tỉa. Nhóm giữ lựa chọn MEP theo Macro-F1 validation. Thời gian có thể thay đổi theo máy và tải hệ thống.

Xem [tổng hợp](outputs/pruning_study/latency_summary.csv), [từng lần đo](outputs/pruning_study/latency_samples.csv) và [thiết lập đo](outputs/pruning_study/latency_metadata.json).

### Vì sao nhóm chọn MEP khi xét cả Accuracy, số nút và thời gian?

Trong [notebook 00](notebooks/00_Full_Project_Demo.ipynb) hoặc [notebook 06](notebooks/06_Pruning_Methods_Study.ipynb), tìm **Đánh giá chung độ chính xác, số nút và thời gian**. Mở **Bảng quyết định trên validation** để xem phép tính và biểu đồ. Phần **Kết luận từ ba tiêu chí và cách trình bày** dùng đúng kết quả vừa tính.

Nhóm đã chọn **MEP** theo Macro-F1 validation trung bình cao nhất (70,35%). Để kiểm tra thêm lựa chọn này, nhóm giữ các cây có ít nút hơn, thời gian dự đoán thấp hơn và Accuracy ít nhất bằng cây gốc trên trung bình các fold. Trong các cây đạt yêu cầu, nhóm ưu tiên Accuracy cao nhất, sau đó ít nút hơn rồi thời gian ngắn hơn. Đây là phân tích bổ sung sau khi đã khóa phương pháp.

Nhóm dựng lại 7 cây trên mỗi lượt chia của 2 lần 5-fold. Cả 70 cây đều khớp số nút và Accuracy của thí nghiệm ban đầu. Sau 3 lượt chạy thử, mỗi cây được đo 31 lần trên cùng lô 320 món validation, đảo thứ tự ở mỗi vòng. Mỗi fold lấy trung vị của 31 lần đo. Bảng ghi trung bình trên 10 fold. Có 1.600 công thức, mỗi công thức được đánh giá hai lần.

| Phương án | Đúng / 3.200 lượt | Accuracy (%) | Nút trung bình | ms/lô 320 món | Số fold tốt hơn cây gốc ở cả 3 chỉ số |
|---|---:|---:|---:|---:|---:|
| Unpruned | 2.214 | 69,1875 | 200,2 | 22,789 | Mốc |
| Pre-pruning | 2.260 | 70,6250 | 71,4 | 19,267 | 8/10 |
| REP | 2.260 | 70,6250 | 63,6 | 19,152 | 8/10 |
| PEP | 2.233 | 69,78125 | 131,8 | 20,991 | 6/10 |
| EBP | 2.236 | 69,8750 | 136,6 | 21,305 | 5/10 |
| CCP | 2.261 | 70,65625 | **53,2** | **18,491** | 9/10 |
| **MEP** | **2.266** | **70,8125** | 102,4 | 20,161 | 8/10 |

**So với cây gốc**, MEP đúng thêm 52 lượt, tăng 1,625 điểm phần trăm Accuracy. Số nút giảm (200,2 − 102,4) / 200,2 = **48,85%**. Thời gian giảm (22,78936 − 20,16075) / 22,78936 = **11,53%**. MEP gọn và nhanh hơn ở cả 10 fold, Accuracy tăng ở 8 fold và bằng ở 2 fold.

**Đánh đổi với CCP.** MEP đúng hơn CCP 5 lượt trên 3.200 lượt, tương ứng 0,15625 điểm phần trăm. CCP ít hơn 49,2 nút và tiết kiệm khoảng 1,67 ms/lô. MEP phù hợp khi ưu tiên độ chính xác trong nhóm cây đã gọn và nhanh hơn cây gốc. CCP đáng cân nhắc khi ưu tiên chi phí dự đoán.

**Kiểm tra trên 400 món.** Mỗi fold chọn tham số m riêng. Cây MEP cuối được học lại với m = 1, có 205 nút so với 217 nút của cây gốc, đúng 273 so với 272 món, nhưng mất thêm 0,437 ms/lô. Pre-pruning dẫn đầu cả ba tiêu chí trên lô này. Kết quả kiểm tra không dùng để chọn lại mô hình. Các fold dùng chung dữ liệu và thời gian phụ thuộc vào máy.

Đối chiếu [dự đoán theo RecipeId](outputs/pruning_study/cv_validation_predictions.csv), [2.170 lần đo](outputs/pruning_study/cv_latency_samples.csv), [cấu hình đo](outputs/pruning_study/cv_latency_metadata.json), [từng fold](outputs/pruning_study/cv_joint_folds.csv), [tổng hợp validation](outputs/pruning_study/cv_joint_summary.csv) và [các cây cuối trên tập kiểm tra](outputs/pruning_study/holdout_joint_summary.csv).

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
