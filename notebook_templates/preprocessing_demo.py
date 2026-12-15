# %% [markdown]
# # 01 — Sáu bước tiền xử lý dữ liệu
# Nhóm 1 — Nguyễn Văn Trường Sa 24110317; Thạch Kim Đồng 24110203; Phạm Nhật Tân 24110323.
#
# **Cleaning → Integration → Transformation → Feature engineering & selection → Reduction → Splitting.**
# Nguồn: [Food.com Recipes and Reviews](https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews).

# %% setup
from pathlib import Path
import sys
import pandas as pd
from IPython.display import display
ROOT=Path.cwd()
while not (ROOT/'run.py').is_file() and ROOT != ROOT.parent:
    ROOT=ROOT.parent
sys.path.insert(0,str(ROOT))
from src.data import prepare_food_data, FEATURES, SOURCE_COLUMNS

# %% pipeline-function
def run_six_stages():
    sample,audit,eligible=prepare_food_data(ROOT/'data/raw/recipes.csv',ROOT)
    display(pd.read_csv(ROOT/'data/raw/recipes.csv',usecols=SOURCE_COLUMNS,nrows=3))
    display(pd.read_csv(ROOT/'outputs/tables/preprocessing_scope.csv'))
    display(audit[['step','name','rows_before','rows_after','rows_removed','columns_before','columns_after']])
    return sample,audit

# %% pipeline-call
sample,audit=run_six_stages()
snapshots=pd.read_csv(ROOT/'outputs/tables/preprocessing_before_after.csv')

# %% show-function
def show_stage(step):
    row=audit.loc[audit.step.eq(step)].iloc[0]
    print(f"Bước {step}: {row['name']} | {row.rows_before:,} -> {row.rows_after:,} dòng")
    print(row.detail)
    for phase in ['before','after']:
        frame=snapshots.loc[snapshots.step.eq(step)&snapshots.phase.eq(phase)].dropna(axis=1,how='all')
        print('TRƯỚC' if phase=='before' else 'SAU')
        display(frame.drop(columns=['step','stage_name','phase']))

# %% [markdown]
# ## Bước 1 Cleaning
# Loại trùng ID, thiếu/không parse được các feature cần dùng, vô cực, giá trị âm và khẩu phần không dương.
# Thời gian được parse tạm để kiểm tra tính hợp lệ; cột gốc vẫn giữ cho đối chiếu. Bước 3 mới tạo cột phút chính thức.
# Không tự coi một giá trị lớn là sai và không điền thiếu bằng thống kê tính từ toàn dữ liệu.
# Việc dùng cohort đầy đủ 12 feature là thiết kế thí nghiệm; C4.5 vẫn có hỗ trợ thiếu, demo riêng trong notebook 05.

# %% cleaning-call
show_stage(1)
display(pd.read_csv(ROOT/'outputs/tables/cleaning_reason_counts.csv'))
display(pd.read_csv(ROOT/'outputs/tables/cleaning_rejected_examples.csv').head(8))
print('Một dòng có thể có nhiều cờ lỗi; không cộng các cờ để suy ra số dòng bị loại.')

# %% [markdown]
# ## Bước 2 Integration
# Chỉ có một bảng CSV nguồn, không giả định đã ghép reviews hoặc dataset khác.
# Ghép bảng ánh xạ category với nhãn Class; kiểm tra quan hệ many-to-one, không nhân bản hoặc làm mất dòng.
# Dữ liệu thay đổi ở cột Class được bổ sung, còn dinh dưỡng và thời gian giữ nguyên.

# %% integration-call
show_stage(2)

# %% [markdown]
# ## Bước 3 Transformation
# Đổi ISO-8601 thành phút, ví dụ PT1H thành 60 phút; đổi trường dinh dưỡng/khẩu phần thành số.
# Không cần z-score cho cây dùng ngưỡng. Các cột PrepTime/CookTime nguồn vẫn có trong bảng đối chiếu.

# %% transformation-call
show_stage(3)

# %% [markdown]
# ## Bước 4 Feature engineering and selection
# Tạo TotalMinutes_candidate = PrepMinutes + CookMinutes. Đây là thuộc tính suy ra, không phải nhãn.
# Giữ 12 feature số đã định nghĩa trước; không dùng RecipeCategory/Class trong X để tránh lộ đáp án.
# Giữ hai thời gian gốc thay vì thêm tổng thời gian trùng thông tin. ID và tên chỉ để truy vết.
# Việc chọn này theo định nghĩa/đặc tính mô hình, không phải chọn thống kê từ toàn bộ dữ liệu.

# %% features-call
show_stage(4)
display(pd.read_csv(ROOT/'outputs/tables/feature_selection_decisions.csv'))

# %% [markdown]
# ## Bước 5 Reduction
# Loại cột không dùng trong X và lấy mẫu tối đa 500 dòng/lớp. Giữ toàn bộ cohort sạch để nghiên cứu tiếp.
# Không dùng PCA/LDA trong đồ án này. Mẫu cân bằng giúp so sánh lớp nhưng không đại diện tỷ lệ category ngoài đời.
# Việc dùng đủ 12 feature và lấy mẫu cũng có thể làm mất thông tin; đây là giới hạn cần công bố.

# %% reduction-call
show_stage(5)
display(pd.read_csv(ROOT/'outputs/tables/eligible_class_counts.csv'))
display(sample.Class.value_counts().rename('Số mẫu mỗi lớp'))

# %% [markdown]
# ## Bước 6 Splitting
# Chia phân tầng 1.600 development và 400 test bằng seed cố định. Cùng RecipeId không nằm ở hai tập.
# Nghiên cứu cắt tỉa dùng 2 lần 5-fold trên development: mỗi lượt 1.024 grow, 256 inner-validation, 320 outer-validation.
# Inner-validation chọn tham số; outer-validation so sánh các phương pháp. Sau khi chọn phương pháp, học lại trên
# development (1.280 grow + 320 inner-validation) rồi đánh giá 400 test. Test không chọn cấu hình/phương pháp.
# Holdout đã được sử dụng trong báo cáo trước, không phải một bộ test mới độc lập với lịch sử phát triển.

# %% splitting-call
show_stage(6)
splits=pd.read_csv(ROOT/'data/processed/food_splits.csv')
display(pd.crosstab(splits.Partition,splits.Class))
assert splits.RecipeId.nunique()==len(splits)==len(sample)
display(pd.read_csv(ROOT/'outputs/tables/grow_feature_statistics.csv'))
print('Thống kê/ma trận tương quan phục vụ kiểm tra chỉ tính trên grow; không dùng để chọn lại feature theo test.')

# %% trace-function
def trace_recipe(recipe_id=153963):
    rows=snapshots.loc[snapshots.RecipeId.eq(recipe_id)]
    columns=['step','stage_name','phase','RecipeId','RecipeCategory','Class','PrepTime','PrepMinutes',
             'CookTime','CookMinutes','TotalMinutes_candidate','Partition']
    display(rows[[c for c in columns if c in rows]])
    print('Ô trống ở một bước nghĩa là cột đó chưa được tạo/đã được loại, không phải giá trị 0.')

# %% trace-call
trace_recipe()
