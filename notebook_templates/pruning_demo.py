# %% [markdown]
# # 06 — Nghiên cứu so sánh các phương pháp cắt tỉa
# **Nhóm 1:** Nguyễn Văn Trường Sa 24110317; Thạch Kim Đồng 24110203; Phạm Nhật Tân 24110323.
# So sánh REP, PEP, EBP có subtree raising, CCP và MEP với Unpruned và Pre-pruning.
# Cùng cơ chế xây cây C4.5 R8, cùng dữ liệu Food.com thật, cùng các RecipeId ở mỗi lượt chia.
# [Dữ liệu](https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews) ·
# [Quinlan R8](https://www.rulequest.com/Personal/c4.5r8.tar.gz) ·
# [Tổng quan pruning](https://www.ise.bgu.ac.il/faculty/liorr/hbchap9.pdf).

# %% setup
from pathlib import Path
import sys,json,pickle,hashlib,os
from io import BytesIO
import numpy as np
import pandas as pd
from IPython.display import display,Image,SVG
ROOT=Path.cwd()
while not (ROOT/'run.py').is_file() and ROOT!=ROOT.parent: ROOT=ROOT.parent
sys.path.insert(0,str(ROOT))
from src.pruning_study import run_pruning_study,fit_families,score_model,METHOD_DESCRIPTIONS
from src.data import FEATURES,CLASS_ORDER
from src.study_plots import plot_cv_comparison, plot_holdout_and_size, plot_selected_confusion, plot_selected_roc, plot_paired_uncertainty
from matplotlib import pyplot as plt
OUT=ROOT/'outputs/pruning_study'

def show_plot(fig):
    # Matplotlib viết hình của lần gọi hiện tại vào bộ nhớ để Jupyter hiển thị.
    with BytesIO() as buffer:
        fig.tight_layout()
        fig.savefig(buffer, format='png', dpi=140, bbox_inches='tight', facecolor='white')
        display(Image(data=buffer.getvalue()))
    plt.close(fig)

# %% research-function
def research(retrain=False):
    """Set retrain=True to repeat the complete real-data study; no simulated scores."""
    if retrain or not (OUT/'decision.json').is_file():
        study_seed=int(os.environ.get('C45_SEED','42'))
        run_pruning_study(ROOT, repeats=(study_seed,study_seed+95),
                          folds=int(os.environ.get('C45_FOLDS','5')),seed=study_seed)
    decision=json.loads((OUT/'decision.json').read_text(encoding='utf-8'))
    if 'completed_utc' not in decision:
        raise RuntimeError('Lần chạy chưa hoàn tất; chạy research(retrain=True).')
    assert hashlib.sha256((ROOT/'data/processed/food_model_sample.csv').read_bytes()).hexdigest()==decision['sample_sha256']
    for filename,digest in decision['source_sha256'].items():
        assert hashlib.sha256((ROOT/'src'/filename).read_bytes()).hexdigest()==digest, f'{filename} đã đổi; cần chạy lại nghiên cứu.'
    return decision

# %% research-call
decision=research(retrain=False)
display(pd.DataFrame(METHOD_DESCRIPTIONS.items(),columns=['Phương pháp','Cơ chế đã cài đặt']))
print('Phương pháp đã khóa trước test:',decision['selected_method'])
print('Notebook đã chạy huấn luyện thật. research(retrain=False) chỉ dùng khi muốn đọc lại kết quả còn khớp dữ liệu và mã nguồn.')

# %% [markdown]
# ## 1 Thiết kế thí nghiệm và công bằng khi so sánh
# 2.000 mẫu cân bằng: 1.600 development, 400 holdout cố định. 2 lần 5-fold validation dùng seed 42 và 137.
# Mỗi outer fold: 1.024 grow, 256 inner-validation, 320 outer-validation.
# Tất cả hậu cắt tỉa bắt đầu từ bản sao của cùng cây, max_depth=None, min_samples_leaf=2.
# Cây “Unpruned” không hậu cắt tỉa nhưng vẫn có bước thu gọn không giảm lỗi train thuộc cơ chế dựng cây R8.
#
# Thử Pre-pruning 9 cấu hình; EBP CF∈{0.10,0.25,0.40}; MEP m∈{1,4,10}; CCP toàn bộ weakest-link path.
# Chọn tham số bằng macro-F1 inner-validation, hòa thì ưu tiên ít nút. REP cắt theo số lỗi của inner-validation.
# PEP/EBP/MEP dùng dữ liệu grow để quyết định cắt; inner-validation chỉ chọn tham số khi có.
# Chọn họ phương pháp bằng macro-F1 outer-validation trung bình, hòa thì ưu tiên ít nút trung bình.
# Không dùng test để đổi lựa chọn. Các fold/repeat có dữ liệu chồng lấp, không coi 10 điểm là 10 thí nghiệm độc lập.

# %% design-call
parts=pd.read_csv(OUT/'cv_partitions.csv')
display(pd.crosstab([parts.repeat,parts.fold],parts.role))
display(pd.read_csv(OUT/'inner_tuning_scores.csv').query("phase=='final_development' and selected==True"))

# %% [markdown]
# ## 2 Kết quả so sánh thật và phương pháp được chọn
# Accuracy, macro-Precision, macro-Recall, macro-F1 và macro ROC-AUC OvR đều được lưu.
# Mỗi ô vẽ biểu đồ trực tiếp từ các bảng kết quả của lần chạy.
# SD trong biểu đồ là độ phân tán mô tả, không phải khoảng tin cậy độc lập của 10 fold.

# %% comparison-call
cv=pd.read_csv(OUT/'cv_summary.csv')
test=pd.read_csv(OUT/'test_metrics.csv')
display(cv[['method','accuracy_mean','macro_precision_mean','macro_recall_mean','macro_f1_mean','macro_f1_std','macro_roc_auc_ovr_mean','nodes_mean']])
show_plot(plot_cv_comparison(cv, decision['selected_method']))
display(test[['method','accuracy','macro_precision','macro_recall','macro_f1','macro_roc_auc_ovr','nodes','leaves','depth','fit_seconds','inference_seconds','selected']])
show_plot(plot_holdout_and_size(test, cv.method.tolist(), decision['selected_method']))

# %% [markdown]
# ## 3 Chạy lại việc học và cắt tỉa trên tập development
# Ô này gọi lại các phương pháp trên dữ liệu thật, không đọc sẵn dự đoán để tạo ra kết quả.
# Nó giữ nguyên phương pháp đã chọn bởi nghiên cứu CV. Không chọn lại họ phương pháp từ test.

# %% refit-function
def demo_pruning_on_real_rows():
    sample=pd.read_csv(ROOT/'data/processed/food_model_sample.csv').set_index('RecipeId')
    roles=pd.read_csv(OUT/'final_partitions.csv')
    grow=sample.loc[roles.loc[roles.role.eq('grow'),'RecipeId']]
    inner=sample.loc[roles.loc[roles.role.eq('inner_validation'),'RecipeId']]
    models,tuning,infos=fit_families(grow[FEATURES],grow.Class.to_numpy(),inner[FEATURES],inner.Class.to_numpy())
    display(tuning.loc[tuning.selected])
    display(pd.DataFrame([{'method':name,**model.stats()} for name,model in models.items()]))
    return models

# %% refit-call
demo_models=demo_pruning_on_real_rows()

# %% [markdown]
# ### Xem cây đã học: điều kiện ở nút gốc lấy từ đâu?
# Entropy đo mức lẫn nhãn: H = −Σ p log₂(p). Information Gain là entropy cha trừ entropy con có trọng số.
# C4.5 R8 trừ chi phí tìm ngưỡng số, lọc các ứng viên theo gain trung bình rồi chọn Gain Ratio lớn nhất.
# Ví dụ sau dùng số mẫu thật của cây Unpruned vừa huấn luyện; số liệu không phải ví dụ tự đặt.

# %% root-demo-function
def explain_real_root(tree):
    node=tree.root
    counts=np.array([node.class_counts.get(label,0) for label in tree.classes_])
    display(pd.DataFrame({'Lớp':tree.classes_,'Số mẫu ở gốc':counts,'p':counts/counts.sum()}))
    print('H(gốc) = -sum(p*log2(p)) =',float(weighted_entropy(counts)))
    if node.is_leaf:
        print('Cây chỉ có một lá; không có phép chia.')
        return
    children=list(node.children.values())
    rows=[{'Nhánh':branch,'N':child.n_samples,
           'Entropy':float(weighted_entropy(list(child.class_counts.values())))}
          for branch,child in node.children.items()]
    display(pd.DataFrame(rows))
    after=sum(row['N']*row['Entropy'] for row in rows)/node.n_samples
    split_info=float(weighted_entropy([child.n_samples for child in children]))
    print(f'Điều kiện gốc: {node.feature} <= {node.threshold}')
    print(f'Gain thô = {weighted_entropy(counts):.6f} - {after:.6f} = {node.raw_gain:.6f}')
    print(f'Gain R8 = {node.raw_gain:.6f} - chi phí ngưỡng {node.threshold_cost:.6f} = {node.information_gain:.6f}')
    print(f'Gain Ratio = {node.information_gain:.6f}/{split_info:.6f} = {node.gain_ratio:.6f}')
    display(pd.DataFrame(tree.rules()).head(8))

# %% root-demo-call
explain_real_root(demo_models['Unpruned'])

# %% [markdown]
# ## 4 Công thức cắt tỉa và số liệu quyết định tại từng nút
# REP: chấp nhận cắt nếu số lỗi trên tập prune không tăng.
# PEP: E′(T)=ΣE_l+0.5L; E′(lá)=E_t+0.5; SE=√[N p′(1−p′)], p′=E′(T)/N. Cắt nếu E′(lá)≤E′(T)+SE, duyệt từ trên xuống.
# EBP: ước lượng E+AddErrs(N,E,CF) theo R8; so cây hiện tại, thay bằng lá, nâng cây con lớn nhất; dung sai 0.1 lỗi.
# Khi nâng cây con, phải phân phối lại toàn bộ mẫu tại cha qua cấu trúc được nâng và cập nhật phân bố lớp.
# CCP: α(t)=[E_lá−ΣE_lá_con]/[N_gốc×(L−1)]. Tạo chuỗi cây nhỏ dần rồi chọn trên inner-validation.
# Đây là CCP với misclassification risk áp dụng lên cây C4.5, không phải đường Gini-CCP của sklearn CART.
# MEP: e_m(t)=[E_t+m(1−1/K)]/(N_t+m); so N_t e_m(t) với ΣN_l e_m(l). Prior đồng đều; m=K là Laplace.

# %% decisions-function
def show_pruning_decision(method):
    if method not in demo_models:
        raise ValueError("Chọn một trong các phương án: " + ", ".join(demo_models))
    if method in ("Unpruned", "Pre-pruning", "CCP"):
        trials = pd.read_csv(OUT/'inner_tuning_scores.csv').query(
            "phase == 'final_development' and method == @method")
        print(method, "· cấu hình được chọn trên inner validation")
        display(trials.loc[trials.selected, ["candidate", "parameters", "inner_macro_f1", "nodes"]])
        if method == "Unpruned":
            print("Cây mốc, không có quyết định hậu cắt tỉa.")
            return
        display(trials[["candidate", "parameters", "inner_macro_f1", "nodes", "selected"]])
        if method == "Pre-pruning":
            print("Giới hạn độ sâu và kích thước lá ngay khi dựng cây.")
            return
        # CCP may select the starting tree. Its log is then empty, even if other cuts were tried.
        path = cost_complexity_path(demo_models["Unpruned"])
        step = int(trials.loc[trials.selected, "candidate"].item())
        print(f"CCP chọn bước {step} trong {len(path)} cấu hình.")
        if len(path) == 1:
            print("Cây ban đầu chỉ có một lá.")
            return
        print("Minh họa lần cắt đầu tiên trong chuỗi thử." if step else
              "Giữ cây gốc. Dưới đây là lần cắt thử đầu tiên, không áp dụng cho cây cuối.")
        log = pd.DataFrame(path[1][1].pruning_log_)
    else:
        log = pd.DataFrame(demo_models[method].pruning_log_)
    if log.empty:
        print(method, "· không có nút cần xét cắt.")
        return
    print(method, '· số quyết định đang minh họa:', len(log))
    chosen=log.loc[log.accepted.eq(True)] if 'accepted' in log else log.loc[log.action.ne('keep')] if 'action' in log else log
    row=(chosen if not chosen.empty else log).iloc[0]
    display(row.to_frame('Giá trị thực tại nút'))
    if method=='REP':
        print(f"Lỗi trước={int(row.errors_before)}, nếu cắt={int(row.errors_if_cut)}; cắt khi số sau <= số trước.")
    elif method=='PEP':
        print(f"E′lá={row.adjusted_leaf_errors:.6f}; E′cây+SE={row.adjusted_subtree_errors:.6f}+{row.standard_error_count:.6f}.")
    elif method=='EBP':
        print(f"CF={row.confidence_factor}; N={row.N}; lỗi lá thô={row.raw_leaf_errors}; lá ước lượng={row.estimated_leaf_errors:.6f}; cây={row.estimated_subtree_errors:.6f}; nâng={row.estimated_raised_errors:.6f}; chọn {row.action}.")
    elif method=='MEP':
        print(f"e_m=({row.raw_leaf_errors}+{row.m}*(1-1/{int(row.K)}))/({row.N}+{row.m}); "
              f"N*e_m={row.leaf_expected_errors:.6f}, tổng cây con={row.subtree_expected_errors:.6f}.")
    else:
        print(f"alpha=({row.leaf_training_errors}-{row.subtree_training_errors})/({row.root_training_rows}*({row.subtree_leaves}-1))={row.alpha:.8f}")

# %% decisions-call
for method in demo_models:
    show_pruning_decision(method)

# %% [markdown]
# ## 5 Confusion matrix và thế số các phép đánh giá
# Hàng = nhãn thật, cột = dự đoán. TP là ô đường chéo; FP là tổng cột trừ TP; FN là tổng hàng trừ TP.
# Precision=TP/(TP+FP), Recall=TP/(TP+FN), F1=2TP/(2TP+FP+FN), macro-F1=trung bình F1 của bốn lớp.
# Accuracy=tổng đường chéo/tổng mẫu. Các số dưới lấy từ dự đoán trên 400 RecipeId holdout đã lưu.

# %% metrics-function
def explain_metrics(method):
    slug=method.lower().replace('-','_')
    matrix=pd.read_csv(OUT/f'confusion_{slug}.csv',index_col=0)
    counts=pd.read_csv(OUT/'metric_counts.csv').query('method==@method')
    display(matrix);display(counts)
    for row in counts.to_dict('records'):
        tp,fp,fn=row['TP'],row['FP'],row['FN']
        print(f"{row['class']}: Precision={tp}/({tp}+{fp})={row['precision']:.6f}; Recall={tp}/({tp}+{fn})={row['recall']:.6f}; F1=2*{tp}/(2*{tp}+{fp}+{fn})={row['f1']:.6f}")
    print(f"Accuracy={int(np.trace(matrix))}/{int(matrix.to_numpy().sum())}={np.trace(matrix)/matrix.to_numpy().sum():.4%}")
    print('Macro-F1=('+'+'.join(f'{v:.6f}' for v in counts.f1)+f')/4={counts.f1.mean():.4%}')
    return matrix

# %% metrics-call
matrix = explain_metrics(decision['selected_method'])
show_plot(plot_selected_confusion(matrix, decision['selected_method']))

# %% [markdown]
# ## 6 ROC AUC và bảng diện tích
# One-vs-Rest: một lớp dương, ba lớp còn lại âm. Dùng điểm liên tục từ predict_proba, gom đồng điểm.
# TPR=TP/(TP+FN); FPR=FP/(FP+TN). Mỗi hình thang có rộng ΔFPR, diện tích ΔFPR×(TPR_trước+TPR_sau)/2.
# AUC mỗi lớp là tổng diện tích; macro-AUC là trung bình bốn AUC. Điểm lớp chưa được hiệu chuẩn xác suất.

# %% roc-call
curve=pd.read_csv(OUT/'roc_thresholds_and_areas.csv')
beverage=curve.loc[curve.model.eq(decision['selected_method'])&curve['class'].eq('Beverage')]
display(beverage)
print('AUC Beverage = tổng strip_area =',beverage.strip_area.sum())
auc_by_class = pd.read_csv(OUT/'roc_auc_per_class.csv')
display(auc_by_class.loc[lambda f:f.model.eq(decision['selected_method'])])
show_plot(plot_selected_roc(curve, auc_by_class, decision['selected_method']))

# %% [markdown]
# ## 7 Mô hình tốt lên thế nào và giới hạn kết luận
# Báo cáo cả mức tăng/giảm từng metric, số nút giảm và chênh lệch train-test. Không tuyên bố mọi metric đều tăng.
# So sánh cùng các mẫu bằng paired bootstrap 2.000 lần; McNemar exact xét các ca một mô hình đúng và mô hình kia sai.
# Khoảng bootstrap của chênh lệch macro-F1 chứa 0 hoặc p McNemar lớn thì chưa có bằng chứng cải thiện rõ về mặt thống kê.
# Không lấy phương pháp thắng test để thay lựa chọn đã khóa từ validation. Các kết quả chỉ áp dụng mẫu cân bằng hiện tại.

# %% conclusion-call
selected=test.loc[test.method.eq(decision['selected_method'])].iloc[0]
base=test.loc[test.method.eq('Unpruned')].iloc[0]
display(test[['method','delta_accuracy_pp','delta_macro_f1_pp','node_reduction_percent','train_test_accuracy_gap_pp']])
print(f"Nhóm chọn {decision['selected_method']} theo mean outer-validation macro-F1. Test: macro-F1 tăng {selected.delta_macro_f1_pp:.3f} điểm phần trăm; nút giảm {selected.node_reduction_percent:.2f}%; AUC thay đổi {(selected.macro_roc_auc_ovr-base.macro_roc_auc_ovr)*100:+.3f} điểm phần trăm.")
display(pd.Series(decision['paired_uncertainty']).to_frame('Kết quả'))
show_plot(plot_paired_uncertainty(decision['paired_uncertainty']))
display(pd.read_csv(OUT/'changed_predictions.csv'))
print('Kết luận có điều kiện; cần dữ liệu kiểm tra mới để xác nhận. Nhật ký, tham số, RecipeId và checksum đều lưu trong outputs/pruning_study.')
