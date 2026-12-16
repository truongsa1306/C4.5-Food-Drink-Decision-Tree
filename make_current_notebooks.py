"""Put the actual implementation in executable notebook cells, not hidden imports."""
from pathlib import Path
import ast
import textwrap
import nbformat


def template_cells(path):
    result=[]
    for block in Path(path).read_text(encoding='utf-8').split('# %%')[1:]:
        header,_,source=block.partition('\n')
        if '[markdown]' in header:
            source='\n'.join(line[2:] if line.startswith('# ') else '' if line=='#' else line for line in source.splitlines())
            result.append(nbformat.v4.new_markdown_cell(source.strip()))
        else:
            result.append(nbformat.v4.new_code_cell(source.strip()))
    return result


def implementation_cells(path, names=None, constants_only=False):
    """Extract exact implementation statements as editable Python notebook code."""
    source=Path(path).read_text(encoding='utf-8')
    lines=source.splitlines()
    cells=[]
    imports=[]
    for node in ast.parse(source).body:
        if isinstance(node,ast.ImportFrom) and (node.level or node.module=='__future__'):
            continue
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            if not constants_only:
                imports.append('\n'.join(lines[node.lineno-1:node.end_lineno]))
            continue
        if isinstance(node,ast.If): # module CLI entry point
            continue
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):
            continue
        if constants_only and not isinstance(node,(ast.Assign,ast.AnnAssign)):
            continue
        name = getattr(node, 'name', None)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if names is not None and name not in names:
            continue
        start=min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])
        cells.append(nbformat.v4.new_code_cell('\n'.join(lines[start-1:node.end_lineno])))
    if imports:
        cells.insert(0,nbformat.v4.new_code_cell('\n'.join(imports)))
    return cells



def tree_demo_cells(root, kind):
    # Materialize the chart, model traversal and input checks in the notebook.
    folder = root / 'notebook_templates'
    plots = template_cells(folder / 'tree_view.py')
    route = template_cells(folder / 'recipe_route.py')
    if kind == 'baseline':
        return plots + [nbformat.v4.new_code_cell('cay = tree\nve_cay(cay, "C4.5-like · Cây của thí nghiệm ban đầu")')]
    if kind == 'live':
        live = nbformat.v4.new_code_cell('key = "pruned" if "pruned" in demo_context["models"] else "unpruned"\ncay = demo_context["models"][key]\nve_cay(cay, DEMO_MODELS[key][0])')
        return plots + [live] + route
    # Reuse the very same validation logic as the browser demo.
    code = (folder / 'interactive_demo.py').read_text(encoding='utf8')
    validators = [ast.get_source_segment(code, stmt) for stmt in ast.parse(code).body
                  if (isinstance(stmt,ast.FunctionDef) and stmt.name=='validate_demo_input')
                  or (isinstance(stmt,ast.Assign) and getattr(stmt.targets[0], 'id','') == 'DEMO_FIELDS')]
    validate = nbformat.v4.new_code_cell('import math\n' + '\n\n'.join(validators))
    return plots + template_cells(folder / 'trees_study.py') + route[:1] + [validate] + route[1:]


def save(root,name,cells):
    notebook=nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec={'display_name':'Python (C4.5 Food)','language':'python','name':'python3'}
    path=Path(root)/'notebooks'/name
    nbformat.write(notebook,path)
    return path


def build_current_notebooks(root):
    root=Path(root)
    pre_template=template_cells(root/'notebook_templates/preprocessing_demo.py')
    setup=pre_template[1].source.replace('from src.data import prepare_food_data, FEATURES, SOURCE_COLUMNS','import numpy as np\nimport os\nraw_csv=Path(os.environ.get("C45_RAW_CSV",str(ROOT/"data/raw/recipes.csv")))\nproject_root=ROOT\nmax_per_class=int(os.environ.get("C45_PER_CLASS","500"))\nrandom_state=int(os.environ.get("C45_SEED","42"))')
    preprocessing=[pre_template[0],nbformat.v4.new_code_cell(setup)]
    preprocessing += implementation_cells(root/'src/data.py',constants_only=True)
    preprocessing += implementation_cells(root/'src/experiment.py',names={'stratified_split_indices','stratified_kfold_indices'})
    preprocessing += implementation_cells(root/'src/validation_selection.py',names={'make_partitions'})
    preprocessing.append(nbformat.v4.new_code_cell("STAGE_NAMES=['Cleaning','Integration','Transformation','Feature engineering & selection','Reduction','Splitting']"))
    source=(root/'src/preprocessing_slides.py').read_text(encoding='utf-8')
    function=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='prepare_food_data')
    body=textwrap.dedent('\n'.join(source.splitlines()[function.body[0].lineno-1:function.end_lineno]))
    body=body.replace('from .validation_selection import make_partitions','').replace('return sample, audit, counts','')
    starts=[body.index(f'# {i}. ') for i in range(1,7)]
    preamble=body[:starts[0]]
    preprocessing.append(nbformat.v4.new_code_cell(preamble+"\nprint('Dữ liệu nguồn:', len(raw), 'dòng; phạm vi bài toán:', len(scope), 'dòng')\ndisplay(raw.head(3))\ndisplay(pd.read_csv(tables/'preprocessing_scope.csv'))"))
    preprocessing.append(nbformat.v4.new_code_cell('''def show_stage_results(step):
    print(pd.DataFrame(audits).loc[lambda f:f.step.eq(step),['name','rows_before','rows_after','rows_removed']].to_string(index=False))
    print(audits[step-1]['detail'])
    frames=pd.concat(snapshots,ignore_index=True,sort=False) if isinstance(snapshots,list) else snapshots
    for phase in ['before','after']:
        print('TRƯỚC' if phase=='before' else 'SAU')
        shown=frames.loc[frames.step.eq(step)&frames.phase.eq(phase)].dropna(axis=1,how='all')
        display(shown.drop(columns=['step','stage_name','phase']))'''))
    checks=template_cells(root/'notebook_templates/duplicate_demo.py')
    split_at=next(i for i,c in enumerate(checks) if c.source.startswith('### 6.1'))
    audit_functions=implementation_cells(root/'src/duplicate_audit.py')
    roles_at=next(i for i,c in enumerate(audit_functions) if c.source.startswith('def audit_partitions'))
    for i,start in enumerate(starts,1):
        end=starts[i] if i<6 else len(body)
        heading=next(c for c in pre_template if c.cell_type=='markdown' and c.source.startswith(f'## Bước {i}'))
        preprocessing.append(heading)
        preprocessing.append(nbformat.v4.new_code_cell(body[start:end].strip()))
        extra={1:"display(flags.sum().rename('Số dòng có cờ lỗi'))\ndisplay(rejected.head(8))",
               4:"display(pd.DataFrame(decisions))",5:"display(sample.Class.value_counts())",
               6:"display(pd.crosstab(split.Partition,split.Class))\nassert split.RecipeId.nunique()==len(split)"}.get(i,'')
        preprocessing.append(nbformat.v4.new_code_cell(f'show_stage_results({i})\n'+extra))
        if i==1:
            preprocessing.extend([checks[0], *audit_functions[:roles_at], *checks[1:split_at]])
        if i==6:
            preprocessing.extend([checks[split_at], *audit_functions[roles_at:], *checks[split_at+1:]])
    preprocessing.extend(pre_template[-2:])
    pre_path=save(root,'01_Data_Preprocessing.ipynb',preprocessing)

    cells=template_cells(root/'notebook_templates/pruning_demo.py')
    # Remove processing imports: the definitions themselves are inserted below.
    cells[1].source='\n'.join(line for line in cells[1].source.splitlines() if not line.startswith('from src.'))
    implementation=[nbformat.v4.new_markdown_cell('## Mã triển khai đầy đủ\nCác ô sau chứa code thực của cây C4.5, năm phương pháp cắt tỉa, các phép đánh giá và vòng thí nghiệm. Bạn có thể đọc/sửa/chạy ngay trong notebook. Các file src giữ bản tương ứng để giao diện và kiểm thử tái sử dụng.')]
    implementation += implementation_cells(root/'src/data.py',constants_only=True)
    for filename,names in [('c45_original.py',None),('pruning.py',None),('experiment.py',{
            'stratified_split_indices','stratified_kfold_indices','classification_metrics','binary_roc_curve','multiclass_roc_auc'}),
            ('validation_selection.py',{'metric_substitution'}),('visualization.py',None),('pruning_study.py',None),('study_plots.py',None)]:
        implementation.append(nbformat.v4.new_markdown_cell('### Code '+filename.replace('_',' ')))
        implementation += implementation_cells(root/'src'/filename,names=names)
    # Pickles remain loadable by a fresh notebook/browser-server Python process.
    implementation.append(nbformat.v4.new_code_cell('''import src.c45_original as _portable_tree_module
C45Node.__module__='src.c45_original'
C45Tree.__module__='src.c45_original'
_portable_tree_module.C45Node=C45Node
_portable_tree_module.C45Tree=C45Tree
print('Đã định nghĩa code trong notebook; model được lưu theo tên module ổn định để giao diện đọc lại.')'''))
    study=cells[:2]+implementation+cells[2:]
    for cell in study:
        if cell.cell_type=='code' and 'decision=research(retrain=False)' in cell.source:
            cell.source=cell.source.replace('decision=research(retrain=False)','decision=research(retrain=True)')
    show_at = next(i+1 for i,c in enumerate(study) if c.source.startswith('demo_models=demo_pruning_on_real_rows()'))
    study[show_at:show_at] = tree_demo_cells(root,'study')
    timing_at = next(i + 1 for i, c in enumerate(study) if c.source.startswith("cv=pd.read_csv(OUT/'cv_summary.csv')"))
    timing = template_cells(root / 'notebook_templates/inference_benchmark.py')
    joint = template_cells(root / 'notebook_templates/joint_evaluation.py')
    study[timing_at:timing_at] = timing + joint[:-2]
    study.extend([
        nbformat.v4.new_markdown_cell('### Kết luận về thời gian dự đoán'),
        nbformat.v4.new_code_cell('explain_prediction_latency(timing_summary, timing_selected)'),
        *joint[-2:],
    ])
    study_path=save(root,'06_Pruning_Methods_Study.ipynb',study)
    # One complete, runnable notebook for reviewing everything in sequence.
    intro=nbformat.v4.new_markdown_cell('# 00 — Toàn bộ đồ án bằng notebook Jupyter\nNhóm 1. Chạy lần lượt từng ô: sáu bước tiền xử lý có dữ liệu trước/sau, code xây cây, code cắt tỉa, thử cấu hình trên validation, confusion matrix, ROC-AUC và kết luận trên số liệu thật.')
    paired=template_cells(root/'notebook_templates/duplicate_sensitivity.py')
    after_training=next(i+1 for i,c in enumerate(study) if c.source.startswith('decision=research(retrain=True)'))
    full=[intro]+preprocessing+study[:after_training]+paired+study[after_training:]
    from make_notebooks import interactive_demo_cells
    full += [nbformat.v4.new_markdown_cell(s) if k=='markdown' else nbformat.v4.new_code_cell(s) for k,s in interactive_demo_cells()]
    full += template_cells(root/'notebook_templates/last_recipe.py')
    full += template_cells(root/'notebook_templates/quick_comparison.py')
    full_path=save(root,'00_Full_Project_Demo.ipynb',full)
    return [pre_path,study_path,full_path]


if __name__=='__main__':
    print('\n'.join(map(str,build_current_notebooks(Path(__file__).resolve().parent))))
