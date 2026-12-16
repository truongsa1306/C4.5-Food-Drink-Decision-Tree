"""Generate the executable validation-selection notebook from editable cells."""
from pathlib import Path
import nbformat


def build_validation_notebook(root):
    root = Path(root)
    template = root / "notebook_templates/validation_demo.py"
    cells = [nbformat.v4.new_markdown_cell('**Thí nghiệm trước:** notebook này giữ cách chọn một cấu hình C4.5 + REP. Nghiên cứu hiện tại so sánh đủ năm họ hậu cắt tỉa nằm ở [notebook 06](06_Pruning_Methods_Study.ipynb); [notebook 00](00_Full_Project_Demo.ipynb) chứa toàn bộ code và kết quả mới.')]
    for block in template.read_text(encoding="utf-8").split("# %%")[1:]:
        header, _, source = block.partition("\n")
        if "[markdown]" in header:
            source = "\n".join(line[2:] if line.startswith("# ") else "" if line == "#" else line for line in source.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(source.strip()))
        else:
            cells.append(nbformat.v4.new_code_cell(source.strip()))
    from make_current_notebooks import implementation_cells
    at = next(i for i, cell in enumerate(cells) if cell.source.startswith("def explain_actual_metrics"))
    cells[at:at] = implementation_cells(root / "src" / "visualization.py", names={
        "COLORS", "_text", "_write", "confusion_matrix_svg", "roc_curve_svg", "tree_svg",
    })
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {"display_name": "Python (C4.5 Food)", "language": "python", "name": "python3"}
    path = root / "notebooks/05_C45_Validation_Selection.ipynb"
    nbformat.write(notebook, path)
    return path


if __name__ == "__main__":
    print(build_validation_notebook(Path(__file__).resolve().parent))
