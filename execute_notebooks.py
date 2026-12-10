"""Execute the review notebooks and save their real outputs into the .ipynb files."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import nbformat
from nbclient import NotebookClient


def execute_notebooks(paths: list[Path], project_root: str | Path) -> list[Path]:
    """Run every notebook in order and persist rendered tables, plots, and text outputs."""
    root = Path(project_root).resolve()
    executed_paths = []
    for path in paths:
        path = Path(path)
        notebook = nbformat.read(path, as_version=4)
        NotebookClient(
            notebook,
            timeout=600,
            kernel_name="python3",
            resources={"metadata": {"path": str(root)}},
        ).execute()
        nbformat.write(notebook, path)
        executed_paths.append(path)
        code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        output_cells = [cell for cell in code_cells if cell.outputs]
        print(f"Executed {path.name}: {len(output_cells)}/{len(code_cells)} code cells have saved output.")
    return executed_paths


if __name__ == "__main__":
    project = Path(__file__).resolve().parent
    notebooks = sorted((project / "notebooks").glob("*.ipynb"))
    execute_notebooks(notebooks, project)
