"""Execute the TabNet notebook with this interpreter and preserve its outputs.

Training-only search:
    .venv/Scripts/python.exe scripts/run_tabnet_notebook.py --tuning-only

Omit --tuning-only only when ready to run validation and test evaluations.
"""

from pathlib import Path
import argparse
import copy
import os
import sys
import tempfile

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient


class ProgressNotebookClient(NotebookClient):
    """Forward training messages while retaining normal notebook outputs."""

    def process_message(self, msg, cell, cell_index):
        """Echo stream output so long training cells expose fold progress."""
        if msg["msg_type"] == "stream":
            print(msg["content"]["text"], end="", flush=True)
        return super().process_message(msg, cell, cell_index)


def main() -> None:
    """Run every cell from the repository root and save even partial outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning-only", action="store_true",
                        help="Stop after training-only CV; leave validation and tests untouched.")
    parser.add_argument("--resume-run", type=Path,
                        help="Reuse the completed CV folds in an existing run directory.")
    arguments = parser.parse_args()
    kernel_environment = os.environ.copy()
    kernel_environment.pop("TABNET_RESUME_RUN", None)
    if arguments.resume_run is not None:
        resume_directory = arguments.resume_run.resolve()
        if not all((resume_directory / filename).is_file()
                   for filename in ("hyperparameters.csv", "cv_fold_scores.csv")):
            parser.error("--resume-run requires an existing hyperparameter table and fold checkpoint.")
        if (resume_directory / "test_summary.csv").exists():
            parser.error("This run already has a random test result.")
        kernel_environment["TABNET_RESUME_RUN"] = str(resume_directory)
    project_root = Path(__file__).resolve().parents[1]
    notebook_path = project_root / "notebooks" / "irmak_tabnet.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)
    execution_notebook = copy.copy(notebook)
    if arguments.tuning_only:
        boundary = next(index for index, cell in enumerate(notebook.cells)
                        if "tuning_boundary" in cell.metadata.get("tags", []))
        execution_notebook.cells = notebook.cells[:boundary + 1]
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    kernel_manager = KernelManager(kernel_name="python3")
    kernel_manager.kernel_spec.argv[0] = sys.executable
    notebook_client = ProgressNotebookClient(
        execution_notebook, km=kernel_manager, timeout=None,
        resources={"metadata": {"path": str(project_root)}},
    )

    def save_completed_cell(cell, cell_index, execute_reply):
        """Checkpoint notebook outputs after each successfully executed cell."""
        notebook.cells[:len(execution_notebook.cells)] = execution_notebook.cells
        nbformat.write(notebook, notebook_path)
        print(f"Completed cell {cell_index + 1}/{len(notebook.cells)}", flush=True)

    notebook_client.on_cell_executed = save_completed_cell
    with tempfile.TemporaryDirectory(prefix="tabnet-kernel-") as kernel_directory:
        try:
            notebook_client.execute(env={**kernel_environment, "IPYTHONDIR": kernel_directory})
        finally:
            notebook.cells[:len(execution_notebook.cells)] = execution_notebook.cells
            nbformat.write(notebook, notebook_path)
            kernel_manager.shutdown_kernel(now=True)
    print(f"Saved executed notebook: {notebook_path}", flush=True)


if __name__ == "__main__":
    main()
