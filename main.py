"""Execute the project notebooks in pipeline order and save their outputs.

Uses the local .venv interpreter, even when this file is started with another
Python. Notebooks run with their working directory set to ``notebooks/`` so
relative data paths and ``f1_utils`` imports resolve the same way they do in
the editor.

    .venv\\Scripts\\python.exe main.py          Windows
    .venv/bin/python main.py                   macOS and Linux
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS_DIR = ROOT / "notebooks"
VENV_DIR = ROOT / ".venv"


def _venv_python() -> Path:
    """Interpreter inside the local .venv on Windows, macOS, and Linux."""
    if os.name == "nt":
        relative = [Path("Scripts") / "python.exe"]
    else:
        relative = [Path("bin") / "python3", Path("bin") / "python"]
    candidates = [VENV_DIR / name for name in relative]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


VENV_PYTHON = _venv_python()

PIPELINE = [
    "data-setup.ipynb",
    "baseline.ipynb",
    "method-01-varun.ipynb",
    "method-02-natiq.ipynb",
    "findings.ipynb",
]


def _same_executable(left: Path, right: Path) -> bool:
    return os.path.normcase(str(left)) == os.path.normcase(str(right))


def ensure_venv() -> None:
    """Re-run this script with the project virtual environment."""
    if not VENV_PYTHON.is_file():
        sys.exit(f"Virtual environment not found: {VENV_PYTHON}")

    current = Path(sys.executable).resolve()
    if _same_executable(current, VENV_PYTHON.resolve()):
        return

    argv = [str(VENV_PYTHON), str(Path(sys.argv[0]).resolve()), *sys.argv[1:]]
    raise SystemExit(subprocess.call(argv, cwd=ROOT))


def _clear_outputs(notebook) -> None:
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None


def execute_notebook(path: Path) -> None:
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    class ProgressClient(NotebookClient):
        def __init__(self, nb, **kwargs):
            super().__init__(nb, **kwargs)
            self._code_total = sum(cell.cell_type == "code" for cell in nb.cells)
            self._code_index = 0

        async def async_execute_cell(
            self,
            cell,
            cell_index,
            execution_count=None,
            store_history=True,
        ):
            if cell.cell_type == "code":
                self._code_index += 1
                source = cell.source if isinstance(cell.source, str) else "".join(cell.source)
                first = next((line.strip() for line in source.splitlines() if line.strip()), "")
                print(f"  [{self._code_index}/{self._code_total}] {first[:90]}", flush=True)
            return await super().async_execute_cell(
                cell,
                cell_index,
                execution_count=execution_count,
                store_history=store_history,
            )

    notebook = nbformat.read(path, as_version=4)
    _clear_outputs(notebook)
    client = ProgressClient(
        notebook,
        timeout=None,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOKS_DIR)}},
    )

    started = time.perf_counter()
    try:
        client.execute()
    except CellExecutionError as error:
        nbformat.write(notebook, path)
        print(f"\n{path.name} failed. Partial outputs were saved.", file=sys.stderr)
        print(error, file=sys.stderr)
        raise SystemExit(1) from error
    else:
        nbformat.write(notebook, path)
        elapsed = time.perf_counter() - started
        print(f"  saved {path.relative_to(ROOT)} ({elapsed:.1f}s)\n", flush=True)


def main() -> None:
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    os.environ["VIRTUAL_ENV"] = str(VENV_DIR)
    scripts = str(VENV_PYTHON.parent)
    os.environ["PATH"] = scripts + os.pathsep + os.environ.get("PATH", "")

    missing = [name for name in PIPELINE if not (NOTEBOOKS_DIR / name).is_file()]
    if missing:
        joined = ", ".join(missing)
        sys.exit(f"Missing notebooks in {NOTEBOOKS_DIR}: {joined}")

    print(f"Python: {sys.executable}")
    print(f"Running {len(PIPELINE)} notebooks\n")
    pipeline_started = time.perf_counter()
    for index, name in enumerate(PIPELINE, start=1):
        print(f"[{index}/{len(PIPELINE)}] {name}", flush=True)
        execute_notebook(NOTEBOOKS_DIR / name)

    elapsed = time.perf_counter() - pipeline_started
    print(f"Finished all notebooks in {elapsed:.1f}s")


if __name__ == "__main__":
    ensure_venv()
    main()
