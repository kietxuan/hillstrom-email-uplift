"""Execute notebook cells with IPython and persist rich standard notebook outputs.

Uses IPython's public run_cell/capture_output interfaces, with history disabled
and stored in memory. No nbclient/nbformat installation is needed. This executes
the code in order; it is not an execution in the VS Code UI itself.
"""
from pathlib import Path
import argparse
import base64
import json
import os
import sys
import time

from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from traitlets.config import Config

ROOT = Path(__file__).resolve().parents[1]


def normalize(value):
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, dict):
        return {key: normalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize(item) for item in value]
    return value


def execute(target, shell):
    notebook = json.loads(target.read_text(encoding="utf-8"))
    os.chdir(ROOT)
    count, rich_count = 0, 0
    started = time.perf_counter()
    for index, cell in enumerate(notebook["cells"], 1):
        if cell["cell_type"] != "code":
            continue
        count += 1
        with capture_output(stdout=True, stderr=True, display=True) as captured:
            result = shell.run_cell("".join(cell["source"]), store_history=False)
        if result.error_before_exec or result.error_in_exec:
            raise RuntimeError(f"Notebook cell {index} failed: {result.error_before_exec or result.error_in_exec}")
        outputs = []
        if captured.stdout:
            outputs.append({"output_type": "stream", "name": "stdout", "text": captured.stdout})
        if captured.stderr:
            outputs.append({"output_type": "stream", "name": "stderr", "text": captured.stderr})
        for item in captured.outputs:
            outputs.append({"output_type": "display_data", "data": normalize(item.data), "metadata": normalize(item.metadata)})
            rich_count += 1
        cell["outputs"], cell["execution_count"] = outputs, count
        print(f"Executed code cell {count}: {len(outputs)} output blocks", flush=True)
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    record = {"notebook": str(target.relative_to(ROOT)).replace("\\", "/"), "code_cells_executed": count,
              "rich_outputs": rich_count, "errors": 0, "elapsed_seconds": round(time.perf_counter() - started, 2),
              "execution_engine": "IPython run_cell + capture_output; history disabled, in-memory",
              "vscode_ui_executed": False}
    print(json.dumps(record, ensure_ascii=False))
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebook", action="append", help="Relative notebook path; repeat to execute multiple notebooks.")
    args = parser.parse_args()
    config = Config()
    config.HistoryManager.hist_file = ":memory:"
    config.HistoryManager.enabled = False
    shell = InteractiveShell.instance(config=config)
    targets = args.notebook or ["notebooks/01_analysis.ipynb", "notebooks/02_additional_results.ipynb"]
    records = [execute(ROOT / target, shell) for target in targets]
    (ROOT / "results/metadata/notebook_execution.json").write_text(json.dumps({"notebooks": records, "errors": 0}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
