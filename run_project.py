"""Run from VS Code terminal: python run_project.py [--use-cache]."""
from pathlib import Path
import argparse
import sys
from src.project import read_results, run_project


def main():
    parser = argparse.ArgumentParser(description="Run the complete Hillstrom analysis.")
    parser.add_argument("--use-cache", action="store_true", help="Verify saved artifacts without retraining.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.use_cache:
        tables, findings, manifest = read_results(root)
        print(f"Verified {len(tables)} tables and {manifest['n_figures']} figures; no retraining.")
        return
    (root / "results/metadata").mkdir(parents=True, exist_ok=True)
    with (root / "results/metadata/execution.log").open("w", encoding="utf-8") as logfile:
        def log(message):
            print(message, flush=True)
            logfile.write(message + "\n"); logfile.flush()
        run_project(root, log=log)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
