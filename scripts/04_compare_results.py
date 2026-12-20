"""04_compare_results.py: Merge evaluation JSON results into a single summary CSV/Markdown table."""
#CHECK
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge ablation evaluation results into a single table.")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/summary.csv")
    args = parser.parse_args()

    logger = setup_logging()
    eval_files = sorted(args.results_dir.glob("03_eval_*.json"))

    if not eval_files:
        logger.warning("No files matching 03_eval_*.json found in %s.", args.results_dir)
        return

    rows: list[dict] = []
    for file_path in eval_files:
        with file_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        mode = payload.get("mode", payload.get("ablation"))
        items = payload.get("tasks", payload.get("results", []))
        for item in items:
            rows.append(
                {
                    "mode": item.get("mode", item.get("ablation", mode)),
                    "task_id": item.get("task_id"),
                    "task_name": item.get("task_name"),
                    "prompt": item.get("prompt"),
                    "num_episodes": item.get("num_episodes"),
                    "successes": item.get("successes"),
                    "success_rate": item.get("success_rate"),
                    "mean_steps": item.get("mean_steps", item.get("avg_steps")),
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "mode",
        "task_id",
        "task_name",
        "prompt",
        "num_episodes",
        "successes",
        "success_rate",
        "mean_steps",
    ]
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Saved summary table (%d rows) to: %s", len(rows), args.output)
    try:
        from tabulate import tabulate

        print(tabulate(rows, headers="keys", tablefmt="github"))
    except ImportError:
        for row in rows:
            print(row)


if __name__ == "__main__":
    main()
