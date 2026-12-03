"""Build the final Method-comparison markdown table purely from already-saved
results JSON files (produced by evaluate.py / report_probe_baseline.py's
--results-json option). Does not load any model or recompute anything."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def render_markdown_table(rows: list[dict]) -> str:
    lines = [
        "Table 1: Performance on the test split. Higher is better for all metrics.",
        "",
        "| Method | Classification Accuracy | Classification F1 | Segmentation Dice |",
        "|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method_name']} | {row['test_accuracy']:.4f} | "
            f"{row['test_f1']:.4f} | {row['test_dice']:.4f} |"
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        nargs="+",
        required=True,
        help="One or more results JSON files (e.g. from evaluate.py --results-json).",
    )
    parser.add_argument("--output", default="reports/summary_table.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [json.loads(Path(path).read_text()) for path in args.results]

    table = render_markdown_table(rows)
    print(table)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(table + "\n")
    print(f"\nsaved {output_path}")


if __name__ == "__main__":
    main()
