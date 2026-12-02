#!/usr/bin/env python3
"""Render the results table of the README from results/main_table.json.

  python3 scripts/make_tables.py          # rewrite the block between the GENERATED markers in README.md
  python3 scripts/make_tables.py --check  # exit 1 if README.md is not what the JSON produces (used by the tests)
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEGIN, END = "<!-- BEGIN GENERATED: results table -->", "<!-- END GENERATED: results table -->"


def render() -> str:
    data = json.loads((ROOT / "results" / "main_table.json").read_text(encoding="utf-8"))
    cols = data["columns"]
    lines = ["| " + " | ".join(c["label"] for c in cols) + " |",
             "|" + "---|" * len(cols)]
    for row in data["rows"]:
        cells = []
        for c in cols:
            v = row[c["key"]]
            cells.append(f"{v:.3f}" if isinstance(v, float) and c["key"] not in ("pickscore", "pickscore_ocr_prompts")
                         else (f"{v:.2f}" if isinstance(v, float) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    judge = data["judge_win_rate_of_composeopd"]["values"]
    lines += ["", "Judge win rate of ComposeOPD against each model (Qwen3-VL-32B, test prompts): "
              + ", ".join(f"{k} {v:.3f}" for k, v in judge.items()) + "."]
    return "\n".join(lines) + "\n"


def main() -> None:
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        sys.exit(f"README.md needs exactly one {BEGIN!r} and one {END!r}")
    head, _, rest = text.partition(BEGIN)
    _, _, tail = rest.partition(END)
    new = head + BEGIN + "\n" + render() + END + tail
    if "--check" in sys.argv:
        if new != text:
            sys.exit("README.md results table is out of date: run python3 scripts/make_tables.py")
        print("results table up to date")
        return
    readme.write_text(new, encoding="utf-8")
    print("README.md results table written")


if __name__ == "__main__":
    main()
