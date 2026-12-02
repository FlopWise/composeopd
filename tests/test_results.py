"""The numbers in README.md and the site come from results/*.json; these tests keep them consistent."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def test_readme_table_is_generated_from_json():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_tables.py"), "--check"], check=True)


def test_ours_has_the_highest_ocr_of_the_table():
    rows = load("main_table.json")["rows"]
    ours = next(r for r in rows if r["name"].startswith("ComposeOPD"))
    assert ours["ocr"] == max(r["ocr"] for r in rows)


def test_judge_prefers_ours_to_each_model():
    values = load("main_table.json")["judge_win_rate_of_composeopd"]["values"]
    assert len(values) == 4 and all(v > 0.5 for v in values.values())


def test_readme_quotes_the_preview_numbers():
    prev = load("preview_summary.json")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"{prev['comparisons']['spearman']:.2f}" in readme
    assert f"{prev['prospective']['spearman']:.2f}" in readme
    assert prev["comparisons"]["n_comparisons"] == 49 and "49 comparisons" in readme
