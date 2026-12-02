"""Summarize D2 scores: merge scores_part*_per_image.jsonl, report means and paired differences
vs a reference mode with bootstrap 95% CIs (same prompt + same initial noise => paired design).

  python scripts/sd3/summarize_d2.py --root runs/sd3/compose --ref base --out runs/sd3/compose/d2_summary.md
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

GENEVAL_TAGS = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]
CELLS = [  # (prompt set, metric)
    ("geneval", "geneval"), ("geneval", "pickscore"), ("geneval", "imagereward"),
    ("ocr", "ocr"), ("ocr", "pickscore"), ("ocr", "imagereward"),
    ("pickscore", "pickscore"), ("pickscore", "imagereward"),
]
DEQA_CELLS = [(s, "deqa") for s in ("geneval", "ocr", "pickscore", "drawbench200")]  # DeQA-Score (4th expert's reward)
DRAWBENCH_CELLS = [("drawbench200", m) for m in ("pickscore", "imagereward", "hpsv2", "unifiedreward")]
INDEP_CELLS = [(s, m) for s in ("geneval", "ocr", "pickscore") for m in ("hpsv2", "unifiedreward")]  # P0: rewards never used as targets
ORDER = ["base", "teacher_geneval", "teacher_ocr", "teacher_pickscore", "convex", "additive", "gated_0.5", "gated_0.75", "ties",
         "L_base", "Lplus_route_lam1", "Lplus_all_lam1"]


def load(root: Path, extra_roots=()):
    rows = {}
    files = sorted(root.glob("scores*_per_image.jsonl"))
    for r in extra_roots:
        files += sorted(Path(r).glob("scores*_per_image.jsonl"))
    for f in files:
        if "smoke" in f.name:
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            rows.setdefault((r["mode"], r["set"], r["idx"]), {}).update(r)  # metrics may come from several score files
    tags = {}
    for mode_dir in root.iterdir():
        p = mode_dir / "geneval" / "prompts.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                m = json.loads(line)
                tags[m["idx"]] = m.get("tag")
    return rows, tags


def stat(vals, idx_tags=None):
    """Mean; for GenEval use the per-tag average (standard protocol)."""
    if idx_tags is None:
        return float(np.mean(vals))
    by = defaultdict(list)
    for v, t in zip(vals, idx_tags):
        by[t].append(v)
    return float(np.mean([np.mean(by[t]) for t in GENEVAL_TAGS if t in by]))


def paired_ci(a, b, tags=None, n_boot=2000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = stat(a, tags) - stat(b, tags)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        t = None if tags is None else [tags[j] for j in i]
        boots.append(stat(a[i], t) - stat(b[i], t))
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return d, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/sd3/compose")
    ap.add_argument("--ref", default="base")
    ap.add_argument("--out", default=None)
    ap.add_argument("--extra_roots", nargs="*", default=[], help="also load scores from these roots (e.g. M results next to L)")
    ap.add_argument("--max_idx", type=int, default=None, help="only prompts with idx < max_idx (align n=512 and n=256 runs)")
    a = ap.parse_args()
    root = Path(a.root)
    rows, tags = load(root, a.extra_roots)
    if a.max_idx is not None:
        rows = {k: v for k, v in rows.items() if k[2] < a.max_idx}
    modes = [m for m in ORDER if any(k[0] == m for k in rows)] + sorted({k[0] for k in rows} - set(ORDER))

    def series(mode, s, metric):
        keys = sorted(k for k in rows if k[0] == mode and k[1] == s and metric in rows[k])
        return {k[2]: rows[k][metric] for k in keys}

    lines = ["## D2 means (GenEval = per-tag average; n=512 per cell)", ""]
    lines.append("| mode | " + " | ".join(f"{s}:{m}" for s, m in CELLS) + " |")
    lines.append("|---" * (len(CELLS) + 1) + "|")
    for mode in modes:
        cells = []
        for s, m in CELLS:
            ser = series(mode, s, m)
            if not ser:
                cells.append("—")
                continue
            idx = sorted(ser)
            cells.append(f"{stat([ser[i] for i in idx], [tags[i] for i in idx] if m == 'geneval' else None):.4f}")
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")

    lines += ["", f"## Paired difference vs `{a.ref}` (mean [95% bootstrap CI]); bold = CI excludes 0", ""]
    lines.append("| mode | " + " | ".join(f"{s}:{m}" for s, m in CELLS) + " |")
    lines.append("|---" * (len(CELLS) + 1) + "|")
    for mode in modes:
        if mode == a.ref:
            continue
        cells = []
        for s, m in CELLS:
            x, r = series(mode, s, m), series(a.ref, s, m)
            idx = sorted(set(x) & set(r))
            if not idx:
                cells.append("—")
                continue
            d, lo, hi = paired_ci([x[i] for i in idx], [r[i] for i in idx], [tags[i] for i in idx] if m == "geneval" else None)
            txt = f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            cells.append(f"**{txt}**" if lo > 0 or hi < 0 else txt)
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
