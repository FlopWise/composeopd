"""Compare OPD students against D2 references on the same prompts and initial noise (idx < 256).

  python scripts/opd/summarize_students.py --out runs/sd3/students/summary.md
Rows: base, routed experts ("route" = each set's own expert), inference-time gated_0.5 / additive,
and every evaluated student checkpoint runs/sd3/students/<run>_ep<N>. Paired diffs vs `route` and vs base.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sd3"))
from summarize_d2 import CELLS, DEQA_CELLS, DRAWBENCH_CELLS, INDEP_CELLS, paired_ci, stat  # noqa: E402

ROUTE = {"geneval": "teacher_geneval", "ocr": "teacher_ocr", "pickscore": "teacher_pickscore"}


def load_rows(path: Path, label=None, max_idx=256):
    rows = {}
    for f in sorted(path.glob("scores*_per_image.jsonl")):
        if "smoke" in f.name:
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["idx"] < max_idx:
                rows.setdefault((label or r["mode"], r["set"], r["idx"]), {}).update(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compose", default="runs/sd3/compose")
    ap.add_argument("--students", default="runs/sd3/students")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pairs", nargs="*", default=[], help="extra A:B student comparisons (A - B), e.g. opd_gated_g0.5_ep300:opd_route_ep300")
    ap.add_argument("--groups", nargs="*", default=[], help="NAME=run1,run2,... : per-image mean over seeds, usable in --pairs")
    ap.add_argument("--max_idx", type=int, default=256, help="prompts with idx < max_idx (512 after the n=512 re-evaluation)")
    ap.add_argument("--indep", action="store_true", help="report the independent rewards (HPSv2.1, UnifiedReward) instead")
    ap.add_argument("--drawbench", action="store_true", help="report the DrawBench (200 prompts) cells instead")
    ap.add_argument("--deqa", action="store_true", help="report DeQA-Score cells (scores_deqa files) instead")
    ap.add_argument("--refs", nargs="*", default=[], help="extra reference modes from --compose to list (e.g. teacher_merge4)")
    a = ap.parse_args()
    cols = DEQA_CELLS if a.deqa else DRAWBENCH_CELLS if a.drawbench else INDEP_CELLS if a.indep else CELLS
    rows = load_rows(Path(a.compose), max_idx=a.max_idx)
    students = sorted(p.name for p in Path(a.students).iterdir() if (p / "scores.json").exists())
    for s in students:
        rows.update(load_rows(Path(a.students) / s, label=s, max_idx=a.max_idx))
    # seed-averaged pseudo-models: per (set, idx), mean of each metric over the member runs
    for g in a.groups:
        name, members = g.split("=", 1)
        members = members.split(",")
        keys = {(k[1], k[2]) for k in rows if k[0] == members[0]}
        for st, idx in keys:
            rs = [rows.get((m, st, idx)) for m in members]
            if any(r is None for r in rs):
                continue
            metrics = set.intersection(*[set(k for k, v in r.items() if isinstance(v, (int, float)) and k != "idx") for r in rs])
            rows[(name, st, idx)] = {m: float(np.mean([r[m] for r in rs])) for m in metrics}
        students.append(name)
    # synthetic "route" rows = each set's own expert
    for (mode, st, idx), r in list(rows.items()):
        if mode == ROUTE.get(st):
            rows[("route", st, idx)] = r
    tags = {}  # GenEval tags: every sample dir of the geneval set lists the same prompts; take the longest list
    tag_file = max(Path(a.compose).glob("*/geneval/prompts.jsonl"), key=lambda p: len(p.read_text().splitlines()))
    for line in tag_file.read_text().splitlines():
        m = json.loads(line)
        tags[m["idx"]] = m.get("tag")
    order = ["base", "route", "gated_0.5", "additive"] + a.refs + students

    def series(mode, s, metric):
        return {k[2]: rows[k][metric] for k in rows if k[0] == mode and k[1] == s and metric in rows[k]}

    def mean(mode, s, m):
        ser = series(mode, s, m)
        if not ser:
            return None
        idx = sorted(ser)
        return stat([ser[i] for i in idx], [tags[i] for i in idx] if m == "geneval" else None)

    lines = [f"## Means (idx < {a.max_idx}, same noise as D2; GenEval = per-tag average)", ""]
    lines.append("| model | " + " | ".join(f"{s}:{m}" for s, m in cols) + " |")
    lines.append("|---" * (len(cols) + 1) + "|")
    for mode in order:
        cells = [mean(mode, s, m) for s, m in cols]
        lines.append(f"| {mode} | " + " | ".join("—" if v is None else f"{v:.4f}" for v in cells) + " |")
    for ref in ["route", "gated_0.5"]:
        lines += ["", f"## Paired difference vs `{ref}` (95% bootstrap CI); bold = CI excludes 0", ""]
        lines.append("| model | " + " | ".join(f"{s}:{m}" for s, m in cols) + " |")
        lines.append("|---" * (len(cols) + 1) + "|")
        for mode in students:
            cells = []
            for s, m in cols:
                x, r = series(mode, s, m), series(ref, s, m)
                idx = sorted(set(x) & set(r))
                if not idx:
                    cells.append("—")
                    continue
                d, lo, hi = paired_ci([x[i] for i in idx], [r[i] for i in idx], [tags[i] for i in idx] if m == "geneval" else None, n_boot=1000)
                t = f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                cells.append(f"**{t}**" if lo > 0 or hi < 0 else t)
            lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    if a.pairs:
        lines += ["", "## Student vs student (A − B, paired, 95% bootstrap CI)", ""]
        lines.append("| A − B | " + " | ".join(f"{s}:{m}" for s, m in cols) + " |")
        lines.append("|---" * (len(cols) + 1) + "|")
        for pair in a.pairs:
            A, B = pair.split(":")
            cells = []
            for s, m in cols:
                x, r = series(A, s, m), series(B, s, m)
                idx = sorted(set(x) & set(r))
                if not idx:
                    cells.append("—")
                    continue
                d, lo, hi = paired_ci([x[i] for i in idx], [r[i] for i in idx], [tags[i] for i in idx] if m == "geneval" else None, n_boot=1000)
                t = f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                cells.append(f"**{t}**" if lo > 0 or hi < 0 else t)
            lines.append(f"| {A} − {B} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
