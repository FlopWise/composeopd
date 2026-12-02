"""Intervals that include training-seed variance: a two-level bootstrap that resamples the training
seeds of each student group and then the prompts, next to the usual prompt-only bootstrap. Groups with the same number of runs
are paired by position (same seed); a published model (a mode under --compose) has no training seed and is held fixed.
  python scripts/sd3/seed_bootstrap.py --cmp "ZF=opd_dopdS_fg_1g_ep100,opd_dopdS_fg_s1_1g_ep100,opd_dopdS_fg_s2_1g_ep100:RS=..." \
      --metrics geneval:geneval --out runs/sd3/students/seed_bootstrap.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "opd"))
from summarize_d2 import stat  # noqa: E402
from summarize_students import load_rows  # noqa: E402


def series(rows, run, st, metric, idx):
    return np.array([rows[(run, st, i)][metric] for i in idx], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compose", default="runs/sd3/compose")
    ap.add_argument("--students", default="runs/sd3/students")
    ap.add_argument("--cmp", nargs="+", required=True, help="A=run,run,...:B=run,... or B=<compose mode>")
    ap.add_argument("--metrics", nargs="+", default=["geneval:geneval", "ocr:ocr", "pickscore:pickscore"], help="set:metric")
    ap.add_argument("--max_idx", type=int, default=512)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = load_rows(Path(a.compose), max_idx=a.max_idx)
    tag_file = max(Path(a.compose).glob("*/geneval/prompts.jsonl"), key=lambda p: len(p.read_text().splitlines()))
    tags = {m["idx"]: m.get("tag") for m in map(json.loads, tag_file.read_text().splitlines())}
    lines = ["# Intervals with training-seed variance", "",
             "Two-level bootstrap: training seeds, then prompts; 95% intervals. GenEval is the per-tag average.", "",
             "| comparison | set:metric | difference | prompts only | seeds and prompts |", "|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for c in a.cmp:
        (na, ra), (nb, rb) = [(x.split("=", 1)[0], x.split("=", 1)[1].split(",")) for x in c.split(":")]
        for r in ra + rb:
            if not any(k[0] == r for k in rows):
                rows.update(load_rows(Path(a.students) / r, label=r, max_idx=a.max_idx))
        for sm in a.metrics:
            st, metric = sm.split(":")
            idx = sorted(k[2] for k in rows if k[0] == ra[0] and k[1] == st and metric in rows[k])
            idx = [i for i in idx if all((r, st, i) in rows and metric in rows[(r, st, i)] for r in ra + rb)]
            if not idx:
                continue
            A = np.stack([series(rows, r, st, metric, idx) for r in ra])
            B = np.stack([series(rows, r, st, metric, idx) for r in rb])
            tg = [tags[i] for i in idx] if metric == "geneval" else None
            d = stat(A.mean(0), tg) - stat(B.mean(0), tg)
            p_only, both = [], []
            n = len(idx)
            for _ in range(a.n_boot):
                i = rng.integers(0, n, n)
                t = None if tg is None else [tg[j] for j in i]
                p_only.append(stat(A.mean(0)[i], t) - stat(B.mean(0)[i], t))
                sa = rng.integers(0, len(ra), len(ra))
                sb = sa if len(rb) == len(ra) else rng.integers(0, len(rb), len(rb))
                both.append(stat(A[sa].mean(0)[i], t) - stat(B[sb].mean(0)[i], t))
            lo1, hi1 = np.percentile(p_only, [2.5, 97.5])
            lo2, hi2 = np.percentile(both, [2.5, 97.5])
            lines.append(f"| {na} − {nb} | {sm} | {d:+.4f} | [{lo1:+.4f}, {hi1:+.4f}] | [{lo2:+.4f}, {hi2:+.4f}] |")
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
