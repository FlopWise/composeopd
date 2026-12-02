"""Extend a held-out training prompt set for the do-no-harm probe.

The first len(base) prompts are the base set, unchanged and in order: compose_sample's initial noise depends only on the
batch start index (at --bs 16), so the extended set reproduces the base set's samples. The remaining prompts are drawn
without replacement, with a fixed seed, from DiffusionOPD's training prompts of the domain (duplicates removed, file
order), excluding its test prompts and the base set. GenEval's train_metadata.jsonl repeats prompts, and the base set follows
the tag mix of its rows, so the new rows are drawn over the rows (a repeated prompt is more likely), then deduplicated.
  python scripts/sd3/make_train_prompts.py --domain ocr --base data/prompts/ocr_train128.txt --n 512 --seed 1 \
      --out data/prompts/ocr_train512.txt
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "third_party/DiffusionOPD/dataset"


def read(path: Path) -> list[str]:
    return [ln for ln in path.read_text().splitlines() if ln.strip()]


def geneval_rows(base_path: Path, n: int, seed: int) -> list[str]:
    """The base rows and n - len(base) new ones, as JSON lines of the training metadata."""
    base = read(base_path)
    rows = [json.loads(ln) for ln in read(DATA / "geneval/train_metadata.jsonl")]
    test = {json.loads(ln)["prompt"] for ln in read(DATA / "geneval/test_metadata.jsonl")}
    seen = {json.loads(ln)["prompt"] for ln in base}
    assert not test & seen, "base set overlaps the test prompts"
    assert seen <= {r["prompt"] for r in rows}, "base set is not drawn from the training prompts"
    random.Random(seed).shuffle(rows)
    extra = []
    for r in rows:
        if r["prompt"] not in test and r["prompt"] not in seen and len(extra) < n - len(base):
            seen.add(r["prompt"])
            extra.append(json.dumps(r))
    return base + extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["geneval", "ocr", "pickscore"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.domain == "geneval":
        out = geneval_rows(Path(a.base), a.n, a.seed)
        Path(a.out).write_text("\n".join(out) + "\n")
        print(f"{a.out}: {len(out)} rows (seed {a.seed})")
        return
    base = read(Path(a.base))
    test = set(read(DATA / a.domain / "test.txt"))
    train = list(dict.fromkeys(read(DATA / a.domain / "train.txt")))
    assert not test & set(base), "base set overlaps the test prompts"
    assert set(base) <= set(train), "base set is not drawn from the training prompts"
    pool = [p for p in train if p not in test and p not in set(base)]
    extra = random.Random(a.seed).sample(pool, a.n - len(base))
    Path(a.out).write_text("\n".join(base + extra) + "\n")
    print(f"{a.out}: {len(base)} base + {len(extra)} new (pool {len(pool)}, seed {a.seed})")


if __name__ == "__main__":
    main()
