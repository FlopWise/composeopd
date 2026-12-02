"""Prompt sets no model has been evaluated or trained on, for a confirmation on new prompts.
OCR and PickScore: the test prompts past idx 512, which no evaluation used. GenEval: its test set has only 41 prompts past the first 512,
so new prompts are built from its templates, classes and colors, excluding every test and training prompt. That leaves none for single_object and
counting, and only 20 for colors, so the set has 343 prompts in 4 tags.
  python3 scripts/sd3/make_fresh_prompts.py            (on a machine with third_party/DiffusionOPD)
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "data/prompts"
TRAIN = ROOT / "third_party/DiffusionOPD/dataset/geneval/train_metadata.jsonl"
NUM = {2: "two", 3: "three", 4: "four"}


def a(word):
    return ("an " if word[0] in "aeiou" else "a ") + word


def main():
    test = [json.loads(ln) for ln in (P / "geneval_test_metadata.jsonl").read_text().splitlines()]
    train = [json.loads(ln) for ln in TRAIN.read_text().splitlines()]
    used = {r["prompt"] for r in test} | {r["prompt"] for r in train}
    classes = sorted({i["class"] for r in test for i in r["include"]})
    colors = sorted({i["color"] for r in test for i in r["include"] if "color" in i})
    rels = sorted({i["position"][0] for r in test for i in r["include"] if "position" in i})
    plural = {}
    for r in test + train:
        if r["tag"] == "counting":
            m = re.fullmatch(r"a photo of (?:two|three|four) (.+)", r["prompt"])
            if m:
                plural[r["include"][0]["class"]] = m.group(1)
    pool = {t: [] for t in ["counting", "colors", "two_object", "color_attr", "position"]}
    for c in classes:
        if c in plural:
            for n, w in NUM.items():
                pool["counting"].append(dict(tag="counting", include=[dict({"class": c}, count=n)], exclude=[dict({"class": c}, count=n + 1)], prompt=f"a photo of {w} {plural[c]}"))
        for k in colors:
            pool["colors"].append(dict(tag="colors", include=[dict({"class": c}, count=1, color=k)], prompt=f"a photo of {a(k)} {c}"))
    for x in classes:
        for y in classes:
            if x == y:
                continue
            if x < y:
                pool["two_object"].append(dict(tag="two_object", include=[dict({"class": x}, count=1), dict({"class": y}, count=1)], prompt=f"a photo of {a(x)} and {a(y)}"))
            for rel in rels:
                pool["position"].append(dict(tag="position", include=[dict({"class": y}, count=1), dict({"class": x}, count=1, position=[rel, 0])], prompt=f"a photo of {a(x)} {rel} {a(y)}"))
            k, m = random.Random(f"{x}|{y}").sample(colors, 2)
            pool["color_attr"].append(dict(tag="color_attr", include=[dict({"class": x}, count=1, color=k), dict({"class": y}, count=1, color=m)], prompt=f"a photo of {a(k)} {x} and {a(m)} {y}"))
    unique = {r["prompt"]: r for r in test}.values()
    mix = Counter(r["tag"] for r in unique if r["tag"] != "single_object")
    total = sum(mix.values())
    rng = random.Random(20261103)
    rows = []
    for t in sorted(pool):
        fresh = sorted((r for r in pool[t] if r["prompt"] not in used), key=lambda r: r["prompt"])
        k = round(512 * mix[t] / total)
        print(t, "pool", len(pool[t]), "unused", len(fresh), "take", k)
        rows += rng.sample(fresh, min(k, len(fresh)))
    rng.shuffle(rows)
    rows = rows[:512]
    (P / "geneval_fresh.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("geneval_fresh", len(rows), Counter(r["tag"] for r in rows))
    for name in ["ocr", "pickscore"]:
        q = (P / f"{name}_test.txt").read_text().splitlines()[512:1024]
        (P / f"{name}_fresh.txt").write_text("\n".join(q) + "\n")
        print(f"{name}_fresh", len(q))


if __name__ == "__main__":
    main()
