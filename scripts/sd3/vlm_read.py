"""Independent reading of the text in OCR-prompt images. Qwen3-VL transcribes each image without seeing the
prompt, and the transcript gets the formula of the OCR reward (scripts/sd3/score_images.py:_ocr_score). The OCR teachers were
trained on PaddleOCR, so this is a second reader; the pairwise judge (vlm_judge.py) sees the prompt and cannot read text.
  transcribe: .venv-sglang/bin/python scripts/sd3/vlm_read.py --out runs/sd3/read --dirs NAME=<mode dir> ... [--max_idx 128]
  validity:   .venv-sglang/bin/python scripts/sd3/vlm_read.py --out runs/sd3/read --dirs NAME=<mode dir> ... --validity
  compare:    .venv-sglang/bin/python scripts/sd3/vlm_read.py --out runs/sd3/read --dirs ... --group PS13=a,b,c --compare PS13:released
<mode dir> holds ocr/<idx>.png and ocr/prompts.jsonl; its parent holds the scores*_per_image.jsonl (PaddleOCR, PickScore).
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

READ_PROMPT = ("Read all the text visible in this image and write it out exactly as it appears, in reading order, with nothing "
               "else. If there is no readable text, write NONE.")


def target_of(prompt: str) -> str:
    """The text an OCR prompt asks for, as in the OCR reward: first quoted part, no spaces, lower case."""
    return prompt.split('"')[1].replace(" ", "").lower() if '"' in prompt else ""


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def read_score(text: str, target: str) -> float:
    """1 if the target appears in the transcript, else 1 - distance / len(target), floored at 0 (the OCR reward's formula)."""
    text = re.sub(r"\s+", "", text).lower()
    if target in text:
        return 1.0
    return 1.0 - min(edit_distance(text, target), len(target)) / len(target)


def ranks(x):
    """Average ranks: many images tie at score 1, and an arbitrary order among them would deflate the correlation."""
    x = np.asarray(x, float)
    order = np.argsort(x)
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(x, y) -> float:
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def boot_ci(per_prompt: dict, n_boot: int = 2000, seed: int = 0):
    """Mean over prompts of the per-prompt values and its 95% bootstrap CI; prompts are the unit."""
    v = np.array([np.mean(x) for x in per_prompt.values()], float)
    rng = np.random.default_rng(seed)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
    return float(v.mean()), *np.percentile(bs, [2.5, 97.5])


def transcribe(dirs: dict, out: Path, max_idx, batch: int, model_path: str):
    from vlm_judge import HFJudge

    judge = HFJudge(model_path, 1, batch)
    out.mkdir(parents=True, exist_ok=True)
    for name, d in dirs.items():
        f = out / f"{name}.jsonl"
        done = {json.loads(ln)["idx"] for ln in f.read_text().splitlines()} if f.exists() else set()
        rows = [json.loads(ln) for ln in (Path(d) / "ocr/prompts.jsonl").read_text().splitlines()]
        rows = [r for r in rows if r["idx"] not in done and (max_idx is None or r["idx"] < max_idx) and target_of(r["prompt"])]
        with f.open("a") as w:
            for b0 in range(0, len(rows), batch):
                part = rows[b0 : b0 + batch]
                msgs = [[{"role": "user", "content": [{"type": "image", "url": str(Path(d) / f"ocr/{r['idx']:05d}.png")},
                                                      {"type": "text", "text": READ_PROMPT}]}] for r in part]
                for r, text in zip(part, judge._generate(msgs)):
                    w.write(json.dumps({"idx": r["idx"], "prompt": r["prompt"], "text": text, "read": read_score(text, target_of(r["prompt"]))}) + "\n")
                w.flush()
        print(f"{name}: {len(rows)} images read", flush=True)


def load(out: Path, name: str, max_idx=None) -> dict:
    rows = [json.loads(ln) for ln in (out / f"{name}.jsonl").read_text().splitlines()]
    return {r["idx"]: r for r in rows if max_idx is None or r["idx"] < max_idx}


def validity(dirs: dict, out: Path, max_idx):
    """The reader must agree with PaddleOCR, on pairs where the two clearly differ, and must not read a target it was not shown."""
    from judge_validity import scores_of

    recs = {n: load(out, n, max_idx) for n in dirs}
    paddle = {n: {i: scores_of(str(Path(d))).get(("ocr", i), {}) for i in recs[n]} for n, d in dirs.items()}
    xs, ys = [], []
    for n in dirs:
        for i, r in recs[n].items():
            if "ocr" in paddle[n][i]:
                xs.append(r["read"])
                ys.append(paddle[n][i]["ocr"])
    rho = spearman(xs, ys)
    hits, pretty = {}, {}
    for a, b in itertools.combinations(dirs, 2):
        for i in set(recs[a]) & set(recs[b]):
            pa, pb = paddle[a][i], paddle[b][i]
            if "ocr" not in pa or "ocr" not in pb or abs(pa["ocr"] - pb["ocr"]) < 0.5:
                continue
            hi, lo = (a, b) if pa["ocr"] > pb["ocr"] else (b, a)
            hit = float(recs[hi][i]["read"] > recs[lo][i]["read"])
            hits.setdefault(i, []).append(hit)
            if "pickscore" in paddle[lo][i] and "pickscore" in paddle[hi][i] and paddle[lo][i]["pickscore"] > paddle[hi][i]["pickscore"]:
                pretty.setdefault(i, []).append(hit)
    wrong = []
    for n in dirs:
        idx = sorted(recs[n])
        for i, j in zip(idx, idx[1:] + idx[:1]):
            wrong.append(read_score(recs[n][i]["text"], target_of(recs[n][j]["prompt"])))
    right = [r["read"] for n in dirs for r in recs[n].values()]
    h, hl, hh = boot_ci(hits)
    v1, v2, v3 = rho >= 0.6, h >= 0.8 and hl >= 0.7, float(np.mean(wrong)) <= 0.2
    lines = ["# Second text reader (Qwen3-VL) vs PaddleOCR", "", f"images: {len(xs)}; models: {', '.join(dirs)}", "",
             "| check | value | required | pass |", "|---|---|---|---|",
             f"| Spearman of the two readers | {rho:.3f} | >= 0.6 | {'yes' if v1 else 'no'} |",
             f"| clear pairs (PaddleOCR gap >= 0.5): same image better | {h:.3f} [{hl:.3f}, {hh:.3f}], {sum(map(len, hits.values()))} pairs, {len(hits)} prompts | >= 0.8, CI low >= 0.7 | {'yes' if v2 else 'no'} |",
             f"| score against another prompt's target | {np.mean(wrong):.3f} (own target {np.mean(right):.3f}) | <= 0.2 | {'yes' if v3 else 'no'} |"]
    if pretty:
        p, pl, ph = boot_ci(pretty)
        v4 = sum(map(len, pretty.values())) < 30 or (p >= 0.75)
        lines.append(f"| clear pairs where the worse text is the prettier image | {p:.3f} [{pl:.3f}, {ph:.3f}], {sum(map(len, pretty.values()))} pairs | >= 0.75 if >= 30 pairs | {'yes' if v4 else 'no'} |")
    else:
        v4 = True
        lines.append("| clear pairs where the worse text is the prettier image | none | >= 0.75 if >= 30 pairs | yes |")
    lines += ["", f"Verdict: {'PASS' if v1 and v2 and v3 and v4 else 'FAIL'}"]
    text = "\n".join(lines)
    print(text)
    (out / "validity.md").write_text(text + "\n")


def compare(dirs: dict, groups: dict, pairs: list, out: Path, max_idx):
    from judge_validity import scores_of

    members = {**{n: [n] for n in dirs}, **groups}

    def per_prompt(name, key):
        vals = {}
        for m in members[name]:
            for i, r in load(out, m, max_idx).items():
                v = r["read"] if key == "read" else scores_of(str(Path(dirs[m]))).get(("ocr", i), {}).get("ocr")
                if v is not None:
                    vals.setdefault(i, []).append(v)
        return {i: float(np.mean(x)) for i, x in vals.items()}

    lines = ["# Text read by Qwen3-VL (read) and PaddleOCR on OCR test prompts; A − B, 95% CI over prompts, bold = excludes 0", "",
             "| A − B | n | read A / B | read A − B | PaddleOCR A − B |", "|---|---|---|---|---|"]
    for pair in pairs:
        a, b = pair.split(":")
        cells = []
        for key in ("read", "ocr"):
            x, y = per_prompt(a, key), per_prompt(b, key)
            idx = sorted(set(x) & set(y))
            m, lo, hi = boot_ci({i: [x[i] - y[i]] for i in idx})
            s = f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            cells.append(f"**{s}**" if lo > 0 or hi < 0 else s)
            if key == "read":
                head = f"{len(idx)} | {np.mean([x[i] for i in idx]):.4f} / {np.mean([y[i] for i in idx]):.4f}"
        lines.append(f"| {a} − {b} | {head} | {cells[0]} | {cells[1]} |")
    text = "\n".join(lines)
    print(text)
    (out / "read_compare.md").write_text(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/sd3/read")
    ap.add_argument("--dirs", nargs="*", default=[], help="NAME=<mode dir>")
    ap.add_argument("--model_path", default=None)
    ap.add_argument("--max_idx", type=int, default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--validity", action="store_true")
    ap.add_argument("--group", nargs="*", default=[], help="NAME=a,b,c: seeds averaged per prompt")
    ap.add_argument("--compare", nargs="*", default=[], help="A:B")
    a = ap.parse_args()
    out, dirs = Path(a.out), dict(kv.split("=", 1) for kv in a.dirs)
    if a.validity:
        validity(dirs, out, a.max_idx)
    elif a.compare:
        compare(dirs, {k: v.split(",") for k, v in (g.split("=", 1) for g in a.group)}, a.compare, out, a.max_idx)
    else:
        transcribe(dirs, out, a.max_idx, a.batch, a.model_path)


if __name__ == "__main__":
    main()
