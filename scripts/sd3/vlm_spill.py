"""Spillover: text the prompt did not ask for. Qwen3-VL reads images of prompts that request no text, without
seeing the prompt (vlm_read.py). An image counts as `text` if the reader reports any, and as `spill` if the reading contains a
content word of the prompt, i.e. the prompt's own words were rendered. The second is the stricter one: a natural scene can hold text.
  transcribe: .venv-sglang/bin/python scripts/sd3/vlm_spill.py --out runs/sd3/spill --dirs NAME=<mode dir> ... --model_path <dir>
  compare:    ... --out runs/sd3/spill --group PS13=a,b,c --compare PS13:released ...
--sets chooses the prompt sets (default the two test sets; a probe root has e.g. geneval_train128).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_read import READ_PROMPT, boot_ci  # noqa: E402

SETS = ["geneval", "drawbench200"]
STOP = {"photo", "with", "that", "this", "from", "there", "their", "above", "below", "right", "left", "image", "picture"}


def has_text(reading: str) -> bool:
    letters = re.sub(r"[^a-z0-9]", "", reading.lower())
    return len(letters) >= 2 and letters not in {"none", "notext", "noreadabletext"}


def spills(reading: str, prompt: str) -> bool:
    """A content word (4+ letters, not a stop word) of the prompt appears as a word of the reading."""
    if not has_text(reading):
        return False
    read = set(re.findall(r"[a-z]{4,}", reading.lower()))
    return bool((set(re.findall(r"[a-z]{4,}", prompt.lower())) - STOP) & read)


def transcribe(dirs, out, batch, model_path, sets):
    from vlm_judge import HFJudge

    judge = HFJudge(model_path, 1, batch)
    out.mkdir(parents=True, exist_ok=True)
    for name, d in dirs.items():
        f = out / f"{name}.jsonl"
        done = {(json.loads(ln)["set"], json.loads(ln)["idx"]) for ln in f.read_text().splitlines()} if f.exists() else set()
        with f.open("a") as w:
            for st in sets:
                if not (Path(d) / st / "prompts.jsonl").exists():
                    continue
                rows = [json.loads(ln) for ln in (Path(d) / st / "prompts.jsonl").read_text().splitlines()]
                rows = [r for r in rows if '"' not in r["prompt"] and (st, r["idx"]) not in done]
                for b0 in range(0, len(rows), batch):
                    part = rows[b0 : b0 + batch]
                    msgs = [[{"role": "user", "content": [{"type": "image", "url": str(Path(d) / st / f"{r['idx']:05d}.png")},
                                                          {"type": "text", "text": READ_PROMPT}]}] for r in part]
                    for r, text in zip(part, judge._generate(msgs)):
                        w.write(json.dumps({"set": st, "idx": r["idx"], "prompt": r["prompt"], "text": text,
                                            "has_text": has_text(text), "spill": spills(text, r["prompt"])}) + "\n")
                    w.flush()
                print(f"{name}/{st}: {len(rows)} images read", flush=True)


def compare(names, groups, pairs, out, sets):
    members = {**{n: [n] for n in names}, **groups}

    def per_prompt(name, key, st):
        vals = {}
        for m in members[name]:
            for ln in (out / f"{m}.jsonl").read_text().splitlines():
                r = json.loads(ln)
                if r["set"] == st:
                    vals.setdefault(r["idx"], []).append(float(r[key]))
        return {i: float(np.mean(x)) for i, x in vals.items()}

    lines = ["# Text on prompts that ask for none, read by Qwen3-VL; A − B, 95% CI over prompts, bold = excludes 0", "",
             "| A − B | set | n | any text A / B | any text A − B | prompt words A / B | prompt words A − B |", "|---|---|---|---|---|---|---|"]
    for pair in pairs:
        a, b = pair.split(":")
        for st in sets:
            cells = []
            for key in ("has_text", "spill"):
                x, y = per_prompt(a, key, st), per_prompt(b, key, st)
                idx = sorted(set(x) & set(y))
                if not idx:
                    cells += ["—", "—"]
                    continue
                m, lo, hi = boot_ci({i: [x[i] - y[i]] for i in idx})
                s = f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                cells += [f"{np.mean([x[i] for i in idx]):.4f} / {np.mean([y[i] for i in idx]):.4f}", f"**{s}**" if lo > 0 or hi < 0 else s]
            lines.append(f"| {a} − {b} | {st} | {len(idx)} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    (out / "spill_compare.md").write_text(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/sd3/spill")
    ap.add_argument("--dirs", nargs="*", default=[], help="NAME=<mode dir>")
    ap.add_argument("--model_path", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--group", nargs="*", default=[])
    ap.add_argument("--compare", nargs="*", default=[])
    ap.add_argument("--sets", nargs="*", default=SETS)
    a = ap.parse_args()
    out, dirs = Path(a.out), dict(kv.split("=", 1) for kv in a.dirs)
    if a.compare:
        compare(dirs, {k: v.split(",") for k, v in (g.split("=", 1) for g in a.group)}, a.compare, out, a.sets)
    else:
        transcribe(dirs, out, a.batch, a.model_path, a.sets)


if __name__ == "__main__":
    main()
