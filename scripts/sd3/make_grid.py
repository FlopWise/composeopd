"""Qualitative grid: rows = prompts, cols = modes (same initial noise per row).
python scripts/sd3/make_grid.py runs/sd3/compose runs/sd3/figs --idx 3 57 121 200"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

MODES = ["base", "teacher_geneval", "teacher_ocr", "teacher_pickscore", "convex", "additive"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--idx", type=int, nargs="+", default=[3, 57, 121, 200])
    ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s = a.size
    for set_name in ["geneval", "ocr", "pickscore"]:
        meta = {json.loads(l)["idx"]: json.loads(l)["prompt"] for l in (root / "base" / set_name / "prompts.jsonl").read_text().splitlines()}
        grid = Image.new("RGB", (s * len(MODES), (s + 18) * len(a.idx) + 20), "white")
        d = ImageDraw.Draw(grid)
        for c, m in enumerate(MODES):
            d.text((c * s + 4, 4), m, fill="black")
        for r, i in enumerate(a.idx):
            y = 20 + r * (s + 18)
            d.text((4, y), meta[i][:150], fill="black")
            for c, m in enumerate(MODES):
                im = Image.open(root / m / set_name / f"{i:05d}.png").convert("RGB").resize((s, s))
                grid.paste(im, (c * s, y + 16))
        grid.save(out / f"d2_grid_{set_name}.jpg", quality=88)
    print("ok")


if __name__ == "__main__":
    main()
