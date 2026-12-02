"""DeQA-Score-Mix3 (no-reference image quality, 1-5) for generated images. Run inside .venv-deqa
(transformers 4.36.1: the checkpoint's remote code predates 4.46). Same layout and output format as
score_images.py, so the summaries merge it: <root>/<out_name>_per_image.jsonl with a "deqa" field.
  .venv-deqa/bin/python scripts/sd3/score_deqa.py --root runs/sd3/probe --out_name scores_deqa
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_images import list_dirs, load_images  # noqa: E402

DEQA = os.path.join(os.environ.get("COMPOSEOPD_MODELS", "models"), "DeQA-Score-Mix3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--sets", nargs="+", default=None)
    ap.add_argument("--max_idx", type=int, default=None)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--out_name", default="scores_deqa")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(DEQA, trust_remote_code=True, attn_implementation="eager",
                                                 torch_dtype=torch.float16, device_map="cuda:0")
    root = Path(a.root)
    per_image = defaultdict(dict)
    for mode, st, d, meta in list_dirs(root, a.only, None):
        if a.sets and st not in a.sets:
            continue
        if a.max_idx is not None:
            meta = [m for m in meta if m["idx"] < a.max_idx]
        vals = []
        with torch.no_grad():
            for i in range(0, len(meta), a.bs):
                vals += [float(x) for x in model.score(load_images(d, meta[i : i + a.bs]))]
        for m, v in zip(meta, vals):
            per_image[(mode, st, m["idx"])]["deqa"] = v
        print(f"deqa {mode}/{st} ({len(meta)}): {sum(vals) / max(len(vals), 1):.4f}", flush=True)
    with open(root / f"{a.out_name}_per_image.jsonl", "w") as f:
        for (mode, st, idx), v in sorted(per_image.items()):
            f.write(json.dumps({"mode": mode, "set": st, "idx": idx, **v}) + "\n")


if __name__ == "__main__":
    main()
