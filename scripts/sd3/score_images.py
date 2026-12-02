"""Score composed-sampling outputs (D2) with Flow-GRPO-style rewards. Run inside .venv-eval.

  python scripts/sd3/score_images.py --root runs/sd3/compose --metrics pickscore imagereward ocr geneval

Layout expected: <root>/<mode>/<set>/{00000.png, ..., prompts.jsonl}. Writes
<root>/scores_per_image.jsonl and <root>/scores.json, and prints a mode x (set, metric) matrix.
Applicability: pickscore / imagereward on every set, ocr on the ocr set (text in quotes),
geneval on the geneval set (uses its metadata).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MODELS = os.environ.get("COMPOSEOPD_MODELS", "models")  # shared model dir (scripts/env.sh)
PICKSCORE = f"{MODELS}/PickScore_v1"
IMAGEREWARD = f"{MODELS}/ImageReward"
CLIP_H = f"{MODELS}/CLIP-ViT-H-14-laion2B-s32B-b79K"
HPS_CKPT = str(ROOT / "reward_ckpts" / "HPS_v2.1_compressed.pt")
GENEVAL_TAGS = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]


def list_dirs(root: Path, only=None, limit=None):
    for mode_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if only and mode_dir.name not in only:
            continue
        for set_dir in sorted(p for p in mode_dir.iterdir() if (p / "prompts.jsonl").exists()):
            meta = [json.loads(l) for l in (set_dir / "prompts.jsonl").read_text().splitlines()]
            meta = [m for m in meta if (set_dir / f"{m['idx']:05d}.png").exists()][:limit]
            yield mode_dir.name, set_dir.name, set_dir, meta


def load_images(set_dir: Path, meta):
    return [Image.open(set_dir / f"{m['idx']:05d}.png").convert("RGB") for m in meta]


# --------------------------------------------------------------------------- scorers


class PickScore:
    def __init__(self, device):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch, self.device = torch, device
        self.proc = AutoProcessor.from_pretrained(PICKSCORE)
        self.model = AutoModel.from_pretrained(PICKSCORE).eval().to(device)

    def __call__(self, images, prompts, bs=32):
        torch, out = self.torch, []
        with torch.no_grad():
            for i in range(0, len(images), bs):
                im = self.proc(images=images[i : i + bs], return_tensors="pt").to(self.device)
                tx = self.proc(text=prompts[i : i + bs], padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
                ie = torch.nn.functional.normalize(self.model.get_image_features(**im), dim=-1)
                te = torch.nn.functional.normalize(self.model.get_text_features(**tx), dim=-1)
                out += (self.model.logit_scale.exp() * (ie * te).sum(-1)).tolist()
        return out


class ImageRewardScorer:
    def __init__(self, device):
        import ImageReward as RM

        self.model = RM.load(f"{IMAGEREWARD}/ImageReward.pt", med_config=f"{IMAGEREWARD}/med_config.json", device=device)

    def __call__(self, images, prompts):
        return [float(self.model.score(p, [im])) for im, p in zip(images, prompts)]


def _ocr_score(paths, prompts):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from Levenshtein import distance
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(use_angle_cls=False, lang="en", use_gpu=False, show_log=False)
    out = []
    for path, prompt in zip(paths, prompts):
        # identical to flow_grpo/ocr.py (Flow-GRPO / DiffusionOPD OCR reward)
        target = prompt.split('"')[1].replace(" ", "").lower() if '"' in prompt else ""
        if not target:
            out.append(None)
            continue
        try:
            res = ocr.ocr(np.array(Image.open(path).convert("RGB")), cls=False)
            text = "".join([r[1][0] if r[1][1] > 0 else "" for r in res[0]]) if res[0] else ""
            text = text.replace(" ", "").lower()
            dist = 0 if target in text else distance(text, target)
            dist = min(dist, len(target))
        except Exception as e:  # noqa: BLE001
            print("OCR failed:", e, file=sys.stderr)
            dist = len(target)
        out.append(1 - dist / len(target))
    return out


def _ocr_proc(rank, paths, prompts, queue):
    queue.put((rank, _ocr_score(paths, prompts)))
    queue.close()
    queue.join_thread()
    os._exit(0)  # skip Paddle's atexit hooks, which can hang a multiprocessing worker on shutdown


def ocr_scores(set_dir, meta, workers):
    paths = [str(set_dir / f"{m['idx']:05d}.png") for m in meta]
    prompts = [m["prompt"] for m in meta]
    ctx = get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_ocr_proc, args=(i, paths[i::workers], prompts[i::workers], queue)) for i in range(workers)]
    for p in procs:
        p.start()
    parts = dict(queue.get() for _ in procs)
    for p in procs:
        p.join(timeout=30)
        if p.is_alive():
            p.kill()
    out = [None] * len(paths)
    for i in range(workers):
        out[i::workers] = parts[i]
    return out


class HPSv2:
    """HPSv2.1 (ViT-H-14 + HPS_v2.1_compressed.pt); score = cos(image, text) as in the HPSv2 repo / Flow-GRPO."""

    def __init__(self, device):
        import open_clip
        import torch

        self.torch, self.device = torch, device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms("ViT-H-14", pretrained=f"{CLIP_H}/open_clip_pytorch_model.bin", device=device)
        self.model.load_state_dict(torch.load(HPS_CKPT, map_location="cpu")["state_dict"])
        self.model.eval()
        self.tok = open_clip.get_tokenizer("ViT-H-14")

    def __call__(self, images, prompts, bs=32):
        torch, out = self.torch, []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(images), bs):
                x = torch.stack([self.preprocess(im) for im in images[i : i + bs]]).to(self.device)
                ie = self.model.encode_image(x, normalize=True)
                te = self.model.encode_text(self.tok(prompts[i : i + bs]).to(self.device), normalize=True)
                out += (ie * te).sum(-1).float().tolist()
        return out


UR_QUESTION = (  # verbatim from DiffusionOPD flow_grpo/unifiedreward_scorer.py
    "<image>\nYou are given a text caption and a generated image based on that caption. Your task is to evaluate this image "
    "based on two key criteria:\n1. Alignment with the Caption: Assess how well this image aligns with the provided caption. "
    "Consider the accuracy of depicted objects, their relationships, and attributes as described in the caption.\n2. Overall "
    "Image Quality: Examine the visual quality of this image, including clarity, detail preservation, color accuracy, and "
    "overall aesthetic appeal.\nBased on the above criteria, assign a score from 1 to 5 after 'Final Score:'.\nYour task is "
    "provided as follows:\nText Caption: [{prompt}]"
)


class UnifiedReward:
    """UnifiedReward-7b-v1.5 pointwise score (1-5) via an sglang OpenAI-compatible server
    (scripts/sd3/serve_unifiedreward.sh). Unparseable replies -> None (dropped from the paired comparison)."""

    def __init__(self, url, workers=64):
        self.url, self.workers = url.rstrip("/") + "/chat/completions", workers
        self.failed = 0

    def _one(self, path, prompt):
        import base64
        import re
        import urllib.request

        img = base64.b64encode(Path(path).read_bytes()).decode()
        body = {
            "model": "UnifiedReward-7b-v1.5",
            "temperature": 0,
            "max_tokens": 512,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image;base64,{img}"}},
                {"type": "text", "text": UR_QUESTION.format(prompt=prompt)},
            ]}],
        }
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer flowgrpo"})
        for _ in range(3):
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    text = json.loads(r.read())["choices"][0]["message"]["content"]
                m = re.search(r"Final Score:\s*([1-5](?:\.\d+)?)", text)
                return float(m.group(1)) if m else None
            except Exception as e:  # noqa: BLE001 - retry transient server errors
                err = e
        print(f"unifiedreward request failed: {err}", flush=True)
        return None

    def __call__(self, set_dir, meta):
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(self.workers) as ex:
            out = list(ex.map(lambda m: self._one(set_dir / f"{m['idx']:05d}.png", m["prompt"]), meta))
        bad = sum(v is None for v in out)
        self.failed += bad
        if bad > 0.1 * len(out):  # server down or broken replies: fail instead of writing a mostly-empty score file
            raise RuntimeError(f"unifiedreward: {bad}/{len(out)} requests failed for {set_dir}")
        return out


class GenEval:
    def __init__(self, device):
        # The mmcv-full 1.7.2 wheel has no sm_90 kernels: on H200 ms_deformable_im2col_cuda only prints an error and
        # Mask2Former returns garbage (GenEval ~0). mmcv's pure-PyTorch MSDeformAttn matches the A800 CUDA kernel on
        # 48/48 images, so use it everywhere.
        import mmcv.ops.multi_scale_deform_attn as msda

        class _MSDAPyTorch:
            @staticmethod
            def apply(value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step):
                return msda.multi_scale_deformable_attn_pytorch(value, spatial_shapes, sampling_locations, attention_weights)

        msda.MultiScaleDeformableAttnFunction = _MSDAPyTorch
        sys.path.insert(0, str(ROOT / "third_party" / "DiffusionOPD"))
        from flow_grpo.gen_eval import load_geneval

        self.fn = load_geneval(device)

    def __call__(self, images, metas, bs=16):
        correct, strict, tags = [], [], []
        for i in range(0, len(images), bs):
            _, rewards, strict_rewards, _, _ = self.fn(images[i : i + bs], metas[i : i + bs], only_strict=False)
            correct += rewards
            strict += strict_rewards
        return correct, strict


# --------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/sd3/compose")
    ap.add_argument("--metrics", nargs="+", default=["pickscore", "imagereward", "ocr", "geneval"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ocr_workers", type=int, default=32)
    ap.add_argument("--only", nargs="+", default=None, help="restrict to these mode directories")
    ap.add_argument("--limit", type=int, default=None, help="score only the first k images per group (smoke test)")
    ap.add_argument("--out_name", default="scores")
    ap.add_argument("--ur_url", default="http://127.0.0.1:17140/v1", help="sglang server for --metrics unifiedreward")
    ap.add_argument("--max_idx", type=int, default=None, help="only prompts with idx < max_idx (align with n=256 student evals)")
    ap.add_argument("--sets", nargs="+", default=None, help="restrict to these prompt sets")
    ap.add_argument("--merge", action="store_true", help="update the given metrics inside an existing <out_name> file (e.g. rescore geneval)")
    a = ap.parse_args()
    root = Path(a.root)
    groups = list(list_dirs(root, a.only, a.limit))
    all_groups = groups  # tags for every set, so --sets + --merge can still aggregate the merged rows
    if a.sets:
        groups = [g for g in groups if g[1] in a.sets]
    if a.max_idx is not None:
        groups = [(mo, st, d, [m for m in meta if m["idx"] < a.max_idx]) for mo, st, d, meta in groups]
    per_image = defaultdict(dict)  # (mode, set, idx) -> metrics
    prev = root / f"{a.out_name}_per_image.jsonl"
    if a.merge and prev.exists():
        for line in prev.read_text().splitlines():
            r = json.loads(line)
            per_image[(r.pop("mode"), r.pop("set"), r.pop("idx"))].update(r)

    def put(mode, set_name, meta, name, vals):
        for m, v in zip(meta, vals):
            if v is not None:
                per_image[(mode, set_name, m["idx"])][name] = v

    if "pickscore" in a.metrics or "imagereward" in a.metrics:
        scorers = {}
        if "pickscore" in a.metrics:
            scorers["pickscore"] = PickScore(a.device)
        if "imagereward" in a.metrics:
            scorers["imagereward"] = ImageRewardScorer(a.device)
        for mode, set_name, d, meta in groups:
            ims, prompts = load_images(d, meta), [m["prompt"] for m in meta]
            for name, fn in scorers.items():
                put(mode, set_name, meta, name, fn(ims, prompts))
            print(f"scored {mode}/{set_name} ({len(meta)})", flush=True)
        del scorers
    if "hpsv2" in a.metrics:
        hps = HPSv2(a.device)
        for mode, set_name, d, meta in groups:
            put(mode, set_name, meta, "hpsv2", hps(load_images(d, meta), [m["prompt"] for m in meta]))
            print(f"hpsv2 {mode}/{set_name} ({len(meta)})", flush=True)
        del hps
    if "unifiedreward" in a.metrics:
        ur = UnifiedReward(a.ur_url)
        for mode, set_name, d, meta in groups:
            put(mode, set_name, meta, "unifiedreward", ur(d, meta))
            print(f"unifiedreward {mode}/{set_name} ({len(meta)}), failed so far {ur.failed}", flush=True)
    if "ocr" in a.metrics:
        for mode, set_name, d, meta in groups:
            if set_name.split("_")[0] == "ocr":
                put(mode, set_name, meta, "ocr", ocr_scores(d, meta, a.ocr_workers))
                print(f"ocr {mode}/{set_name}", flush=True)
    if "geneval" in a.metrics:
        ge = GenEval(a.device)
        for mode, set_name, d, meta in groups:
            if set_name.split("_")[0] == "geneval":
                correct, strict = ge(load_images(d, meta), meta)
                put(mode, set_name, meta, "geneval", correct)
                put(mode, set_name, meta, "geneval_strict", strict)
                print(f"geneval {mode}/{set_name}", flush=True)

    with open(root / f"{a.out_name}_per_image.jsonl", "w") as f:
        for (mode, set_name, idx), v in sorted(per_image.items()):
            f.write(json.dumps({"mode": mode, "set": set_name, "idx": idx, **v}) + "\n")

    # aggregate; GenEval overall = mean over task tags of per-tag accuracy (standard GenEval protocol)
    agg = defaultdict(lambda: defaultdict(list))
    tag_of = {}
    for mode, set_name, d, meta in all_groups:
        for m in meta:
            tag_of[(mode, set_name, m["idx"])] = m.get("tag")
    for key, v in per_image.items():
        mode, set_name, _ = key
        for name, val in v.items():
            agg[(mode, set_name)][name].append(val)
            if name == "geneval":
                agg[(mode, set_name)][f"geneval/{tag_of[key]}"].append(val)
    table = {}
    for (mode, set_name), d in agg.items():
        row = {k: float(np.mean(v)) for k, v in d.items()}
        tags = [row[f"geneval/{t}"] for t in GENEVAL_TAGS if f"geneval/{t}" in row]
        if tags:
            row["geneval_overall"] = float(np.mean(tags))
        row["n"] = len(next(iter(d.values())))
        table[f"{mode}|{set_name}"] = row
    (root / f"{a.out_name}.json").write_text(json.dumps(table, indent=1))
    cols = [("geneval", "geneval_overall"), ("geneval", "pickscore"), ("geneval", "imagereward"),
            ("ocr", "ocr"), ("ocr", "pickscore"), ("ocr", "imagereward"),
            ("pickscore", "pickscore"), ("pickscore", "imagereward")]
    modes = sorted({k.split("|")[0] for k in table})
    print("| mode | " + " | ".join(f"{s}:{m}" for s, m in cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for mode in modes:
        cells = []
        for s, m in cols:
            v = table.get(f"{mode}|{s}", {}).get(m)
            cells.append("—" if v is None else f"{v:.4f}")
        print(f"| {mode} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
