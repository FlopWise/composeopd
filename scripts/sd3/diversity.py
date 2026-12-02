"""Within-prompt diversity: for each model and prompt, pairwise distances between its S samples
(different initial noise). Run in .venv-eval.

Layout: <root>/seed<k>/<mode>/<set>/<idx>.png for k = 0..S-1 (from compose_sample.py --seed_offset).
Metrics per (mode, set): mean pairwise (1 - cos) of DINOv2 CLS features, mean pairwise LPIPS(alex), the Vendi score
of the DINOv2 cosine kernel (per prompt), and pooled precision / recall against the `base` samples of the same set
(Kynkäänniemi et al. 2019, k=3 nearest-neighbour balls in DINOv2 space; recall = how much of base's spread is covered).
  python scripts/sd3/diversity.py --root runs/sd3/diversity --out runs/sd3/diversity/diversity.md \
      --groups GATED3=teacher_student_gated,teacher_student_gated_s1,teacher_student_gated_s2 --pairs GATED3:ROUTE3
Groups average the per-prompt values of their members (training seeds); pairs report A - B with a paired
bootstrap 95% CI over prompts (same prompts and initial noises for every model), per set and over both sets.
Per-prompt values are cached in <root>/diversity.json; --cached skips the GPU pass and reuses them.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DINO = os.path.join(os.environ.get("COMPOSEOPD_MODELS", "models"), "dinov2-giant")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/sd3/diversity")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--groups", nargs="*", default=[], help="NAME=mode1,mode2,...")
    ap.add_argument("--pairs", nargs="*", default=[], help="A:B (modes or group names)")
    ap.add_argument("--cached", action="store_true", help="reuse per-prompt values from <root>/diversity.json")
    ap.add_argument("--alpha", type=float, default=0.05, help="CI level 1 - alpha of the pairs")
    a = ap.parse_args()
    root = Path(a.root)
    if a.cached:
        res = json.loads((root / "diversity.json").read_text())
    else:
        res = measure(root, a.device)
    report(root, res, a)


def measure(root, device):
    import lpips
    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained(DINO)
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    dino = AutoModel.from_pretrained(DINO, torch_dtype=dtype).to(device).eval()
    lp = lpips.LPIPS(net="alex").to(device).eval()
    seeds = sorted(root.glob("seed*"))
    groups = sorted({(p.parent.name, p.name) for s in seeds for p in s.glob("*/*") if p.is_dir()})
    res = defaultdict(dict)
    allfeats = {}
    for mode, st in groups:
        idxs = sorted(int(f.stem) for f in (seeds[0] / mode / st).glob("*.png"))
        dvals, lvals, vvals, used, feats = [], [], [], [], []
        for i in idxs:
            paths = [s / mode / st / f"{i:05d}.png" for s in seeds]
            if not all(p.exists() for p in paths):
                continue
            ims = [Image.open(p).convert("RGB") for p in paths]
            with torch.no_grad():
                f = dino(**proc(images=ims, return_tensors="pt").to(device, dtype)).pooler_output.float()
                f = torch.nn.functional.normalize(f, dim=-1)
                sim = f @ f.T
                n = len(ims)
                dvals.append(float((1 - sim)[~torch.eye(n, dtype=bool, device=sim.device)].mean()))
                ev = torch.linalg.eigvalsh((sim / n).double()).clamp_min(0)
                ev = ev[ev > 1e-12]
                vvals.append(float(torch.exp(-(ev * ev.log()).sum())))
                feats.append(f.cpu())
                t = torch.stack([torch.from_numpy(np.asarray(im.resize((256, 256)))).permute(2, 0, 1).float() / 127.5 - 1 for im in ims]).to(device)
                pairs = list(itertools.combinations(range(n), 2))
                l = lp(t[[p[0] for p in pairs]], t[[p[1] for p in pairs]]).flatten()
                lvals.append(float(l.mean()))
                used.append(i)
        res[mode][st] = dict(dino=float(np.mean(dvals)), lpips=float(np.mean(lvals)), vendi=float(np.mean(vvals)), n_prompts=len(dvals),
                             per_prompt={"idx": used, "dino": dvals, "lpips": lvals, "vendi": vvals})
        allfeats[(mode, st)] = torch.cat(feats)
        print(mode, st, {k: v for k, v in res[mode][st].items() if k != "per_prompt"}, flush=True)
    for (mode, st), F in allfeats.items():
        R = allfeats.get(("base", st))
        if R is not None:
            res[mode][st]["precision"], res[mode][st]["recall"] = precision_recall(R, F)
    (root / "diversity.json").write_text(json.dumps(res, indent=1))
    return res


def precision_recall(real, fake, k=3):
    """Improved precision / recall (Kynkäänniemi et al. 2019) with k-NN balls; real, fake: (N, D) features."""
    def radii(x):
        d = torch.cdist(x, x)
        return d.kthvalue(k + 1, dim=1).values  # k-th neighbour, excluding the point itself
    rr, rf = radii(real), radii(fake)
    precision = float((torch.cdist(fake, real) <= rr[None, :]).any(1).float().mean())
    recall = float((torch.cdist(real, fake) <= rf[None, :]).any(1).float().mean())
    return precision, recall


def _boot(d, n_boot=2000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return d.mean(), *np.percentile(bs, [50 * alpha, 100 - 50 * alpha])


def report(root, res, a):
    res = {m: dict(v) for m, v in res.items()}
    for g in a.groups:  # seed-averaged pseudo-models over prompts present in every member
        name, members = g.split("=", 1)
        members = [m for m in members.split(",")]
        res[name] = {}
        for st in set.intersection(*[set(res[m]) for m in members]):
            keys = [k for k in ("dino", "lpips", "vendi") if all(k in res[m][st]["per_prompt"] for m in members)]
            pps = [dict(zip(res[m][st]["per_prompt"]["idx"], zip(*[res[m][st]["per_prompt"][k] for k in keys]))) for m in members]
            idx = sorted(set.intersection(*[set(p) for p in pps]))
            pp = {"idx": idx}
            for j, k in enumerate(keys):
                pp[k] = [float(np.mean([p[i][j] for p in pps])) for i in idx]
            res[name][st] = dict(n_prompts=len(idx), per_prompt=pp, **{k: float(np.mean(pp[k])) for k in keys})
            for k in ("precision", "recall"):
                if all(k in res[m][st] for m in members):
                    res[name][st][k] = float(np.mean([res[m][st][k] for m in members]))
    sets = sorted({st for m in res for st in res[m]})
    lines = ["| model | " + " | ".join(f"{s}: DINOv2 dist / LPIPS" for s in sets) + " |", "|---" * (len(sets) + 1) + "|"]
    for mode in res:
        lines.append(f"| {mode} | " + " | ".join(f"{res[mode][s]['dino']:.4f} / {res[mode][s]['lpips']:.4f}" if s in res[mode] else "—" for s in sets) + " |")
    if any("vendi" in res[m][s] for m in res for s in res[m]):
        f = lambda r, k: f"{r[k]:.3f}" if k in r else "—"  # noqa: E731
        lines += ["", "| model | " + " | ".join(f"{s}: Vendi / precision / recall vs base" for s in sets) + " |", "|---" * (len(sets) + 1) + "|"]
        for mode in res:
            lines.append(f"| {mode} | " + " | ".join(f"{f(res[mode][s], 'vendi')} / {f(res[mode][s], 'precision')} / {f(res[mode][s], 'recall')}" if s in res[mode] else "—" for s in sets) + " |")
    if a.pairs:
        lines += ["", f"Paired A − B over prompts ({100 * (1 - a.alpha):.0f}% bootstrap CI; bold = CI excludes 0); `all` pools both sets", ""]
        cols = sets + ["all"]
        lines += ["| A − B | " + " | ".join(f"{c}: DINOv2 dist / LPIPS (/ Vendi)" for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for pair in a.pairs:
            A, B = pair.split(":")
            cells = []
            for c in cols:
                diffs = {"dino": [], "lpips": [], "vendi": []}
                for st in (sets if c == "all" else [c]):
                    if st not in res[A] or st not in res[B]:
                        continue
                    pa, pb = res[A][st]["per_prompt"], res[B][st]["per_prompt"]
                    ia, ib = dict(zip(pa["idx"], range(len(pa["idx"])))), dict(zip(pb["idx"], range(len(pb["idx"]))))
                    for i in sorted(set(ia) & set(ib)):
                        for k in diffs:
                            if k in pa and k in pb:
                                diffs[k].append(pa[k][ia[i]] - pb[k][ib[i]])
                if not diffs["dino"]:
                    cells.append("—")
                    continue
                txt = []
                for k in ("dino", "lpips", "vendi"):
                    if not diffs[k]:
                        continue
                    d, lo, hi = _boot(diffs[k], alpha=a.alpha)
                    t = f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                    txt.append(f"**{t}**" if lo > 0 or hi < 0 else t)
                cells.append(" / ".join(txt))
            lines.append(f"| {A} − {B} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
