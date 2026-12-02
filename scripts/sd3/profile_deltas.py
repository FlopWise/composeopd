"""D1 diagnostic: per-step velocity deltas of Flow-GRPO experts w.r.t. the base model,
measured on the base model's own (on-policy) ODE trajectories.

For each prompt domain and step j it records
  dv2[k]      E ||v_k - v_base||^2 / dim          (raw velocity gap, cf. the toy study)
  traj2[k]    dt_j^2 * dv2[k]                     (the gap's contribution to the next state = ODE closed-form KL)
  rel[k]      ||v_k - v_base|| / ||v_base||
  norm[k]     ||v_k|| / ||v_base||                (RL norm inflation, cf. NormGuard)
  cos[k|l]    cos(v_k - v_base, v_l - v_base)     (conflict between experts)

An expert queried at its own CFG c_k (--teacher_cfg, e.g. geneval=1.0 for the CFG-free DiffusionOPD GenEval teacher)
has v_k = v_k(c_k) and v_base = v_base(cfg) above (the cross-CFG delta used in training). With the base's guidance gap
g = v_base(cfg) − v_base(c_k) (same forward pass) and the same-CFG delta s = v_k(c_k) − v_base(c_k) = cross + g:
  absorb[k]    <s, g> / |g|²                       1: the expert carries the extra guidance itself ("guided base +
                                                   tilt", the cross delta is the tilt); 0: it does not (the same-CFG
                                                   delta is the tilt); per prompt domain
  gap[k]       |g| / |v_base|
  rel_same[k]  |s| / |v_base|
  rel_perp[k]  |s − absorb g| / |v_base|           (the part of either delta orthogonal to the guidance gap)
--follow <expert> follows that field's ODE trajectory instead of the base (e.g. the released student, passed with
--teacher student=<lora>; it is not profiled).

  python scripts/sd3/profile_deltas.py --n 256 --out runs/sd3/profile   # GPU
  python scripts/sd3/profile_deltas.py --device cpu --n 1 --res 128 --steps 2 --sets ocr   # smoke test
  python scripts/sd3/profile_deltas.py --teacher geneval=<GenEvalTeacher> --teacher ocr=<OCRTeacher> \
      --teacher pickscore=<AesTeacher> --teacher student=<Student> --teacher_cfg geneval=1.0 --follow student \
      --n 64 --out runs/sd3/profile_dopd_gcfg1   # guidance absorption of the CFG-free GenEval teacher
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from sd3_common import DEFAULT_MODEL, encode, init_latents, load_pipeline, load_prompts, parse_teachers, schedule, uncond_cond, velocity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--teacher", action="append", help="name=path (repeatable); default: 3 Flow-GRPO experts")
    ap.add_argument("--sets", nargs="+", default=["geneval", "ocr", "pickscore"])
    ap.add_argument("--n", type=int, default=256, help="prompts per set")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--out", default="runs/sd3/profile")
    ap.add_argument("--teacher_cfg", action="append", default=[], help="<expert>=<cfg>: query that expert at its own CFG")
    ap.add_argument("--follow", default="base", help="field whose ODE trajectory is followed (not profiled)")
    a = ap.parse_args()

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype]
    teachers = parse_teachers(a.teacher)
    t0 = time.time()
    pipe = load_pipeline(a.model, teachers, a.device, dtype)
    print(f"loaded in {time.time() - t0:.0f}s; experts: {list(teachers)}", flush=True)
    tcfg = {k: float(v) for k, v in (kv.split("=") for kv in a.teacher_cfg)}
    assert set(tcfg) <= set(teachers) and a.follow in ["base", *teachers], (tcfg, a.follow)
    names = [k for k in teachers if k != a.follow]
    path = Path(a.out) / "profile.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    out = json.loads(path.read_text()) if path.exists() else {"args": vars(a), "experts": names, "sets": {}}

    for set_name in a.sets:
        if set_name in out["sets"]:
            print(f"[{set_name}] already in {path}, skipping", flush=True)
            continue
        prompts = load_prompts(set_name, a.n)
        acc = defaultdict(lambda: torch.zeros(a.steps, dtype=torch.float64))
        count = 0
        for b0 in range(0, len(prompts), a.bs):
            batch = prompts[b0 : b0 + a.bs]
            embeds, pooled = encode(pipe, batch, a.device)
            timesteps, sigmas = schedule(pipe, a.steps, a.device)
            x = init_latents(pipe, len(batch), a.res, a.device, seed=b0).to(dtype)
            for j, t in enumerate(timesteps):
                vu, vc = uncond_cond(pipe, "base", x, t, embeds, pooled)
                vb = vu + a.cfg * (vc - vu)
                deltas, nb = {}, vb.flatten(1).norm(dim=1)
                for k in names:
                    ck = tcfg.get(k, a.cfg)
                    vk = velocity(pipe, k, x, t, embeds, pooled, ck)
                    d = (vk - vb).flatten(1)
                    deltas[k] = d
                    if ck != a.cfg:
                        g = ((a.cfg - ck) * (vc - vu)).flatten(1)
                        sd = d + g
                        coef = (sd * g).sum(1) / g.pow(2).sum(1).clamp_min(1e-12)
                        acc[f"absorb/{k}"][j] += coef.sum().item()
                        acc[f"gap/{k}"][j] += (g.norm(dim=1) / nb).sum().item()
                        acc[f"rel_same/{k}"][j] += (sd.norm(dim=1) / nb).sum().item()
                        acc[f"rel_perp/{k}"][j] += ((sd - coef[:, None] * g).norm(dim=1) / nb).sum().item()
                    dt2 = float(sigmas[j + 1] - sigmas[j]) ** 2
                    acc[f"dv2/{k}"][j] += d.pow(2).mean(1).sum().item()
                    acc[f"traj2/{k}"][j] += dt2 * d.pow(2).mean(1).sum().item()
                    acc[f"rel/{k}"][j] += (d.norm(dim=1) / nb).sum().item()
                    acc[f"norm/{k}"][j] += (vk.flatten(1).norm(dim=1) / nb).sum().item()
                for k, l in itertools.combinations(names, 2):
                    acc[f"cos/{k}|{l}"][j] += torch.nn.functional.cosine_similarity(deltas[k], deltas[l], dim=1).sum().item()
                vf = vb if a.follow == "base" else velocity(pipe, a.follow, x, t, embeds, pooled, tcfg.get(a.follow, a.cfg))
                x = (x.float() + (sigmas[j + 1] - sigmas[j]) * vf).to(dtype)  # on-policy: follow the base / the student
            count += len(batch)
            print(f"[{set_name}] {count}/{len(prompts)}  {time.time() - t0:.0f}s", flush=True)
        out["sets"][set_name] = {k: (v / count).tolist() for k, v in acc.items()}
        out["sets"][set_name]["sigma"] = sigmas[:-1].tolist()
        path.write_text(json.dumps(out, indent=1))  # save after every set so a kill loses at most one set

    for s, d in out["sets"].items():
        print(s)
        for k, v in d.items():
            print(f"  {k:28s}", " ".join(f"{x:.4f}" for x in v))


if __name__ == "__main__":
    main()
