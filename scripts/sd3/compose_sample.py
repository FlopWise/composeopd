"""D2 diagnostic: sample with composed expert velocity fields (no training).

Modes
  base                    base SD3.5-M
  teacher:<k>             single expert k
  route                   expert chosen by prompt set (geneval->geneval, ocr->ocr, else pickscore)
  convex                  mean of all expert velocities          = v_base + mean_k Δ_k
  additive                v_base + scale * sum_k Δ_k             (velocity-space task arithmetic)
  additive:<k1>+<k2>      additive over a subset
  probe:<k>:<gamma>       own-domain expert + gamma * Δ_k (one donor), for selecting per-domain gamma
  mix:<k1>:<g1>:<k2>:<g2>…  own-domain expert + Σ g_i * Δ_ki (a whole receiver row of the gamma matrix; joint check of
                          the per-donor selection); donors left out get gamma = 0
  diag:<a>[:<k1>:<g1>…]   (1 + a) * own delta + Σ g_i * Δ_ki, the diagonal of the gamma matrix (extrapolation);
                          diag:0 is route, and with donors diag:0:<k>:<g> is mix:<k>:<g>
  proj:<k>:<gamma>:<beta> as probe, but first removes beta x the part of Δ_k along the own delta Δ_in, only where they
                          agree: Δ_k − beta [<Δ_k, Δ_in> / |Δ_in|²]_+ Δ_in, inner products per sample (overlap-aware
                          composition; beta = 0 is probe)
  projt:<k>:<gamma>:<beta> same with inner products per 2x2 latent patch (one transformer token)
  cproj:<a>:<k>:<gamma>:<beta>  conflict-aware composition: Δ_a + gamma * (Δ_k − beta [<Δ_k, Δ_a> / |Δ_a|²]_− Δ_a)
                          with inner products per 2x2 latent token, i.e. Δ_k loses beta x its part that points against
                          the anchor delta Δ_a (only where they disagree; beta = 0 is Δ_a + gamma * Δ_k). The anchor a
                          replaces the set's own expert as receiver; k may be the own expert (e.g. cproj:selfopd:ocr:...)
  cprojs:<a>:<k>:<gamma>:<beta>:<s>  as cproj, but the gamma term only at steps with sigma <= s (Δ_a alone above)
  gated:<γ>               v_base + Δ_in + γ * Σ_{k≠in} Δ_k, where `in` is the prompt set's own expert (route)
  ties                    v_base + scale * TIES(Δ_1..Δ_K): trim small entries, elect sign, disjoint mean
                          (does not double-count a direction the experts share; see ties_merge)
  gcond:<k>:<gamma>       gamma-conditioned student k (opd/gamma_cond.py; its checkpoint-<n>/gamma_embedder.pt next to
                          the LoRA dir is loaded automatically) asked for composition weight gamma

  python scripts/sd3/compose_sample.py --modes base route convex additive --sets ocr pickscore geneval --n 512
--teacher_cfg <k>=<cfg> queries expert k at its own CFG (e.g. geneval=1.0 for the CFG-free DiffusionOPD GenEval teacher,
as in training with a per-teacher guidance_scale); the base and the other experts keep --cfg, so Δ_k = v_k(cfg_k) − v_base(cfg).
--donor_delta sets how such an expert's delta enters as a donor (gated / probe / mix / proj; its own-domain term is always
v_k(cfg_k)), with g = v_base(cfg) − v_base(cfg_k) from the same base forward pass:
  cross   Δ_k = v_k(cfg_k) − v_base(cfg)              (default; the expert read as "guided base + reward tilt")
  same    Δ_k = v_k(cfg_k) − v_base(cfg_k) = cross + g  (read as "base at its own CFG + reward tilt")
  perp    cross minus its component along g, per sample (drops any guidance difference, whichever reading holds)
The mode directories do not record it: use a separate --out per setting.
Images go to <out>/<mode>/<set>/<idx>.png with prompts in <out>/<mode>/<set>/prompts.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "opd"))
from compose_target import cfg_matched  # noqa: E402
from gamma_cond import GammaEmbedder, attach as attach_gamma, embed_dim  # noqa: E402
from sd3_common import DEFAULT_MODEL, decode, encode, init_latents, load_metadata, load_pipeline, parse_teachers, schedule
from sd3_common import uncond_cond
from sd3_common import velocity as _velocity

ROUTE = {"geneval": "geneval", "ocr": "ocr"}
TEACHER_CFG: dict[str, float] = {}  # --teacher_cfg overrides
DONOR_DELTA = "cross"  # --donor_delta


def velocity(pipe, name, x, t, embeds, pooled, cfg):
    return _velocity(pipe, name, x, t, embeds, pooled, TEACHER_CFG.get(name, cfg))


def base_velocity(pipe, x, t, embeds, pooled, cfg):
    """v_base(cfg) and the base's guidance direction vc - vu (so v_base(c) = v_base(cfg) + (c - cfg) * guid)."""
    vu, vc = uncond_cond(pipe, "base", x, t, embeds, pooled)
    return vu + cfg * (vc - vu), vc - vu


def donor_delta(pipe, k, x, t, embeds, pooled, cfg, vb, guid):
    """Δ_k of donor k, given v_base(cfg) and the base guidance direction from base_velocity."""
    d = velocity(pipe, k, x, t, embeds, pooled, cfg) - vb
    ck = TEACHER_CFG.get(k, cfg)
    return d if ck == cfg else cfg_matched(d, (cfg - ck) * guid, DONOR_DELTA)


def in_domain(set_name: str) -> str:
    """Expert of a prompt set's domain ("geneval_train128" -> geneval); other sets -> pickscore (general)."""
    return ROUTE.get(set_name.split("_")[0], "pickscore")


def ties_merge(deltas: list[torch.Tensor], keep: float = 0.5) -> torch.Tensor:
    """TIES-Merging applied per sample to velocity deltas (B, C, H, W) instead of weights.

    1. trim: keep the top `keep` fraction of |Δ_k| entries of each sample, zero the rest;
    2. elect: sign of the summed trimmed deltas per entry;
    3. disjoint mean: average only the trimmed deltas whose sign matches the elected one.
    Agreeing experts are averaged (no double counting); an entry only one expert touches keeps
    that expert's full value.
    """
    d = torch.stack(deltas)  # (K, B, C, H, W)
    k, b = d.shape[:2]
    flat = d.abs().reshape(k, b, -1)
    thr = torch.quantile(flat.float(), 1 - keep, dim=-1).reshape(k, b, 1, 1, 1)
    t = torch.where(d.abs() >= thr, d, torch.zeros_like(d))
    sign = torch.sign(t.sum(0, keepdim=True))
    agree = (torch.sign(t) == sign) & (t != 0)
    return (t * agree).sum(0) / agree.sum(0).clamp_min(1)


GAMMA_HOOKS: dict = {}  # gamma-conditioned students: name -> GammaHook on the shared backbone


def load_gamma_embedders(pipe, teachers: dict[str, str], device, dtype):
    for name, path in teachers.items():
        f = Path(path).parent / "gamma_embedder.pt"
        if f.exists():
            core = pipe.transformer.base_model.model
            emb = GammaEmbedder(embed_dim(core))
            emb.load_state_dict(torch.load(f, map_location="cpu"))
            GAMMA_HOOKS[name] = attach_gamma(core, emb.to(device=device, dtype=dtype).eval())


PROJ_STATS: list[dict] = []  # per step of proj / projt modes: how much the donor delta overlaps the own delta


def overlap_stats(t, dd: torch.Tensor, do: torch.Tensor) -> dict:
    """Per sample of (B, C, H, W) deltas: cosine, projection coefficient <dd, do> / |do|², and the share of 2x2 tokens
    where they agree (inner product > 0)."""
    dd, do = dd.float(), do.float()
    b, c, h, w = dd.shape
    dot, nd, no = (dd * do).flatten(1).sum(1), dd.flatten(1).norm(dim=1), do.flatten(1).norm(dim=1)
    tok = lambda z: z.reshape(b, c, h // 2, 2, w // 2, 2)  # noqa: E731
    agree = ((tok(dd) * tok(do)).sum((1, 3, 5)) > 0).float().flatten(1).mean(1)
    return {"t": float(t), "cos": (dot / (nd * no).clamp_min(1e-12)).tolist(), "coef": (dot / no.pow(2).clamp_min(1e-12)).tolist(),
            "agree_tok": agree.tolist()}


def project_out(dd: torch.Tensor, do: torch.Tensor, beta: float, patch: int = 0, sign: str = "agree") -> torch.Tensor:
    """dd − beta [<dd, do> / |do|²]_+ do for (B, C, H, W) deltas, over each sample (patch=0) or each patch x patch token.
    sign="conflict" uses [.]_− instead: removes the part of dd that points against do, where they disagree."""
    dd, do = dd.float(), do.float()
    part = (lambda c: c.clamp_min(0)) if sign == "agree" else (lambda c: c.clamp_max(0))  # noqa: E731
    assert sign in ("agree", "conflict"), sign
    if patch:
        b, c, h, w = dd.shape
        tok = lambda z: z.reshape(b, c, h // patch, patch, w // patch, patch)  # noqa: E731
        num, den = (tok(dd) * tok(do)).sum((1, 3, 5), keepdim=True), tok(do).pow(2).sum((1, 3, 5), keepdim=True)
        return dd - beta * (part(num / den.clamp_min(1e-12)) * tok(do)).reshape(b, c, h, w)
    num, den = (dd * do).flatten(1).sum(1), do.pow(2).flatten(1).sum(1)
    return dd - beta * part(num / den.clamp_min(1e-12)).view(-1, 1, 1, 1) * do


def composed_velocity(pipe, mode, set_name, experts, x, t, embeds, pooled, cfg, scale):
    experts = [k for k in experts if not k.startswith("student")]  # compositions use the RL experts only
    if mode == "base":
        return velocity(pipe, "base", x, t, embeds, pooled, cfg)
    if mode.startswith("teacher:"):
        if mode.split(":", 1)[1] in GAMMA_HOOKS:
            raise ValueError(f"{mode}: gamma-conditioned student, use gcond:<name>:<gamma>")
        return velocity(pipe, mode.split(":", 1)[1], x, t, embeds, pooled, cfg)
    if mode.startswith("gcond:"):
        _, k, gamma = mode.split(":")
        with GAMMA_HOOKS[k].use(torch.full((len(x),), float(gamma))):
            return velocity(pipe, k, x, t, embeds, pooled, cfg)
    if mode == "route":
        return velocity(pipe, in_domain(set_name), x, t, embeds, pooled, cfg)
    if mode == "convex":
        return sum(velocity(pipe, k, x, t, embeds, pooled, cfg) for k in experts) / len(experts)
    if mode.startswith("additive"):
        ks = experts if mode == "additive" else mode.split(":", 1)[1].split("+")
        vb = velocity(pipe, "base", x, t, embeds, pooled, cfg)
        return vb + scale * sum(velocity(pipe, k, x, t, embeds, pooled, cfg) - vb for k in ks)
    if mode.startswith("gated:"):
        gamma, k_in = float(mode.split(":", 1)[1]), in_domain(set_name)
        vb, guid = base_velocity(pipe, x, t, embeds, pooled, cfg)
        delta = lambda k: (velocity(pipe, k, x, t, embeds, pooled, cfg) - vb) if k == k_in else donor_delta(pipe, k, x, t, embeds, pooled, cfg, vb, guid)  # noqa: E731
        return vb + scale * sum((1.0 if k == k_in else gamma) * delta(k) for k in experts)
    if mode.startswith("probe:"):  # probe:<donor>:<gamma> = own expert + gamma * one donor's delta
        _, donor, gamma = mode.split(":")
        vb, guid = base_velocity(pipe, x, t, embeds, pooled, cfg)
        v_in = velocity(pipe, in_domain(set_name), x, t, embeds, pooled, cfg)
        return vb + scale * ((v_in - vb) + float(gamma) * donor_delta(pipe, donor, x, t, embeds, pooled, cfg, vb, guid))
    if mode.startswith("mix:"):  # mix:<k1>:<g1>:<k2>:<g2>... = own expert + sum_i g_i * Δ_ki
        f, k_in = mode.split(":")[1:], in_domain(set_name)
        row = {k: float(g) for k, g in zip(f[::2], f[1::2])}
        assert len(f) % 2 == 0 and k_in not in row and set(row) <= set(experts), f"{mode} on {set_name}"
        vb, guid = base_velocity(pipe, x, t, embeds, pooled, cfg)
        d = velocity(pipe, k_in, x, t, embeds, pooled, cfg) - vb
        return vb + scale * (d + sum(g * donor_delta(pipe, k, x, t, embeds, pooled, cfg, vb, guid) for k, g in row.items() if g))
    if mode.startswith("diag:"):  # diag:<alpha>[:<k1>:<g1>...] = (1 + alpha) * own delta + sum_i g_i * Δ_ki
        f, k_in = mode.split(":")[1:], in_domain(set_name)
        row = {k: float(g) for k, g in zip(f[1::2], f[2::2])}
        assert len(f) % 2 == 1 and k_in not in row and set(row) <= set(experts), f"{mode} on {set_name}"
        vb, guid = base_velocity(pipe, x, t, embeds, pooled, cfg)
        d = velocity(pipe, k_in, x, t, embeds, pooled, cfg) - vb
        return vb + scale * ((1.0 + float(f[0])) * d + sum(g * donor_delta(pipe, k, x, t, embeds, pooled, cfg, vb, guid) for k, g in row.items() if g))
    if mode.startswith(("proj:", "projt:")):  # proj[t]:<donor>:<gamma>:<beta>, overlap-aware probe
        kind, donor, gamma, beta = mode.split(":")
        vb, guid = base_velocity(pipe, x, t, embeds, pooled, cfg)
        d_in = velocity(pipe, in_domain(set_name), x, t, embeds, pooled, cfg) - vb
        d_k = donor_delta(pipe, donor, x, t, embeds, pooled, cfg, vb, guid)
        PROJ_STATS.append(overlap_stats(t, d_k, d_in))
        d_k = project_out(d_k, d_in, float(beta), 2 if kind == "projt" else 0)
        return vb + scale * (d_in + float(gamma) * d_k)
    if mode.startswith(("cproj:", "cprojs:")):
        f = mode.split(":")
        anchor, k, gamma, beta = f[1], f[2], float(f[3]), float(f[4])
        sigma_max = float(f[5]) if f[0] == "cprojs" else 1.0
        vb, guid = base_velocity(pipe, x, t, embeds, pooled, cfg)
        d_a = velocity(pipe, anchor, x, t, embeds, pooled, cfg) - vb if anchor == in_domain(set_name) else donor_delta(pipe, anchor, x, t, embeds, pooled, cfg, vb, guid)
        if float(t) / 1000.0 > sigma_max:  # SD3 timesteps are sigma * 1000: the anchor alone at high noise
            return vb + scale * d_a
        d_k = velocity(pipe, k, x, t, embeds, pooled, cfg) - vb if k == in_domain(set_name) else donor_delta(pipe, k, x, t, embeds, pooled, cfg, vb, guid)
        PROJ_STATS.append(overlap_stats(t, d_k, d_a))
        if beta:
            d_k = project_out(d_k, d_a, beta, 2, sign="conflict")
        return vb + scale * (d_a + gamma * d_k)
    if mode == "ties":
        vb = velocity(pipe, "base", x, t, embeds, pooled, cfg)
        return vb + scale * ties_merge([velocity(pipe, k, x, t, embeds, pooled, cfg) - vb for k in experts])
    raise ValueError(mode)


def batch_done(odir: Path, b0: int, n: int) -> bool:
    """True if every PNG of this batch exists and decodes (a killed run may leave a truncated file)."""
    for i in range(b0, b0 + n):
        f = odir / f"{i:05d}.png"
        if not f.exists():
            return False
        try:
            with Image.open(f) as im:
                im.load()
        except Exception:  # noqa: BLE001
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--teacher", action="append")
    ap.add_argument("--modes", nargs="+", default=["base", "route", "convex", "additive"])
    ap.add_argument("--sets", nargs="+", default=["geneval", "ocr", "pickscore"])
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--teacher_cfg", action="append", default=[], help="<expert>=<cfg>, overrides --cfg for that expert")
    ap.add_argument("--donor_delta", choices=["cross", "same", "perp"], default="cross",
                    help="donor delta of an expert with its own --teacher_cfg (see the module docstring)")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--out", default="runs/sd3/compose")
    ap.add_argument("--no-resume", dest="resume", action="store_false", help="regenerate batches that already exist")
    ap.add_argument("--seed_offset", type=int, default=0, help="added to the per-batch noise seed (multiple samples per prompt)")
    a = ap.parse_args()
    # initial noise is seeded by batch start index, so --bs must stay fixed (16) across modes and resumed runs

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype]
    teachers = parse_teachers(a.teacher)
    for kv in a.teacher_cfg:
        k, v = kv.split("=")
        assert k in teachers, f"--teacher_cfg {kv}: no expert {k}"
        TEACHER_CFG[k] = float(v)
    global DONOR_DELTA
    DONOR_DELTA = a.donor_delta
    experts = list(teachers)
    t0 = time.time()
    pipe = load_pipeline(a.model, teachers, a.device, dtype)
    load_gamma_embedders(pipe, teachers, a.device, dtype)
    for mode in a.modes:
        for set_name in a.sets:
            if mode.startswith(("probe:", "proj:", "projt:")) and mode.split(":")[1] == in_domain(set_name):
                continue  # the donor is the set's own expert
            meta = load_metadata(set_name, a.n)
            prompts = [m["prompt"] for m in meta]
            odir = Path(a.out) / mode.replace(":", "_").replace("+", "-") / set_name
            odir.mkdir(parents=True, exist_ok=True)
            with open(odir / "prompts.jsonl", "w") as f:
                for i, m in enumerate(meta):
                    f.write(json.dumps({"idx": i, **m}) + "\n")
            skipped = 0
            for b0 in range(0, len(prompts), a.bs):
                batch = prompts[b0 : b0 + a.bs]
                if a.resume and batch_done(odir, b0, len(batch)):
                    skipped += len(batch)
                    continue
                embeds, pooled = encode(pipe, batch, a.device)
                timesteps, sigmas = schedule(pipe, a.steps, a.device)
                x = init_latents(pipe, len(batch), a.res, a.device, seed=b0 + a.seed_offset).to(dtype)  # same noise across modes
                for j, t in enumerate(timesteps):
                    v = composed_velocity(pipe, mode, set_name, experts, x, t, embeds, pooled, a.cfg, a.scale)
                    x = (x.float() + (sigmas[j + 1] - sigmas[j]) * v).to(dtype)
                imgs = decode(pipe, x).float().cpu()
                for i, im in enumerate(imgs):
                    arr = (im.permute(1, 2, 0).numpy() * 255).round().astype("uint8")
                    Image.fromarray(arr).save(odir / f"{b0 + i:05d}.png")
            if PROJ_STATS:  # appended per run; a resumed run only adds the batches it sampled
                with open(odir / "proj_stats.jsonl", "a") as f:
                    f.writelines(json.dumps(r) + "\n" for r in PROJ_STATS)
                PROJ_STATS.clear()
            print(f"{mode}/{set_name}: {len(prompts)} images ({skipped} reused), {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
