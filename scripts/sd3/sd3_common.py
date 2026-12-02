"""Shared helpers for SD3.5-M diagnostics with several Flow-GRPO LoRA experts on one backbone.

The base model and every expert live in one PeftModel: an expert is an adapter, the base
is the same network with adapters disabled. Velocity fields can therefore be evaluated
and composed per step without extra model copies.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

import torch

MODELS = os.environ.get("COMPOSEOPD_MODELS", "models")  # shared model dir (scripts/env.sh)
DEFAULT_MODEL = f"{MODELS}/stable-diffusion-3.5-medium"
DEFAULT_TEACHERS = {
    "geneval": f"{MODELS}/SD3.5M-FlowGRPO-GenEval",
    "ocr": f"{MODELS}/SD3.5M-FlowGRPO-Text",
    "pickscore": f"{MODELS}/SD3.5M-FlowGRPO-PickScore",
}
PROMPT_SETS = {
    "geneval": "data/prompts/geneval_test_metadata.jsonl",
    "ocr": "data/prompts/ocr_test.txt",
    "pickscore": "data/prompts/pickscore_test.txt",
    "drawbench": "data/prompts/drawbench_test.txt",
    "drawbench200": "data/prompts/drawbench200.txt",  # the 200 unique DrawBench prompts (test.txt repeats them)
    # 128 random training prompts per domain (seed 0), disjoint from the test prompts: used to select gamma
    "geneval_train128": "data/prompts/geneval_train128.jsonl",
    "ocr_train128": "data/prompts/ocr_train128.txt",
    "pickscore_train128": "data/prompts/pickscore_train128.txt",
    "ocr_train512": "data/prompts/ocr_train512.txt",
    "geneval_train512": "data/prompts/geneval_train512.jsonl",
    "pickscore_train512": "data/prompts/pickscore_train512.txt",
    "geneval_fresh": "data/prompts/geneval_fresh.jsonl",
    "ocr_fresh": "data/prompts/ocr_fresh.txt",
    "pickscore_fresh": "data/prompts/pickscore_fresh.txt",
}


def load_metadata(name: str, n: int | None = None) -> list[dict]:
    """One dict per prompt with at least {"prompt": ...}; GenEval rows keep their tag/include/exclude."""
    path = Path(PROMPT_SETS[name])
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    rows = [json.loads(ln) for ln in lines] if path.suffix == ".jsonl" else [{"prompt": ln} for ln in lines]
    return rows[:n] if n else rows


def load_prompts(name: str, n: int | None = None) -> list[str]:
    return [r["prompt"] for r in load_metadata(name, n)]


def parse_teachers(specs: list[str] | None) -> dict[str, str]:
    if not specs:
        return dict(DEFAULT_TEACHERS)
    return dict(s.split("=", 1) for s in specs)


def load_pipeline(model: str, teachers: dict[str, str], device: str, dtype: torch.dtype):
    from diffusers import StableDiffusion3Pipeline
    from peft import PeftModel

    # On GPUs shared with other users, cap our own allocator so an overflow OOMs us, not them.
    frac = os.environ.get("COMPOSEOPD_MEM_FRACTION")
    if frac and device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(float(frac))
    pipe = StableDiffusion3Pipeline.from_pretrained(model, torch_dtype=dtype)
    pipe.latent_channels = pipe.transformer.config.in_channels
    names = list(teachers)
    tr = PeftModel.from_pretrained(pipe.transformer, teachers[names[0]], adapter_name=names[0])
    for n in names[1:]:
        tr.load_adapter(teachers[n], adapter_name=n)
    tr.eval()
    pipe.transformer = tr
    pipe.to(device)
    tr.to(device=device, dtype=dtype)
    return pipe


@torch.no_grad()
def encode(pipe, prompts: list[str], device: str, max_seq: int = 256):
    pe, npe, ppe, nppe = pipe.encode_prompt(
        prompt=prompts,
        prompt_2=None,
        prompt_3=None,
        negative_prompt=[""] * len(prompts),
        do_classifier_free_guidance=True,
        device=device,
        max_sequence_length=max_seq,
    )
    return torch.cat([npe, pe]), torch.cat([nppe, ppe])


@contextlib.contextmanager
def field(pipe, name: str):
    """Activate one expert adapter, or the base model when name == 'base'."""
    tr = pipe.transformer
    if name == "base":
        with tr.disable_adapter():
            yield
    else:
        tr.set_adapter(name)
        yield


@torch.no_grad()
def uncond_cond(pipe, name: str, latents, t, embeds, pooled):
    """Unconditional and conditional velocity of field `name` from one forward pass; any CFG is vu + cfg * (vc - vu)."""
    with field(pipe, name):
        out = pipe.transformer(
            hidden_states=torch.cat([latents] * 2),
            timestep=t.expand(2 * len(latents)),
            encoder_hidden_states=embeds,
            pooled_projections=pooled,
            return_dict=False,
        )[0]
    vu, vc = out.float().chunk(2)
    return vu, vc


def velocity(pipe, name: str, latents, t, embeds, pooled, cfg: float):
    """CFG-guided velocity of field `name` at (latents, t). t is the scheduler timestep (0..1000)."""
    vu, vc = uncond_cond(pipe, name, latents, t, embeds, pooled)
    return vu + cfg * (vc - vu)


def schedule(pipe, steps: int, device: str):
    sch = pipe.scheduler
    sch.set_timesteps(steps, device=device)
    return sch.timesteps, sch.sigmas.to(device)


def init_latents(pipe, n: int, res: int, device: str, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    c = pipe.latent_channels
    f = pipe.vae_scale_factor
    return torch.randn(n, c, res // f, res // f, generator=g).to(device)


@torch.no_grad()
def decode(pipe, latents, chunk: int = 4):
    """VAE decode in small chunks: full-batch decode is the peak-memory step at 512px."""
    lat = latents / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    outs = [pipe.vae.decode(c.to(pipe.vae.dtype), return_dict=False)[0].float().cpu() for c in lat.split(chunk)]
    return (torch.cat(outs) / 2 + 0.5).clamp(0, 1)
