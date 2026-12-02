"""Exact-resume state for opd/train_opd.py.

The LoRA checkpoints written by save_ckpt only hold (EMA) weights, so restarting from one resets AdamW, the EMA, the
fp16 GradScaler and every RNG. This module saves all of them to <save_dir>/resume/ (overwritten each time, written
atomically) and restores them at start-up, so a preempted run continues from its last resume point:
  state.pt            trainable params, EMA params, optimizer, GradScaler, epoch, global step   (main process)
  rng_rank<r>.pt      python / numpy / torch / cuda RNG and the state-mixing RNG of rank r      (every process)
The only thing not reproduced bit-for-bit is the DataLoader prefetch (2 batches) right after a resume: those prompts
are drawn from the same seeded sampler but may differ from an uninterrupted run.
"""

from __future__ import annotations

import json
import os
import random

import numpy as np
import torch


def _dir(save_dir):
    return os.path.join(save_dir, "resume")


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_resume_state(save_dir, accelerator, params, ema, optimizer, epoch, global_step, mix_rng):
    d = _dir(save_dir)
    os.makedirs(d, exist_ok=True)
    rng = {
        "epoch": epoch,
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "mix": mix_rng.getstate() if mix_rng is not None else None,
    }
    _atomic_save(rng, os.path.join(d, f"rng_rank{accelerator.process_index}.pt"))
    if accelerator.is_main_process:
        scaler = getattr(accelerator, "scaler", None)
        state = {
            "epoch": epoch,
            "global_step": global_step,
            "params": [p.detach().cpu().clone() for p in params],
            "ema": [e.detach().cpu().clone() for e in ema.ema_parameters] if ema is not None else None,
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
        }
        _atomic_save(state, os.path.join(d, "state.pt"))
    accelerator.wait_for_everyone()


def load_resume_state(save_dir, accelerator, params, ema, optimizer):
    """Restore the state in place; returns (epoch, global_step, mix_rng_state or None), or None if nothing to resume."""
    path = os.path.join(_dir(save_dir), "state.pt")
    if not os.path.exists(path):
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    with torch.no_grad():
        for p, v in zip(params, state["params"], strict=True):
            p.data.copy_(v.to(p.device, p.dtype))
        if ema is not None and state["ema"] is not None:
            for e, v in zip(ema.ema_parameters, state["ema"], strict=True):
                e.data.copy_(v.to(e.device, e.dtype))
    optimizer.load_state_dict(state["optimizer"])
    scaler = getattr(accelerator, "scaler", None)
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    mix = None
    rng_path = os.path.join(_dir(save_dir), f"rng_rank{accelerator.process_index}.pt")
    if os.path.exists(rng_path):
        rng = torch.load(rng_path, map_location="cpu", weights_only=False)
        if rng.get("epoch") == state["epoch"]:  # written at the same resume point
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            if rng["cuda"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state(rng["cuda"])
            mix = rng["mix"]
    return state["epoch"], state["global_step"], mix


def truncate_train_log(save_dir, epoch):
    """Drop train_log.jsonl lines of epochs after the resume point (they are re-run)."""
    path = os.path.join(save_dir, "train_log.jsonl")
    if not os.path.exists(path):
        return
    keep = [l for l in open(path).read().splitlines() if l.strip() and json.loads(l)["epoch"] <= epoch]
    with open(path, "w") as f:
        f.write("".join(l + "\n" for l in keep))
