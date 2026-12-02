# Adapted from DiffusionOPD (https://github.com/ali-vilab/DiffusionOPD, Apache-2.0),
# scripts/train_sd3_opd.py. Changes for the composeopd project:
#   * config.train.target_mode = "route" (original hard routing) or "gated": the per-step target mean is
#     mu* = mu_base + (mu_in - mu_base) + gamma * sum_{k != in} (mu_k - mu_base), where `in` is the teacher
#     of the prompt's domain and mu_base comes from the frozen base model (all adapters disabled);
#   * student LoRA checkpoints (EMA) are saved every config.save_freq epochs and training stops at
#     config.num_epochs (the original never called save_ckpt);
#   * per-epoch loss/time is appended to <save_dir>/train_log.jsonl; text-encoder length is configurable;
#   * config.train.query = "all" (original: every step) or "single": one uniformly drawn step per trajectory,
#     teacher targets and loss only at that step (cheaper, DanceOPD-style single-state supervision);
#   * config.train.lora_path resumes a trainable student LoRA (the original loaded it frozen);
#   * target_mode = "convex": mu* = mean_k mu_k (= mu_base + mean_k Δ_k, the D2 "convex" mode);
#     config.train.gamma_by_domain = {"<teacher name>": gamma} overrides gamma for prompts of that domain;
#     config.train.gamma_by_donor = {"<teacher name>": gamma} sets the weight of that expert's delta on other
#     domains' prompts, and config.train.gamma_matrix = {"<receiver>": {"<donor>": gamma}} sets single entries
#     (precedence: matrix > donor > domain > gamma);
#   * config.train.donor_sigma_max: out-of-domain (donor) deltas only at steps with sigma <= this value (the own
#     expert's delta is kept at every step), so the layout-setting high-noise steps follow the own expert;
#   * exact resume (opd/resume_state.py): optimizer, EMA, GradScaler and RNG are saved to <save_dir>/resume every
#     config.resume_freq epochs (default 25) and at each checkpoint; a restarted run continues from there
#     (config.resume = False starts over);
#   * config.train.state_mix = lambda: with probability lambda a rollout batch is a mixed trajectory,
#     the first k ~ U{1..T} steps from `state_mix_source` ("teacher" = the prompt's own-domain expert, "base" =
#     frozen base) and the rest from the student; targets and loss are then computed on those states as usual;
#   * config.train.donor_proj_beta = beta: each donor delta loses beta x its part along the
#     own expert's delta where the two agree, Δ_d − beta [<Δ_d, Δ_in> / |Δ_in|²]_+ Δ_in, per (sample, step) over the
#     latent or, with config.train.donor_proj_patch = 2, per 2x2 latent token (opd/compose_target.py); 0 = off;
#     a matrix {"<receiver>": {"<donor>": beta}} sets beta per pair (missing pairs: 0);
#   * config.train.own_weight (gated, default 1): weight of the own expert's delta, e.g. Flow-OPD's MAR anchor in
#     target form, route + lam ||v - v_anchor||² = (v_own + lam v_anchor) / (1 + lam) (opd/config.py: mar_*);
#     a dict {"<receiver>": weight} sets it per receiver (missing: 1), the diagonal of the gamma matrix;
#   * config.train.gamma_cond = [g levels] (gated): gamma-conditioned student (opd/gamma_cond.py). Each prompt draws a
#     composition weight g from the levels, its donor terms are scaled by g (g = 0: routing, 1: the full gate), and the
#     student sees g through a zero-initialised embedder added to the time-text embedding (sampling and training calls
#     only); checkpoints also hold checkpoint-<n>/gamma_embedder.pt;
#   * config.train.donor_delta (gated): how a donor expert queried at its own CFG c_k (teacher
#     guidance_scale != config.sample.guidance_scale) enters other domains' targets: "cross" (default) mu_k(c_k) −
#     mu_base(c), "same" mu_k(c_k) − mu_base(c_k), "perp" the cross delta minus its part along mu_base(c) − mu_base(c_k)
#     per (sample, step) (opd/compose_target.py:cfg_matched); the own expert's term is always mu_k(c_k).
#   * config.train.own_conflict = {"<receiver>": ["<extra donor>", beta]} (gated): conflict-aware composition.
#     On that receiver's prompts the own expert's delta loses beta x its part that points against the named donor's delta,
#     per 2x2 latent token, Δ_in − beta [<Δ_in, Δ_a> / |Δ_a|²]_− Δ_a (opd/compose_target.py); with own_weight 0 < w the
#     donor acts as receiver and the own expert as a skill donor at weight w.
#   * config.train.own_sigma_max = {"<receiver>": s} (gated): on that receiver's prompts the own expert's delta
#     enters only at steps with sigma <= s (the other terms at every step).
from collections import defaultdict
import contextlib
import os
import datetime
from concurrent import futures
import time
import json
import hashlib
from absl import app, flags
from accelerate import Accelerator
from ml_collections import config_flags
from accelerate.utils import set_seed, ProjectConfiguration
from accelerate.logging import get_logger
from diffusers import StableDiffusion3Pipeline
from diffusers.utils.torch_utils import is_compiled_module
import numpy as np
import flow_grpo.prompts
import flow_grpo.rewards
from flow_grpo.diffusers_patch.sd3_pipeline_with_logprob import pipeline_with_logprob
from flow_grpo.diffusers_patch.sd3_sde_with_logprob import sde_step_with_logprob
from flow_grpo.diffusers_patch.solver import VALID_SOLVERS, solver_step
from flow_grpo.diffusers_patch.train_dreambooth_lora_sd3 import encode_prompt
import torch
import torch.distributed as dist
import wandb
from functools import partial, wraps
import tqdm
import tempfile
from PIL import Image
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict, PeftModel
import random
from torch.utils.data import Dataset, DataLoader, Sampler
from flow_grpo.ema import EMAModuleWrapper
from resume_state import load_resume_state, save_resume_state, truncate_train_log
from compose_target import cfg_matched, overlap_summary, own_weight_of, project_out_agreeing
from gamma_cond import GammaEmbedder, attach as attach_gamma, embed_dim

tqdm = partial(tqdm.tqdm, dynamic_ncols=True)

def make_no_grad(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        with torch.no_grad():
            return fn(*args, **kwargs)
    return wrapper

def _build_teachers_config(config):
    global_proxy = dict(getattr(config, "proxy_reward_fn", {}) or {})
    global_prompt_fn = getattr(config, "prompt_fn", "general_ocr")
    global_teacher_gs = float(
        getattr(
            config.sample,
            "teacher_guidance_scale",
            getattr(config.sample, "guidance_scale", 1.0),
        )
    )

    def _resolve_gs(value, default):
        return float(default if value is None else value)

    teachers = getattr(config.train, "teachers", None)
    if not teachers:
        raise ValueError("OPD training requires `config.train.teachers`.")

    out = []
    for t in teachers:
        entry = dict(t)
        for required in ("name", "dataset", "lora_path"):
            if required not in entry:
                raise ValueError(
                    f"Teacher entry {entry!r} is missing required key '{required}'."
                )
        entry["proxy_reward"] = dict(entry.get("proxy_reward") or global_proxy)
        entry["prompt_fn"] = entry.get("prompt_fn") or global_prompt_fn
        entry["guidance_scale"] = _resolve_gs(
            entry.get("guidance_scale"), global_teacher_gs
        )
        out.append(entry)

    names = [t["name"] for t in out]
    if len(set(names)) != len(names):
        raise ValueError(f"Teacher slot names must be unique, got {names}.")
    return out

from accelerate.state import AcceleratorState

FLAGS = flags.FLAGS
MAX_SEQ_LEN = 128  # overwritten from config.max_seq_len in main()
config_flags.DEFINE_config_file("config", "config/base.py", "Training configuration.")

logger = get_logger(__name__)

class TextPromptDataset(Dataset):
    def __init__(self, dataset, split='train'):
        self.file_path = os.path.join(dataset, f'{split}.txt')
        with open(self.file_path, 'r') as f:
            self.prompts = [line.strip() for line in f.readlines()]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": {}}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas

class GenevalPromptDataset(Dataset):
    def __init__(self, dataset, split='train'):
        self.file_path = os.path.join(dataset, f'{split}_metadata.jsonl')
        with open(self.file_path, 'r', encoding='utf-8') as f:
            self.metadatas = [json.loads(line) for line in f]
            self.prompts = [item['prompt'] for item in self.metadatas]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": self.metadatas[idx]}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas

class DistributedKRepeatSampler(Sampler):
    def __init__(self, dataset, batch_size, k, num_replicas, rank, seed=0):
        self.dataset = dataset
        self.batch_size = batch_size
        self.k = k
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed

        self.total_samples = self.num_replicas * self.batch_size
        assert self.total_samples % self.k == 0, f"k can not divide n*b, k{k}-num_replicas{num_replicas}-batch_size{batch_size}"
        self.m = self.total_samples // self.k
        self.epoch = 0

    def __iter__(self):
        while True:

            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)

            indices = torch.randperm(len(self.dataset), generator=g)[:self.m].tolist()

            repeated_indices = [idx for idx in indices for _ in range(self.k)]

            shuffled_indices = torch.randperm(len(repeated_indices), generator=g).tolist()
            shuffled_samples = [repeated_indices[i] for i in shuffled_indices]

            per_card_samples = []
            for i in range(self.num_replicas):
                start = i * self.batch_size
                end = start + self.batch_size
                per_card_samples.append(shuffled_samples[start:end])

            yield per_card_samples[self.rank]

    def set_epoch(self, epoch):
        self.epoch = epoch

def compute_text_embeddings(prompt, text_encoders, tokenizers, max_sequence_length, device):
    with torch.no_grad():
        prompt_embeds, pooled_prompt_embeds = encode_prompt(
            text_encoders, tokenizers, prompt, max_sequence_length
        )
        prompt_embeds = prompt_embeds.to(device)
        pooled_prompt_embeds = pooled_prompt_embeds.to(device)
    return prompt_embeds, pooled_prompt_embeds

def create_generator(prompts, base_seed):
    generators = []
    for prompt in prompts:

        hash_digest = hashlib.sha256(prompt.encode()).digest()
        prompt_hash_int = int.from_bytes(hash_digest[:4], 'big')
        seed = (base_seed + prompt_hash_int) % (2**31)
        gen = torch.Generator().manual_seed(seed)
        generators.append(gen)
    return generators

def _resolve_solver(config):

    solver = str(getattr(config.sample, "solver", "flow"))
    deterministic = bool(getattr(config.sample, "deterministic", False))
    if solver not in VALID_SOLVERS:
        raise ValueError(
            f"Unknown solver: {solver!r}. Expected one of {VALID_SOLVERS}."
        )
    return solver, deterministic

def compute_student_step(transformer, pipeline, sample, j, embeds, pooled_embeds, config):

    solver, deterministic = _resolve_solver(config)

    if config.train.cfg:
        noise_pred = transformer(
            hidden_states=torch.cat([sample["latents"][:, j]] * 2),
            timestep=torch.cat([sample["timesteps"][:, j]] * 2),
            encoder_hidden_states=embeds,
            pooled_projections=pooled_embeds,
            return_dict=False,
        )[0]
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = (
            noise_pred_uncond
            + config.sample.guidance_scale
            * (noise_pred_text - noise_pred_uncond)
        )
    else:
        noise_pred = transformer(
            hidden_states=sample["latents"][:, j],
            timestep=sample["timesteps"][:, j],
            encoder_hidden_states=embeds,
            pooled_projections=pooled_embeds,
            return_dict=False,
        )[0]

    if solver == "flow" and not deterministic:

        _, _, prev_sample_mean, std_dev_t = sde_step_with_logprob(
            pipeline.scheduler,
            noise_pred.float(),
            sample["timesteps"][:, j],
            sample["latents"][:, j].float(),
            prev_sample=sample["next_latents"][:, j].float(),
            noise_level=config.sample.noise_level,
        )
    else:
        _, prev_sample_mean, std_dev_t, _ = solver_step(
            scheduler=pipeline.scheduler,
            model_output=noise_pred.float(),
            timestep=sample["timesteps"][:, j],
            sample=sample["latents"][:, j].float(),
            solver=solver,
            noise_level=config.sample.noise_level,
            deterministic=deterministic,
            prev_sample=sample["next_latents"][:, j].float(),
        )
    return prev_sample_mean, std_dev_t

def compute_teacher_step_mean(
    transformer,
    pipeline,
    latents_at_j,
    next_latent_at_j,
    timestep_at_j,
    cond_embeds,
    cond_pooled,
    neg_embeds,
    neg_pooled,
    guidance_scale,
    noise_level,
    solver: str = "flow",
    deterministic: bool = False,
):

    if guidance_scale > 1.0:
        noise_pred = transformer(
            hidden_states=torch.cat([latents_at_j] * 2),
            timestep=torch.cat([timestep_at_j] * 2),
            encoder_hidden_states=torch.cat([neg_embeds, cond_embeds]),
            pooled_projections=torch.cat([neg_pooled, cond_pooled]),
            return_dict=False,
        )[0]
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (
            noise_pred_text - noise_pred_uncond
        )
    else:
        noise_pred = transformer(
            hidden_states=latents_at_j,
            timestep=timestep_at_j,
            encoder_hidden_states=cond_embeds,
            pooled_projections=cond_pooled,
            return_dict=False,
        )[0]

    if solver == "flow" and not deterministic:
        _, _, prev_sample_mean, _ = sde_step_with_logprob(
            pipeline.scheduler,
            noise_pred.float(),
            timestep_at_j,
            latents_at_j.float(),
            prev_sample=next_latent_at_j.float(),
            noise_level=noise_level,
        )
    else:
        _, prev_sample_mean, _, _ = solver_step(
            scheduler=pipeline.scheduler,
            model_output=noise_pred.float(),
            timestep=timestep_at_j,
            sample=latents_at_j.float(),
            solver=solver,
            noise_level=noise_level,
            deterministic=deterministic,
            prev_sample=next_latent_at_j.float(),
        )
    return prev_sample_mean

def _eval_one_teacher(
    pipeline,
    test_dataloader,
    text_encoders,
    tokenizers,
    config,
    accelerator,
    global_step,
    proxy_reward_fn,
    executor,
    autocast,
    log_prefix,
    save_subdir,
):
    neg_prompt_embed, neg_pooled_prompt_embed = compute_text_embeddings([""], text_encoders, tokenizers, max_sequence_length=MAX_SEQ_LEN, device=accelerator.device)

    sample_neg_prompt_embeds = neg_prompt_embed.repeat(config.sample.test_batch_size, 1, 1)
    sample_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.sample.test_batch_size, 1)

    local_images = []
    local_captions = []
    all_rewards = defaultdict(list)
    for test_batch in tqdm(
            test_dataloader,
            desc=f"Eval[{log_prefix or 'main'}]: ",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
        prompts, prompt_metadata = test_batch
        prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
            prompts,
            text_encoders,
            tokenizers,
            max_sequence_length=MAX_SEQ_LEN,
            device=accelerator.device
        )

        if len(prompt_embeds)<len(sample_neg_prompt_embeds):
            sample_neg_prompt_embeds = sample_neg_prompt_embeds[:len(prompt_embeds)]
            sample_neg_pooled_prompt_embeds = sample_neg_pooled_prompt_embeds[:len(prompt_embeds)]
        with autocast():
            with torch.no_grad():
                eval_kw = dict(
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    negative_prompt_embeds=sample_neg_prompt_embeds,
                    negative_pooled_prompt_embeds=sample_neg_pooled_prompt_embeds,
                    guidance_scale=config.sample.eval_guidance_scale,
                    output_type="pt",
                    height=config.resolution,
                    width=config.resolution,
                    noise_level=0,
                    deterministic=True,
                    num_inference_steps=config.sample.eval_num_steps,
                )
                images, _, _ = pipeline_with_logprob(pipeline, **eval_kw)
            with torch.no_grad():
                primary_fut = executor.submit(
                    proxy_reward_fn, images, prompts, prompt_metadata, only_strict=False
                )
                time.sleep(0)
                proxy_rewards, _ = primary_fut.result()

        proc_id = accelerator.process_index
        for idx, i in enumerate(range(len(images))):
            image = images[i]
            pil = Image.fromarray(
                (image.detach().float().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            )
            pil = pil.resize((config.resolution, config.resolution))

            avg_proxy = proxy_rewards["avg"][i].item() if hasattr(proxy_rewards["avg"][i], "item") else float(proxy_rewards["avg"][i])
            caption = f"GPU:{proc_id} | {prompts[i]} | proxy: {avg_proxy:.2f}"

            local_images.append(pil)
            local_captions.append(caption)

        for key, value in proxy_rewards.items():
            rewards_gather = accelerator.gather(torch.as_tensor(value, device=accelerator.device)).detach().float().cpu().numpy()
            all_rewards[f"proxy_{key}"].append(rewards_gather)

    if dist.is_initialized() and dist.get_world_size() > 1:
        world_size = dist.get_world_size()
        all_images = [None] * world_size
        all_captions = [None] * world_size
        dist.all_gather_object(all_images, local_images)
        dist.all_gather_object(all_captions, local_captions)
        all_images = [item for sublist in all_images for item in sublist]
        all_captions = [item for sublist in all_captions for item in sublist]
    else:
        all_images = local_images
        all_captions = local_captions
    all_rewards = {key: np.concatenate(value) for key, value in all_rewards.items()}

    if accelerator.is_main_process:
        num_samples = min(100, len(all_images))
        sample_indices = list(range(num_samples))
        sampled_images = [all_images[i] for i in sample_indices]
        sampled_captions = [all_captions[i] for i in sample_indices]
        eval_images = [wandb.Image(pil, caption=caption) for pil, caption in zip(sampled_images, sampled_captions)]
        for key, value in all_rewards.items():
            print(f"{log_prefix}{key}", value.shape)
        wandb.log(
            {
                f"eval_{log_prefix}images": eval_images,
                **{
                    f"eval_{log_prefix}monitor_{key}": np.mean(value[value != -10])
                    for key, value in all_rewards.items()
                },
                **{
                    f"eval_{log_prefix}monitor_{key}_std": np.std(value[value != -10])
                    for key, value in all_rewards.items()
                },
            },
            step=global_step,
        )
        save_eval_dir = getattr(config, "save_eval_dir", None)
        if save_eval_dir:
            save_dir = os.path.join(save_eval_dir, f"step_{global_step:04d}")
            if save_subdir:
                save_dir = os.path.join(save_dir, save_subdir)
            os.makedirs(save_dir, exist_ok=True)
            for i, image in enumerate(all_images[:num_samples]):
                image.save(os.path.join(save_dir, f"image_{i:04d}.png"))
    metrics: dict[str, float] = {}
    if accelerator.is_main_process:
        for key, value in all_rewards.items():
            if "_strict_accuracy" in key or "_accuracy" in key:
                continue
            valid = value[value != -10]
            if valid.size > 0:
                metrics[key] = float(np.mean(valid))
    return metrics

def eval(
    pipeline,
    test_dataloaders,
    teachers,
    text_encoders,
    tokenizers,
    config,
    accelerator,
    global_step,
    proxy_reward_fns_per_teacher,
    executor,
    autocast,
    num_train_timesteps,
    ema,
    transformer_trainable_parameters,
):
    if config.train.ema:
        ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)

    use_prefix = len(teachers) > 1
    metrics_per_slot: dict[int, dict[str, float]] = {}
    for slot_idx, (tc, loader, proxy_reward_fn) in enumerate(
        zip(teachers, test_dataloaders, proxy_reward_fns_per_teacher)
    ):
        if proxy_reward_fn is None:

            continue
        log_prefix = f"{tc['name']}_" if use_prefix else ""
        save_subdir = tc["name"] if use_prefix else None
        slot_metrics = _eval_one_teacher(
            pipeline=pipeline,
            test_dataloader=loader,
            text_encoders=text_encoders,
            tokenizers=tokenizers,
            config=config,
            accelerator=accelerator,
            global_step=global_step,
            proxy_reward_fn=proxy_reward_fn,
            executor=executor,
            autocast=autocast,
            log_prefix=log_prefix,
            save_subdir=save_subdir,
        )
        metrics_per_slot[slot_idx] = slot_metrics

    if config.train.ema:
        ema.copy_temp_to(transformer_trainable_parameters)

    return metrics_per_slot

def unwrap_model(model, accelerator):
    model = accelerator.unwrap_model(model)
    model = model._orig_mod if is_compiled_module(model) else model
    return model

def save_ckpt(save_dir, transformer, global_step, accelerator, ema, transformer_trainable_parameters, config):
    save_root = os.path.join(save_dir, "checkpoints", f"checkpoint-{global_step}")
    save_root_lora = os.path.join(save_root, "lora")
    os.makedirs(save_root_lora, exist_ok=True)
    if accelerator.is_main_process:
        if config.train.ema:
            ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
        unwrap_model(transformer, accelerator).save_pretrained(save_root_lora, selected_adapters=["default"])
        gamma_embedder = getattr(unwrap_model(transformer, accelerator), "gamma_embedder", None)
        if gamma_embedder is not None:
            torch.save(gamma_embedder.state_dict(), os.path.join(save_root, "gamma_embedder.pt"))
        if config.train.ema:
            ema.copy_temp_to(transformer_trainable_parameters)

def main(_):

    config = FLAGS.config
    global MAX_SEQ_LEN
    MAX_SEQ_LEN = int(getattr(config, "max_seq_len", 128))
    target_mode = str(getattr(config.train, "target_mode", "route"))
    gamma = float(getattr(config.train, "gamma", 0.5))
    assert target_mode in ("route", "gated", "convex"), target_mode
    gamma_by_domain = getattr(config.train, "gamma_by_domain", None)
    gamma_by_domain = gamma_by_domain.to_dict() if hasattr(gamma_by_domain, "to_dict") else dict(gamma_by_domain or {})
    gamma_by_donor = getattr(config.train, "gamma_by_donor", None)
    gamma_by_donor = gamma_by_donor.to_dict() if hasattr(gamma_by_donor, "to_dict") else dict(gamma_by_donor or {})
    gamma_matrix = getattr(config.train, "gamma_matrix", None)
    gamma_matrix = gamma_matrix.to_dict() if hasattr(gamma_matrix, "to_dict") else dict(gamma_matrix or {})

    def out_weight(receiver, donor, default=None):
        row = gamma_matrix.get(receiver, {})
        if donor in row:
            return float(row[donor])
        if donor in gamma_by_donor:
            return float(gamma_by_donor[donor])
        return float(default) if default is not None else float(gamma_by_domain.get(receiver, gamma))
    donor_sigma_max = getattr(config.train, "donor_sigma_max", None)
    donor_sigma_max = None if donor_sigma_max is None else float(donor_sigma_max)
    query = str(getattr(config.train, "query", "all"))
    assert query in ("all", "single"), query
    state_mix = float(getattr(config.train, "state_mix", 0.0))
    state_mix_source = str(getattr(config.train, "state_mix_source", "teacher"))
    assert 0.0 <= state_mix <= 1.0 and state_mix_source in ("teacher", "base"), (state_mix, state_mix_source)
    donor_proj_beta = getattr(config.train, "donor_proj_beta", 0.0)
    donor_proj_beta = donor_proj_beta.to_dict() if hasattr(donor_proj_beta, "to_dict") else donor_proj_beta

    def proj_beta(receiver, donor):
        if isinstance(donor_proj_beta, dict):
            return float(donor_proj_beta.get(receiver, {}).get(donor, 0.0))
        return float(donor_proj_beta)
    donor_proj_patch = int(getattr(config.train, "donor_proj_patch", 0))
    assert not donor_proj_beta or target_mode == "gated", "donor_proj_beta needs target_mode gated"
    own_weight = getattr(config.train, "own_weight", 1.0)
    own_weight = own_weight.to_dict() if hasattr(own_weight, "to_dict") else own_weight
    assert own_weight == 1.0 or target_mode == "gated", "own_weight needs target_mode gated"
    own_conflict = getattr(config.train, "own_conflict", None) or {}
    own_conflict = own_conflict.to_dict() if hasattr(own_conflict, "to_dict") else dict(own_conflict)
    assert not own_conflict or (target_mode == "gated" and not donor_proj_beta), "own_conflict: gated, without donor_proj_beta"
    own_sigma_max = getattr(config.train, "own_sigma_max", None) or {}
    own_sigma_max = {k: float(v) for k, v in (own_sigma_max.to_dict() if hasattr(own_sigma_max, "to_dict") else dict(own_sigma_max)).items()}
    assert not own_sigma_max or target_mode == "gated", "own_sigma_max needs target_mode gated"
    donor_delta = str(getattr(config.train, "donor_delta", "cross"))
    assert donor_delta in ("cross", "same", "perp") and (donor_delta == "cross" or target_mode == "gated"), donor_delta

    unique_id = datetime.datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
    if not config.run_name:
        config.run_name = unique_id
    else:
        config.run_name += "_" + unique_id

    num_train_timesteps = int(config.sample.num_steps * config.train.timestep_fraction)

    accelerator_config = ProjectConfiguration(
        project_dir=os.path.join(config.logdir, config.run_name),
        automatic_checkpoint_naming=True,
        total_limit=config.num_checkpoint_limit,
    )

    accelerator = Accelerator(
        log_with="wandb",
        mixed_precision=config.mixed_precision,
        project_config=accelerator_config,

        gradient_accumulation_steps=config.train.gradient_accumulation_steps * (1 if query == "single" else num_train_timesteps),
    )
    if accelerator.is_main_process:

        accelerator.init_trackers(
            project_name="flow_grpo",
            config=config.to_dict(),
            init_kwargs={"wandb": {"name": config.run_name}},
        )
    logger.info(f"\n{config}")

    set_seed(config.seed, device_specific=True)
    if os.environ.get("COMPOSEOPD_MEM_FRACTION"):  # GPU shared with another user: cap our allocator
        torch.cuda.set_per_process_memory_fraction(float(os.environ["COMPOSEOPD_MEM_FRACTION"]), device=torch.cuda.current_device())

    pipeline = StableDiffusion3Pipeline.from_pretrained(
        config.pretrained.model
    )

    pipeline.vae.requires_grad_(False)
    pipeline.text_encoder.requires_grad_(False)
    pipeline.text_encoder_2.requires_grad_(False)
    pipeline.text_encoder_3.requires_grad_(False)
    pipeline.transformer.requires_grad_(not config.use_lora)

    text_encoders = [pipeline.text_encoder, pipeline.text_encoder_2, pipeline.text_encoder_3]
    tokenizers = [pipeline.tokenizer, pipeline.tokenizer_2, pipeline.tokenizer_3]

    pipeline.safety_checker = None

    pipeline.set_progress_bar_config(
        position=1,
        disable=not accelerator.is_local_main_process,
        leave=False,
        desc="Timestep",
        dynamic_ncols=True,
    )

    inference_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        inference_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        inference_dtype = torch.bfloat16

    pipeline.vae.to(accelerator.device, dtype=torch.float32)
    pipeline.text_encoder.to(accelerator.device, dtype=inference_dtype)
    pipeline.text_encoder_2.to(accelerator.device, dtype=inference_dtype)
    pipeline.text_encoder_3.to(accelerator.device, dtype=inference_dtype)

    pipeline.transformer.to(accelerator.device)
    teachers = _build_teachers_config(config)
    unique_adapter_lora = {}
    unique_adapter_guidance_scale = {}
    slot_adapter_names = []
    slot_adapter_guidance_scales = []

    def _register_adapter(name, lora_path, guidance_scale, slot_label):
        adapter = f"teacher_{name}"
        if adapter in unique_adapter_lora:
            if unique_adapter_lora[adapter] != lora_path:
                raise ValueError(
                    f"Teacher name '{name}' (slot '{slot_label}') "
                    f"references lora_path={lora_path!r} but the same "
                    f"name was previously registered with "
                    f"{unique_adapter_lora[adapter]!r}. Each "
                    f"`teacher_<name>` adapter must map to exactly one "
                    f"LoRA across the whole `config.train.teachers` "
                    f"list."
                )
            if unique_adapter_guidance_scale[adapter] != guidance_scale:
                raise ValueError(
                    f"Teacher name '{name}' (slot '{slot_label}') "
                    f"references guidance_scale={guidance_scale} but the "
                    f"same name was previously registered with "
                    f"guidance_scale="
                    f"{unique_adapter_guidance_scale[adapter]}. Each "
                    f"`teacher_<name>` adapter is one PEFT adapter on the "
                    f"shared backbone, so it must use exactly one CFG "
                    f"scale across the whole `config.train.teachers` "
                    f"list."
                )
        else:
            unique_adapter_lora[adapter] = lora_path
            unique_adapter_guidance_scale[adapter] = guidance_scale
        return adapter
    for tc in teachers:
        adapter_list = [
            _register_adapter(tc["name"], tc["lora_path"], tc["guidance_scale"], tc["name"])
        ]
        gs_list = [tc["guidance_scale"]]
        slot_adapter_names.append(adapter_list)
        slot_adapter_guidance_scales.append(gs_list)
    # donor-only experts: no prompt domain of their own; their delta is added (with gamma_matrix / gamma_by_donor
    # weights, default 0) to the gated targets of the other domains
    donor_adapters = []
    for d in getattr(config.train, "extra_donors", None) or []:
        d = d.to_dict() if hasattr(d, "to_dict") else dict(d)
        donor_adapters.append((d["name"], _register_adapter(d["name"], d["lora_path"], d["guidance_scale"], d["name"]), d["guidance_scale"]))
    max_teachers_per_slot = max(len(a) for a in slot_adapter_names)
    if accelerator.is_local_main_process:
        logger.info(
            f"OPD: configured {len(teachers)} teacher slot(s) using "
            f"{len(unique_adapter_lora)} unique teacher adapter(s) "
            f"(K_max={max_teachers_per_slot}):"
        )
        for tc, adapters, gs_list in zip(
            teachers,
            slot_adapter_names,
            slot_adapter_guidance_scales,
        ):
            logger.info(
                f"  slot {tc['name']}: prompts={tc['dataset']}, "
                f"proxy={list(tc['proxy_reward'].keys())}, "
                f"teachers={adapters}, "
                f"guidance_scales={gs_list}"
            )
        for adapter, path in unique_adapter_lora.items():
            logger.info(
                f"  adapter {adapter} <- {path} "
                f"(guidance_scale={unique_adapter_guidance_scale[adapter]})"
            )

    original_reset = AcceleratorState._reset_state
    AcceleratorState._reset_state = lambda *args, **kwargs: None
    proxy_reward_fns_per_teacher = []
    for tc in teachers:
        if tc["proxy_reward"]:
            fn = getattr(flow_grpo.rewards, "multi_score")(
                accelerator.device, tc["proxy_reward"]
            )
            fn = make_no_grad(fn)
        else:

            fn = None
        proxy_reward_fns_per_teacher.append(fn)

    AcceleratorState._reset_state = original_reset
    torch.cuda.empty_cache()

    if config.use_lora:

        target_modules = [
            "attn.add_k_proj",
            "attn.add_q_proj",
            "attn.add_v_proj",
            "attn.to_add_out",
            "attn.to_k",
            "attn.to_out.0",
            "attn.to_q",
            "attn.to_v",
        ]
        transformer_lora_config = LoraConfig(
            r=32,
            lora_alpha=64,
            init_lora_weights="gaussian",
            target_modules=target_modules,
        )
        if config.train.lora_path:
            pipeline.transformer = PeftModel.from_pretrained(pipeline.transformer, config.train.lora_path, is_trainable=True)

            pipeline.transformer.set_adapter("default")
        else:
            pipeline.transformer = get_peft_model(pipeline.transformer, transformer_lora_config)

        for adapter_name, lora_path in unique_adapter_lora.items():
            pipeline.transformer.load_adapter(lora_path, adapter_name=adapter_name)

        for n, p in pipeline.transformer.named_parameters():
            if "teacher_" in n:
                p.requires_grad = False

        pipeline.transformer.set_adapter("default")

    gamma_levels = [float(g) for g in (getattr(config.train, "gamma_cond", None) or [])]
    gamma_fixed = getattr(config.train, "gamma_fixed", None) or {}
    gamma_fixed = gamma_fixed.to_dict() if hasattr(gamma_fixed, "to_dict") else gamma_fixed
    gamma_hook = None
    if gamma_levels:
        assert config.use_lora and target_mode == "gated" and state_mix == 0.0, "gamma_cond: gated LoRA student, no state mixing"
        core = pipeline.transformer.base_model.model
        pipeline.transformer.gamma_embedder = GammaEmbedder(embed_dim(core)).to(accelerator.device)  # trainable, in the EMA
        gamma_hook = attach_gamma(core, pipeline.transformer.gamma_embedder)

    def _gamma_ctx(g):
        return gamma_hook.use(g) if gamma_hook is not None else contextlib.nullcontext()

    if os.environ.get("COMPOSEOPD_GRAD_CKPT") == "1":  # 40 GB GPUs: recompute the student's block activations in backward
        (pipeline.transformer.base_model.model if config.use_lora else pipeline.transformer).enable_gradient_checkpointing()

    transformer = pipeline.transformer
    transformer_trainable_parameters = list(filter(lambda p: p.requires_grad, transformer.parameters()))

    ema = EMAModuleWrapper(transformer_trainable_parameters, decay=0.9, update_step_interval=8, device=accelerator.device)

    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if config.train.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "Please install bitsandbytes to use 8-bit Adam. You can do so by running `pip install bitsandbytes`"
            )

        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    optimizer = optimizer_cls(
        transformer_trainable_parameters,
        lr=config.train.learning_rate,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay,
        eps=config.train.adam_epsilon,
    )

    def _resolve_dataset_cls(prompt_fn):
        if prompt_fn == "general_ocr":
            return TextPromptDataset
        elif prompt_fn == "geneval":
            return GenevalPromptDataset
        else:
            raise NotImplementedError(
                "Only `general_ocr` and `geneval` prompt_fns are supported."
            )

    teacher_dataset_classes = [
        _resolve_dataset_cls(tc["prompt_fn"]) for tc in teachers
    ]

    train_datasets = [
        cls(tc["dataset"], "train")
        for cls, tc in zip(teacher_dataset_classes, teachers)
    ]
    test_datasets = [
        cls(tc["dataset"], "test")
        for cls, tc in zip(teacher_dataset_classes, teachers)
    ]

    train_samplers = []
    train_dataloaders = []
    for cls, ds in zip(teacher_dataset_classes, train_datasets):
        sampler = DistributedKRepeatSampler(
            dataset=ds,
            batch_size=config.sample.train_batch_size,
            k=config.sample.num_image_per_prompt,
            num_replicas=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=42,
        )
        loader = DataLoader(
            ds,
            batch_sampler=sampler,
            num_workers=1,
            collate_fn=cls.collate_fn,

        )
        train_samplers.append(sampler)
        train_dataloaders.append(loader)

    test_dataloaders = [
        DataLoader(
            ds,
            batch_size=config.sample.test_batch_size,
            collate_fn=cls.collate_fn,
            shuffle=False,
            num_workers=8,
        )
        for cls, ds in zip(teacher_dataset_classes, test_datasets)
    ]

    if len(teachers) > 1:
        assert config.sample.num_batches_per_epoch % len(teachers) == 0, (
            f"`config.sample.num_batches_per_epoch` "
            f"(={config.sample.num_batches_per_epoch}) must be divisible by "
            f"the number of teachers (={len(teachers)}) so each teacher gets "
            f"the same number of sampling batches per epoch."
        )

    neg_prompt_embed, neg_pooled_prompt_embed = compute_text_embeddings([""], text_encoders, tokenizers, max_sequence_length=MAX_SEQ_LEN, device=accelerator.device)

    sample_neg_prompt_embeds = neg_prompt_embed.repeat(config.sample.train_batch_size, 1, 1)
    train_neg_prompt_embeds = neg_prompt_embed.repeat(config.train.batch_size, 1, 1)
    sample_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.sample.train_batch_size, 1)
    train_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.train.batch_size, 1)

    autocast = contextlib.nullcontext if config.use_lora else accelerator.autocast

    prepared = accelerator.prepare(
        transformer,
        optimizer,
        *train_dataloaders,
        *test_dataloaders,
    )
    n_t = len(teachers)
    transformer = prepared[0]
    optimizer = prepared[1]
    train_dataloaders = list(prepared[2 : 2 + n_t])
    test_dataloaders = list(prepared[2 + n_t : 2 + 2 * n_t])

    executor = futures.ThreadPoolExecutor(max_workers=8)

    samples_per_epoch = (
        config.sample.train_batch_size
        * accelerator.num_processes
        * config.sample.num_batches_per_epoch
    )
    total_train_batch_size = (
        config.train.batch_size
        * accelerator.num_processes
        * config.train.gradient_accumulation_steps
    )

    logger.info("***** Running training *****")
    logger.info(f"  Sample batch size per device = {config.sample.train_batch_size}")
    logger.info(f"  Train batch size per device = {config.train.batch_size}")
    logger.info(
        f"  Gradient Accumulation steps = {config.train.gradient_accumulation_steps}"
    )
    logger.info("")
    logger.info(f"  Total number of samples per epoch = {samples_per_epoch}")
    logger.info(
        f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size}"
    )
    logger.info(
        f"  Number of gradient updates per inner epoch = {samples_per_epoch // total_train_batch_size}"
    )
    logger.info(f"  Number of inner epochs = {config.train.num_inner_epochs}")

    epoch = 0
    global_step = 0
    mix_state = None
    resume_freq = int(getattr(config, "resume_freq", 25))
    if getattr(config, "resume", True):
        resumed = load_resume_state(config.save_dir, accelerator, transformer_trainable_parameters, ema, optimizer)
        if resumed is not None:
            epoch, global_step, mix_state = resumed
            for smp in train_samplers:  # the prefetching iterators below start from the resumed epoch's seeds
                smp.set_epoch(epoch * config.sample.num_batches_per_epoch)
            if accelerator.is_main_process:
                truncate_train_log(config.save_dir, epoch)
            accelerator.wait_for_everyone()
            logger.info(f"Resumed {config.save_dir} at epoch {epoch}, global step {global_step}")

    train_iters = [iter(loader) for loader in train_dataloaders]

    slot_idx_to_name = [tc["name"] for tc in teachers]

    slot_idx_to_teacher_short_names = [
        [name.replace("teacher_", "", 1) for name in adapters]
        for adapters in slot_adapter_names
    ]

    epoch_t0 = time.time()
    epoch_losses = []
    mix_rng = random.Random(config.seed * 1000003 + accelerator.process_index)
    if mix_state is not None:
        mix_rng.setstate(mix_state)
    epoch_mixed = []  # prefix length k of each mixed rollout batch this epoch (this rank)
    epoch_proj = []  # (share of (sample, step) where a donor agrees with the own delta, mean cosine) per donor term (this rank)
    while True:
        if epoch >= config.num_epochs:  # e.g. resumed after the last epoch had already finished
            break

        pipeline.transformer.eval()
        if epoch % config.eval_freq == 0 and any(fn is not None for fn in proxy_reward_fns_per_teacher):
            eval_metrics_per_slot = eval(
                pipeline,
                test_dataloaders,
                teachers,
                text_encoders,
                tokenizers,
                config,
                accelerator,
                global_step,
                proxy_reward_fns_per_teacher,
                executor,
                autocast,
                num_train_timesteps,
                ema,
                transformer_trainable_parameters,
            )

        pipeline.transformer.eval()
        samples = []
        prompts = []
        for i in tqdm(
            range(config.sample.num_batches_per_epoch),
            desc=f"Epoch {epoch}: sampling",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):

            teacher_idx = i % len(teachers)
            slot_adapters = slot_adapter_names[teacher_idx]
            slot_guidance_scales = slot_adapter_guidance_scales[teacher_idx]
            train_samplers[teacher_idx].set_epoch(
                epoch * config.sample.num_batches_per_epoch + i
            )
            prompts, prompt_metadata = next(train_iters[teacher_idx])

            prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
                prompts,
                text_encoders,
                tokenizers,
                max_sequence_length=MAX_SEQ_LEN,
                device=accelerator.device
            )

            if config.sample.same_latent:
                generator = create_generator(prompts, base_seed=epoch*10000+i)
            else:
                generator = None
            with autocast():
                with torch.no_grad():

                    sample_solver, sample_deterministic = _resolve_solver(config)
                    sample_kw = dict(
                        prompt_embeds=prompt_embeds,
                        pooled_prompt_embeds=pooled_prompt_embeds,
                        negative_prompt_embeds=sample_neg_prompt_embeds,
                        negative_pooled_prompt_embeds=sample_neg_pooled_prompt_embeds,
                        num_inference_steps=config.sample.num_steps,
                        guidance_scale=config.sample.guidance_scale,
                        output_type="pt",
                        height=config.resolution,
                        width=config.resolution,
                        noise_level=config.sample.noise_level,
                        generator=generator,
                        solver=sample_solver,
                        deterministic=sample_deterministic,
                    )
                    k_prefix = mix_rng.randint(1, config.sample.num_steps) if mix_rng.random() < state_mix else 0
                    gamma_b = None
                    if gamma_hook is not None:  # one composition weight per prompt
                        gamma_b = torch.tensor([gamma_levels[mix_rng.randrange(len(gamma_levels))] for _ in prompts], device=accelerator.device)
                    peft_model = unwrap_model(transformer, accelerator)
                    hook = None
                    if k_prefix:
                        # every denoising step is one transformer call (CFG is batched): run the first k_prefix
                        # calls with the prefix field, then switch back to the student adapter
                        calls = [0]

                        def _prefix_switch(module, args, kwargs):
                            if calls[0] == 0:
                                if state_mix_source == "base":
                                    peft_model.base_model.disable_adapter_layers()
                                else:
                                    peft_model.set_adapter(slot_adapter_names[teacher_idx][0])
                            elif calls[0] == k_prefix:
                                peft_model.base_model.enable_adapter_layers()
                                peft_model.set_adapter("default")
                            calls[0] += 1

                        hook = peft_model.register_forward_pre_hook(_prefix_switch, with_kwargs=True)
                        epoch_mixed.append(k_prefix)
                    try:
                        with _gamma_ctx(gamma_b):
                            images, latents, _ = pipeline_with_logprob(
                                pipeline,
                                **sample_kw,
                            )
                    finally:
                        if hook is not None:
                            hook.remove()
                            peft_model.base_model.enable_adapter_layers()
                            peft_model.set_adapter("default")

            latents = torch.stack(
                latents, dim=1
            )
            timesteps = pipeline.scheduler.timesteps.repeat(
                config.sample.train_batch_size, 1
            )
            if timesteps.shape[0] != latents.shape[0]:
                timesteps = timesteps[: latents.shape[0]]

            sample_neg_prompt_embeds_b = sample_neg_prompt_embeds[: prompt_embeds.shape[0]]
            sample_neg_pooled_prompt_embeds_b = sample_neg_pooled_prompt_embeds[
                : pooled_prompt_embeds.shape[0]
            ]

            if query == "single":
                # one uniformly drawn training step per trajectory (per-sample timesteps are supported)
                ar = torch.arange(latents.shape[0], device=latents.device)
                jq = torch.randint(0, num_train_timesteps, (latents.shape[0],), device=latents.device)
                step_inputs = [(latents[ar, jq], latents[ar, jq + 1], timesteps[ar, jq])]
            else:
                step_inputs = [(latents[:, j], latents[:, j + 1], timesteps[:, j]) for j in range(config.sample.num_steps)]

            def _teacher_means(adapter_name, gs):
                """Per-step transition means of one field along the student rollout; None = frozen base."""
                model = unwrap_model(transformer, accelerator)
                if adapter_name is None:
                    ctx = model.disable_adapter()
                else:
                    model.set_adapter(adapter_name)
                    ctx = contextlib.nullcontext()
                out = []
                with ctx:
                    for lat_j, next_j, ts_j in step_inputs:
                        out.append(
                            compute_teacher_step_mean(
                                transformer=transformer,
                                pipeline=pipeline,
                                latents_at_j=lat_j,
                                next_latent_at_j=next_j,
                                timestep_at_j=ts_j,
                                cond_embeds=prompt_embeds,
                                cond_pooled=pooled_prompt_embeds,
                                neg_embeds=sample_neg_prompt_embeds_b,
                                neg_pooled=sample_neg_pooled_prompt_embeds_b,
                                guidance_scale=gs,
                                noise_level=config.sample.noise_level,
                                solver=sample_solver,
                                deterministic=sample_deterministic,
                            )
                        )
                return torch.stack(out, dim=1).float()

            slot_teacher_means_per_teacher = []
            with autocast():
                with torch.no_grad():
                    if target_mode == "route":
                        for k_idx, adapter_name in enumerate(slot_adapters):
                            slot_teacher_means_per_teacher.append(
                                _teacher_means(adapter_name, slot_guidance_scales[k_idx])
                            )
                    else:
                        # gated: own-domain teacher at weight 1, the others at gamma (per-domain override);
                        # convex: every teacher at 1/K
                        base_gs = float(config.sample.guidance_scale)
                        mu_base = _teacher_means(None, base_gs)
                        mu = mu_base.clone()
                        base_at = {base_gs: mu_base}  # frozen base at a donor's own CFG, computed on first use

                        def _matched(delta, gs):
                            if donor_delta == "cross" or gs == base_gs:
                                return delta
                            if gs not in base_at:
                                base_at[gs] = _teacher_means(None, gs)
                            return cfg_matched(delta, mu_base - base_at[gs], donor_delta)
                        donor_mask = 1.0
                        if donor_sigma_max is not None:  # SD3 timesteps are sigma * 1000
                            sig = torch.stack([ts.float() for _, _, ts in step_inputs], dim=1) / 1000.0
                            donor_mask = (sig <= donor_sigma_max).to(mu_base.dtype).view(*sig.shape, 1, 1, 1).to(mu_base.device)
                        gscale = 1.0 if gamma_b is None else gamma_b.view(-1, 1, 1, 1, 1).to(mu_base.dtype)  # donor terms x g
                        receiver = slot_idx_to_name[teacher_idx]
                        own_delta = None
                        donor_names = [slot_idx_to_name[tn] for tn in range(len(teachers)) if tn != teacher_idx]
                        donor_names += [d_name for d_name, _, _ in donor_adapters] if target_mode == "gated" else []
                        if any(proj_beta(receiver, d) > 0.0 for d in donor_names):  # own delta first: donors are projected against it
                            own_delta = _teacher_means(slot_adapter_names[teacher_idx][0], slot_adapter_guidance_scales[teacher_idx][0]) - mu_base
                            mu += own_weight_of(own_weight, receiver) * own_delta
                        anchor_name, anchor_delta = None, None
                        if receiver in own_conflict:  # conflict-aware composition: the anchor's delta first
                            anchor_name, anchor_beta = str(own_conflict[receiver][0]), float(own_conflict[receiver][1])
                            a_adapter, a_gs = next((ad, g) for n_, ad, g in donor_adapters if n_ == anchor_name)
                            anchor_delta = _matched(_teacher_means(a_adapter, a_gs) - mu_base, a_gs)

                        def _donor(delta, donor):
                            beta = proj_beta(receiver, donor)
                            if own_delta is None or beta == 0.0:
                                return delta
                            epoch_proj.append(overlap_summary(delta, own_delta))
                            return project_out_agreeing(delta, own_delta, beta, donor_proj_patch)

                        for tn in range(len(teachers)):
                            if target_mode == "convex":
                                w = 1.0 / len(teachers)
                            else:
                                w = own_weight_of(own_weight, receiver) if tn == teacher_idx else out_weight(receiver, slot_idx_to_name[tn])
                            if w == 0.0 or (own_delta is not None and tn == teacher_idx):
                                continue
                            gs_k = slot_adapter_guidance_scales[tn][0]
                            mu_k = _teacher_means(slot_adapter_names[tn][0], gs_k)
                            if tn == teacher_idx:
                                d_own = mu_k - mu_base
                                if anchor_delta is not None:
                                    epoch_proj.append(overlap_summary(d_own, anchor_delta))
                                    d_own = project_out_agreeing(d_own, anchor_delta, anchor_beta, 2, sign="conflict")
                                if receiver in own_sigma_max:  # the own term only at low noise
                                    sig_o = torch.stack([ts.float() for _, _, ts in step_inputs], dim=1) / 1000.0
                                    d_own = d_own * (sig_o <= own_sigma_max[receiver]).to(d_own.dtype).view(*sig_o.shape, 1, 1, 1).to(d_own.device)
                                mu += w * d_own
                            else:
                                mu += w * donor_mask * gscale * _donor(_matched(mu_k - mu_base, gs_k), slot_idx_to_name[tn])
                            del mu_k
                        if target_mode == "gated":
                            for d_name, d_adapter, d_gs in donor_adapters:
                                w = out_weight(receiver, d_name, default=0.0)
                                if w == 0.0:
                                    continue
                                gs = 1.0 if d_name in gamma_fixed.get(receiver, ()) else gscale  # a fixed donor acts as receiver
                                if d_name == anchor_name:  # already computed for the conflict-aware own term
                                    mu += w * donor_mask * gs * _donor(anchor_delta, d_name)
                                    continue
                                mu_k = _teacher_means(d_adapter, d_gs)
                                mu += w * donor_mask * gs * _donor(_matched(mu_k - mu_base, d_gs), d_name)
                                del mu_k
                        slot_teacher_means_per_teacher.append(mu)

            unwrap_model(transformer, accelerator).set_adapter("default")

            teacher_prev_sample_means_slot = torch.stack(
                slot_teacher_means_per_teacher, dim=2
            )
            slot_K = teacher_prev_sample_means_slot.shape[2]

            if slot_K < max_teachers_per_slot:
                B_dim, T_dim, _, C_dim, H_dim, W_dim = (
                    teacher_prev_sample_means_slot.shape
                )
                pad = torch.zeros(
                    B_dim,
                    T_dim,
                    max_teachers_per_slot - slot_K,
                    C_dim,
                    H_dim,
                    W_dim,
                    dtype=teacher_prev_sample_means_slot.dtype,
                    device=teacher_prev_sample_means_slot.device,
                )
                teacher_prev_sample_means = torch.cat(
                    [teacher_prev_sample_means_slot, pad], dim=2
                )
            else:
                teacher_prev_sample_means = teacher_prev_sample_means_slot

            batch_proxy_fn = proxy_reward_fns_per_teacher[teacher_idx]
            if batch_proxy_fn is None:
                monitor_fut = None
            else:
                with torch.no_grad():
                    monitor_fut = executor.submit(
                        batch_proxy_fn,
                        images,
                        prompts,
                        prompt_metadata,
                        only_strict=True,
                    )
                time.sleep(0)

            samples.append(
                {
                    "prompt_embeds": prompt_embeds,
                    "pooled_prompt_embeds": pooled_prompt_embeds,
                    "timesteps": timesteps if query == "all" else step_inputs[0][2][:, None],
                    "latents": latents[:, :-1] if query == "all" else step_inputs[0][0][:, None],
                    "next_latents": latents[:, 1:] if query == "all" else step_inputs[0][1][:, None],

                    "teacher_prev_sample_means": teacher_prev_sample_means,
                    "monitor": monitor_fut,
                    **({"gamma": gamma_b} if gamma_b is not None else {}),
                }
            )

        for sample in tqdm(
            samples,
            desc="Waiting for monitor scores",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
            if sample["monitor"] is None:
                sample["monitor"] = {}
            else:
                with torch.no_grad():
                    proxy_out, _proxy_meta = sample["monitor"].result()
                sample["monitor"] = {
                    key: torch.as_tensor(value, device=accelerator.device).float()
                    for key, value in proxy_out.items()
                }

        all_monitor_keys = sorted({k for s in samples for k in s["monitor"].keys()})
        for s in samples:
            n = s["timesteps"].shape[0]
            for k in all_monitor_keys:
                if k not in s["monitor"]:
                    s["monitor"][k] = torch.full(
                        (n,), -10.0, device=accelerator.device, dtype=torch.float32
                    )

        samples = {
            k: torch.cat([s[k] for s in samples], dim=0)
            if not isinstance(samples[0][k], dict)
            else {
                sub_key: torch.cat([s[k][sub_key] for s in samples], dim=0)
                for sub_key in samples[0][k]
            }
            for k in samples[0].keys()
        }

        if epoch % 10 == 0 and accelerator.is_main_process:

            with tempfile.TemporaryDirectory() as tmpdir:
                num_samples = min(15, len(images))
                sample_indices = random.sample(range(len(images)), num_samples)

                for idx, i in enumerate(sample_indices):
                    image = images[i]
                    pil = Image.fromarray(
                        (image.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                    )
                    pil = pil.resize((config.resolution, config.resolution))
                    pil.save(os.path.join(tmpdir, f"{idx}.jpg"))

                sampled_prompts = [prompts[i] for i in sample_indices]

                if "avg" in samples["monitor"]:
                    mon_avg = samples["monitor"]["avg"][-len(images) :]
                    sampled_monitor = [mon_avg[i].item() for i in sample_indices]
                else:
                    sampled_monitor = [float("nan")] * len(sample_indices)
                def _format_caption(prompt, proxy_avg):
                    return f"{prompt:.100} | proxy_avg: {float(proxy_avg):.2f}"

                wandb.log(
                    {
                        "images": [
                            wandb.Image(
                                os.path.join(tmpdir, f"{idx}.jpg"),
                                caption=_format_caption(prompt, proxy_avg),
                            )
                            for idx, (prompt, proxy_avg) in enumerate(
                                zip(sampled_prompts, sampled_monitor)
                            )
                        ],
                    },
                    step=global_step,
                )

        gathered_monitor = {
            key: accelerator.gather(value).detach().float().cpu().numpy()
            for key, value in samples["monitor"].items()
        }
        if accelerator.is_main_process:
            monitor_log = {"epoch": epoch}
            for key, value in gathered_monitor.items():
                if "_strict_accuracy" in key or "_accuracy" in key:
                    continue
                valid = value[value != -10]
                if valid.size > 0:
                    monitor_log[f"monitor_{key}"] = float(valid.mean())
            wandb.log(monitor_log, step=global_step)

        del samples["monitor"]

        total_batch_size, num_timesteps = samples["timesteps"].shape

        assert num_timesteps == (config.sample.num_steps if query == "all" else 1)

        for inner_epoch in range(config.train.num_inner_epochs):

            perm = torch.randperm(total_batch_size, device=accelerator.device)
            samples = {k: v[perm] for k, v in samples.items()}

            samples_batched = {
                k: v.reshape(-1, total_batch_size//config.sample.num_batches_per_epoch, *v.shape[1:])
                for k, v in samples.items()
            }

            samples_batched = [
                dict(zip(samples_batched, x)) for x in zip(*samples_batched.values())
            ]

            pipeline.transformer.train()
            info = defaultdict(list)
            for i, sample in tqdm(
                list(enumerate(samples_batched)),
                desc=f"Epoch {epoch}.{inner_epoch}: training",
                position=0,
                disable=not accelerator.is_local_main_process,
            ):
                if config.train.cfg:

                    embeds = torch.cat(
                        [train_neg_prompt_embeds[:len(sample["prompt_embeds"])], sample["prompt_embeds"]]
                    )
                    pooled_embeds = torch.cat(
                        [train_neg_pooled_prompt_embeds[:len(sample["pooled_prompt_embeds"])], sample["pooled_prompt_embeds"]]
                    )
                else:
                    embeds = sample["prompt_embeds"]
                    pooled_embeds = sample["pooled_prompt_embeds"]

                train_timesteps = [0] if query == "single" else [step_index for step_index in range(num_train_timesteps)]
                for j in tqdm(
                    train_timesteps,
                    desc="Timestep",
                    position=1,
                    leave=False,
                    disable=not accelerator.is_local_main_process,
                ):
                    with accelerator.accumulate(transformer):
                        with autocast(), _gamma_ctx(sample.get("gamma")):
                                prev_sample_mean, std_dev_t = compute_student_step(
                                    transformer, pipeline, sample, j, embeds, pooled_embeds, config
                                )

                        teacher_prev_mean = sample[
                            "teacher_prev_sample_means"
                        ][:, j].detach()

                        delta = (
                            prev_sample_mean.float().unsqueeze(1)
                            - teacher_prev_mean.float()
                        )

                        if float(config.sample.noise_level) <= 0.0:
                            per_step_kl = 0.5 * (delta ** 2)
                        else:

                            sigma_sq = (
                                std_dev_t.float() ** 2
                            ).clamp(min=1e-8).unsqueeze(1)
                            per_step_kl = (delta ** 2) / (2.0 * sigma_sq)

                        per_step_kl_per_teacher_scalar = per_step_kl.mean(
                            dim=tuple(range(2, per_step_kl.ndim))
                        )
                        per_step_kl_scalar = per_step_kl_per_teacher_scalar.sum(dim=1)

                        distill_loss = per_step_kl_scalar.mean()
                        loss = distill_loss

                        info["policy_loss"].append(distill_loss)
                        epoch_losses.append(float(distill_loss.detach()))
                        info["train_reverse_kl"].append(per_step_kl_scalar.mean())
                        info["loss"].append(loss)

                        accelerator.backward(loss)
                        if accelerator.sync_gradients:
                            grad_norm = accelerator.clip_grad_norm_(
                                transformer.parameters(), config.train.max_grad_norm
                            )
                            info["grad_norm"].append(grad_norm)
                        optimizer.step()
                        optimizer.zero_grad()

                    if accelerator.sync_gradients:

                        info = {k: torch.mean(torch.stack(v)) for k, v in info.items()}
                        info = accelerator.reduce(info, reduction="mean")
                        info.update({"epoch": epoch, "inner_epoch": inner_epoch})
                        if accelerator.is_main_process:
                            wandb.log(info, step=global_step)
                        global_step += 1
                        info = defaultdict(list)
                if config.train.ema:
                    ema.step(transformer_trainable_parameters, global_step)

        epoch+=1
        if accelerator.is_main_process:
            os.makedirs(config.save_dir, exist_ok=True)
            with open(os.path.join(config.save_dir, "train_log.jsonl"), "a") as f:
                f.write(json.dumps({"epoch": epoch, "global_step": global_step, "loss": float(np.mean(epoch_losses)) if epoch_losses else None,
                                    "sec": time.time() - epoch_t0, "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
                                    "mixed_prefix_rank0": epoch_mixed,
                                    "proj_agree_cos_rank0": np.mean(epoch_proj, axis=0).tolist() if epoch_proj else None}) + "\n")
        epoch_t0, epoch_losses, epoch_mixed, epoch_proj = time.time(), [], [], []
        if config.save_freq and (epoch % config.save_freq == 0 or epoch >= config.num_epochs):
            save_ckpt(config.save_dir, transformer, epoch, accelerator, ema, transformer_trainable_parameters, config)
            accelerator.wait_for_everyone()
        if (resume_freq and epoch % resume_freq == 0) or (config.save_freq and epoch % config.save_freq == 0) or epoch >= config.num_epochs:
            save_resume_state(config.save_dir, accelerator, transformer_trainable_parameters, ema, optimizer, epoch, global_step, mix_rng)
        if epoch >= config.num_epochs:
            break

if __name__ == "__main__":
    app.run(main)
