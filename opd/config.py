"""Training configs (ml_collections), one function per run; see README.md for the configs behind each result.
  accelerate launch opd/train_opd.py --config opd/config.py:<name>     (or: bash scripts/train.sh <gpus> <name>)
"""
import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "third_party/DiffusionOPD/dataset")
MODELS = os.environ.get("COMPOSEOPD_MODELS", "models")


def _base():
    spec = importlib.util.spec_from_file_location("dopd_base", os.path.join(os.path.dirname(__file__), "dopd_config", "base.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_config()


def _common(name: str):
    config = _base()
    config.pretrained.model = os.path.join(MODELS, "stable-diffusion-3.5-medium")
    config.use_lora = True
    config.resolution = 512
    config.max_seq_len = 256
    config.mixed_precision = "fp16"

    config.sample.num_steps = 10
    config.sample.eval_num_steps = 40
    config.sample.guidance_scale = 4.5
    config.sample.teacher_guidance_scale = 4.5
    config.sample.noise_level = 0.0
    config.sample.train_batch_size = 3
    config.sample.num_image_per_prompt = 1
    config.sample.num_batches_per_epoch = 3
    config.sample.test_batch_size = 16
    config.sample.global_std = False
    config.sample.same_latent = False

    config.train.batch_size = config.sample.train_batch_size
    config.train.gradient_accumulation_steps = config.sample.num_batches_per_epoch
    config.train.num_inner_epochs = 1
    config.train.timestep_fraction = 0.99
    config.train.ema = True
    config.train.beta = 0.0
    config.train.learning_rate = 3e-4

    config.prompt_fn = "general_ocr"
    config.reward_fn = {}
    config.proxy_reward_fn = {}
    config.dataset = os.path.join(DATA, "pickscore")
    teacher = lambda n, d, path, pf: {
        "name": n, "dataset": os.path.join(DATA, d), "lora_path": os.path.join(MODELS, path),
        "proxy_reward": {}, "prompt_fn": pf, "guidance_scale": 4.5,
    }
    config.train.teachers = [
        teacher("pickscore", "pickscore", "SD3.5M-FlowGRPO-PickScore", "general_ocr"),
        teacher("ocr", "ocr", "SD3.5M-FlowGRPO-Text", "general_ocr"),
        teacher("geneval", "geneval", "SD3.5M-FlowGRPO-GenEval", "geneval"),
    ]

    config.num_epochs = 300
    config.save_freq = 50
    config.eval_freq = 10**9
    config.run_name = name
    config.logdir = os.path.join(ROOT, "runs/opd/accelerate")
    config.save_dir = os.path.join(ROOT, "runs/opd", name)
    config.save_eval_dir = ""
    return config


def opd_route():
    config = _common("opd_route")
    config.train.target_mode = "route"
    return config


def opd_gated():
    config = _common("opd_gated_g0.5")
    config.train.target_mode = "gated"
    config.train.gamma = 0.5
    return config


def _one_gpu(config, name, seed):
    config.sample.num_batches_per_epoch = 9
    config.train.gradient_accumulation_steps = 9
    config.seed = seed
    config.run_name = name
    config.save_dir = os.path.join(ROOT, "runs/opd", name)
    return config


def route_s1():
    return _one_gpu(opd_route(), "opd_route_s1", 1)


def route_s2():
    return _one_gpu(opd_route(), "opd_route_s2", 2)


def gated_s1():
    return _one_gpu(opd_gated(), "opd_gated_g0.5_s1", 1)


def gated_s2():
    return _one_gpu(opd_gated(), "opd_gated_g0.5_s2", 2)


def gated_single():
    config = _one_gpu(opd_gated(), "opd_gated_g0.5_single", 42)
    config.train.query = "single"
    config.num_epochs = 1200
    config.save_freq = 300
    return config


def gated_s1_3gpu():
    config = opd_gated()
    config.seed = 1
    config.run_name = "opd_gated_g0.5_s1"
    config.save_dir = os.path.join(ROOT, "runs/opd", config.run_name)
    return config


def route_single():
    config = _one_gpu(opd_route(), "opd_route_single", 42)
    config.train.query = "single"
    config.num_epochs = 1200
    config.save_freq = 300
    return config


def _three_gpu(config, name, seed):
    config.seed = seed
    config.run_name = name
    config.save_dir = os.path.join(ROOT, "runs/opd", name)
    return config


def route_s1_3g():
    return _three_gpu(opd_route(), "opd_route_s1", 1)


def route_s2_3g():
    return _three_gpu(opd_route(), "opd_route_s2", 2)


def gated_s2_3g():
    return _three_gpu(opd_gated(), "opd_gated_g0.5_s2", 2)


def gated_single_3g():
    config = _three_gpu(opd_gated(), "opd_gated_g0.5_single", 42)
    config.train.query = "single"
    config.num_epochs = 1200
    config.save_freq = 300
    return config


def route_single_3g():
    config = _three_gpu(opd_route(), "opd_route_single", 42)
    config.train.query = "single"
    config.num_epochs = 1200
    config.save_freq = 300
    return config


def opd_convex():
    config = _common("opd_convex")
    config.train.target_mode = "convex"
    return config


def convex_3g():
    return _three_gpu(opd_convex(), "opd_convex", 42)


def convex_s1_3g():
    return _three_gpu(opd_convex(), "opd_convex_s1", 1)


def convex_s2_3g():
    return _three_gpu(opd_convex(), "opd_convex_s2", 2)


def _additive(name, seed):
    config = _three_gpu(opd_gated(), name, seed)
    config.train.gamma = 1.0
    return config


def additive_3g():
    return _additive("opd_additive", 42)


def additive_s1_3g():
    return _additive("opd_additive_s1", 1)


def additive_s2_3g():
    return _additive("opd_additive_s2", 2)


def gated_probe_3g(seed=42, name="opd_gated_probe"):
    config = _three_gpu(opd_gated(), name, seed)
    config.train.gamma_by_donor = {"pickscore": 1.0, "ocr": 0.25, "geneval": 0.0}
    return config


def gated_probe_s1_3g():
    return gated_probe_3g(1, "opd_gated_probe_s1")


def gated_probe_s2_3g():
    return gated_probe_3g(2, "opd_gated_probe_s2")


STRICT_MATRIX = {
    "geneval": {"pickscore": 0.5, "ocr": 0.0},
    "ocr": {"pickscore": 1.0, "geneval": 0.0},
    "pickscore": {"ocr": 0.25, "geneval": 0.0},
}


def gated_strict_3g(seed=42, name="opd_gated_strict"):
    config = _three_gpu(opd_gated(), name, seed)
    config.train.gamma_matrix = {r: dict(row) for r, row in STRICT_MATRIX.items()}
    return config


def gated_strict_s1_3g():
    return gated_strict_3g(1, "opd_gated_strict_s1")


def gated_strict_s2_3g():
    return gated_strict_3g(2, "opd_gated_strict_s2")


DOPD_TEACHERS = {"pickscore": "AesTeacher", "ocr": "OCRTeacher", "geneval": "GenEvalTeacher"}


def _dopd_teachers(config, name, seed):
    config = _three_gpu(config, name, seed)
    for t in config.train.teachers:
        t["lora_path"] = os.path.join(ROOT, "runs/models/dopd_peft010", DOPD_TEACHERS[t["name"]], "lora")
    return config


def dopdT_route_3g(seed=42, name="opd_dopdT_route"):
    return _dopd_teachers(opd_route(), name, seed)


def dopdT_strict_3g(seed=42, name="opd_dopdT_strict"):
    config = _dopd_teachers(opd_gated(), name, seed)
    config.train.gamma_matrix = {r: dict(row) for r, row in STRICT_MATRIX.items()}
    return config


def dopdT_route_s1_3g():
    return dopdT_route_3g(1, "opd_dopdT_route_s1")


def dopdT_strict_s1_3g():
    return dopdT_strict_3g(1, "opd_dopdT_strict_s1")


DOPD_STUDENT = os.path.join(ROOT, "runs/models/dopd_peft010/Student/lora")


def _from_dopd_student(config, name, seed=42, epochs=100):
    config = _dopd_teachers(config, name, seed)
    config.train.lora_path = DOPD_STUDENT
    config.num_epochs = epochs
    config.save_freq = 50
    return config


def dopdS_route_3g(seed=42, name="opd_dopdS_route"):
    return _from_dopd_student(opd_route(), name, seed)


def dopdS_route_s1_3g():
    return dopdS_route_3g(1, "opd_dopdS_route_s1")


def dopdS_route_s2_3g():
    return dopdS_route_3g(2, "opd_dopdS_route_s2")


DOPDT_PROBE_MATRIX = {
    "geneval": {"ocr": 1.0, "pickscore": 1.0},
    "ocr": {"geneval": 0.25, "pickscore": 0.0},
    "pickscore": {"geneval": 0.0, "ocr": 0.0},
}


def _with_matrix(config, matrix):
    config.train.gamma_matrix = {r: dict(row) for r, row in matrix.items()}
    return config


def dopdT_probe_3g(seed=42, name="opd_dopdT_probe"):
    return _with_matrix(_dopd_teachers(opd_gated(), name, seed), DOPDT_PROBE_MATRIX)


def dopdT_probe_s1_3g():
    return dopdT_probe_3g(1, "opd_dopdT_probe_s1")


def dopdS_probe_3g(seed=42, name="opd_dopdS_probe"):
    return _with_matrix(_from_dopd_student(opd_gated(), name, seed), DOPDT_PROBE_MATRIX)


def dopdS_probe_s1_3g():
    return dopdS_probe_3g(1, "opd_dopdS_probe_s1")


def dopdS_probe_s2_3g():
    return dopdS_probe_3g(2, "opd_dopdS_probe_s2")


def _geneval_cfg1(config):
    for t in config.train.teachers:
        if t["name"] == "geneval":
            t["guidance_scale"] = 1.0
    return config


def dopdS_route_gcfg1_3g(seed=42, name="opd_dopdS_route_gcfg1"):
    return _geneval_cfg1(dopdS_route_3g(seed, name))


def dopdS_route_gcfg1_s1_3g():
    return dopdS_route_gcfg1_3g(1, "opd_dopdS_route_gcfg1_s1")


def dopdS_route_gcfg1_s2_3g():
    return dopdS_route_gcfg1_3g(2, "opd_dopdS_route_gcfg1_s2")


def dopdS_probe_gcfg1_3g():
    return _geneval_cfg1(dopdS_probe_3g(42, "opd_dopdS_probe_gcfg1"))


DOPDT_GCFG1_JOINT_MATRIX = {
    "geneval": {"ocr": 0.25, "pickscore": 0.25},
    "ocr": {"geneval": 0.0, "pickscore": 0.0},
    "pickscore": {"geneval": 0.0, "ocr": 0.0},
}


def dopdS_probe2_gcfg1_3g(seed=42, name="opd_dopdS_probe2_gcfg1"):
    return _geneval_cfg1(_with_matrix(_from_dopd_student(opd_gated(), name, seed), DOPDT_GCFG1_JOINT_MATRIX))


def dopdS_probe2_gcfg1_s1_3g():
    return dopdS_probe2_gcfg1_3g(1, "opd_dopdS_probe2_gcfg1_s1")


def dopdS_probe2_gcfg1_s2_3g():
    return dopdS_probe2_gcfg1_3g(2, "opd_dopdS_probe2_gcfg1_s2")


DOPDT_GCFG1_E1_MATRIX = {**DOPDT_GCFG1_JOINT_MATRIX, "ocr": {"geneval": 0.5, "pickscore": 0.0}}


def dopdS_probe3_gcfg1_3g(seed=42, name="opd_dopdS_probe3_gcfg1"):
    config = _geneval_cfg1(_with_matrix(_from_dopd_student(opd_gated(), name, seed), DOPDT_GCFG1_E1_MATRIX))
    config.train.donor_delta = "perp"
    return config


def dopdS_probe3_gcfg1_s1_3g():
    return dopdS_probe3_gcfg1_3g(1, "opd_dopdS_probe3_gcfg1_s1")


def dopdS_probe3_gcfg1_s2_3g():
    return dopdS_probe3_gcfg1_3g(2, "opd_dopdS_probe3_gcfg1_s2")


def _as_one_gpu(config):
    config.sample.num_batches_per_epoch = 9
    config.train.gradient_accumulation_steps = 9
    config.run_name += "_1g"
    config.save_dir += "_1g"
    return config


def dopdS_route_gcfg1_1g():
    return _as_one_gpu(dopdS_route_gcfg1_3g())


def dopdS_route_gcfg1_s1_1g():
    return _as_one_gpu(dopdS_route_gcfg1_s1_3g())


def dopdS_route_gcfg1_s2_1g():
    return _as_one_gpu(dopdS_route_gcfg1_s2_3g())


def dopdS_probe2_gcfg1_1g():
    return _as_one_gpu(dopdS_probe2_gcfg1_3g())


def dopdS_probe2_gcfg1_s1_1g():
    return _as_one_gpu(dopdS_probe2_gcfg1_s1_3g())


def dopdS_probe2_gcfg1_s2_1g():
    return _as_one_gpu(dopdS_probe2_gcfg1_s2_3g())


def dopdS_probe3_gcfg1_1g():
    return _as_one_gpu(dopdS_probe3_gcfg1_3g())


def dopdS_probe3_gcfg1_s1_1g():
    return _as_one_gpu(dopdS_probe3_gcfg1_s1_3g())


def dopdS_probe3_gcfg1_s2_1g():
    return _as_one_gpu(dopdS_probe3_gcfg1_s2_3g())


def dopdS_route_1g():
    return _as_one_gpu(dopdS_route_3g())


def dopdS_route_s1_1g():
    return _as_one_gpu(dopdS_route_s1_3g())


def dopdS_route_s2_1g():
    return _as_one_gpu(dopdS_route_s2_3g())


def dopdS_probe_1g():
    return _as_one_gpu(dopdS_probe_3g())


def dopdS_probe_s1_1g():
    return _as_one_gpu(dopdS_probe_s1_3g())


def dopdS_probe_s2_1g():
    return _as_one_gpu(dopdS_probe_s2_3g())


def route_1g():
    return _as_one_gpu(_three_gpu(opd_route(), "opd_route", 42))


def route_s1_1g():
    return _as_one_gpu(route_s1_3g())


def route_s2_1g():
    return _as_one_gpu(route_s2_3g())


def gated_strict_1g():
    return _as_one_gpu(gated_strict_3g())


def gated_strict_s1_1g():
    return _as_one_gpu(gated_strict_s1_3g())


def gated_strict_s2_1g():
    return _as_one_gpu(gated_strict_s2_3g())


def dopdT_route_1g():
    return _as_one_gpu(dopdT_route_3g())


def dopdT_route_s1_1g():
    return _as_one_gpu(dopdT_route_s1_3g())


def dopdT_route_s2_1g():
    return _as_one_gpu(dopdT_route_3g(2, "opd_dopdT_route_s2"))


def dopdT_probe_1g():
    return _as_one_gpu(dopdT_probe_3g())


def dopdT_probe_s1_1g():
    return _as_one_gpu(dopdT_probe_s1_3g())


def dopdT_probe_s2_1g():
    return _as_one_gpu(dopdT_probe_3g(2, "opd_dopdT_probe_s2"))


DOPDT_DIAG_OWN_WEIGHT = {"geneval": 1.25, "ocr": 1.0, "pickscore": 1.1}


def dopdS_diag_3g(seed=42, name="opd_dopdS_diag"):
    config = dopdS_probe_3g(seed, name)
    config.train.own_weight = dict(DOPDT_DIAG_OWN_WEIGHT)
    return config


def dopdS_diag_1g():
    return _as_one_gpu(dopdS_diag_3g())


def dopdS_diag_s1_1g():
    return _as_one_gpu(dopdS_diag_3g(1, "opd_dopdS_diag_s1"))


def dopdS_diag_s2_1g():
    return _as_one_gpu(dopdS_diag_3g(2, "opd_dopdS_diag_s2"))


SELFOPD_DONOR = {"name": "selfopd", "lora_path": os.path.join(ROOT, "runs/models/selfopd_peft010/lora"), "guidance_scale": 4.5}
DOPDT_SELF_MATRIX = {
    "geneval": {**DOPDT_PROBE_MATRIX["geneval"], "selfopd": 1.0},
    "ocr": {**DOPDT_PROBE_MATRIX["ocr"], "selfopd": 1.0},
    "pickscore": {**DOPDT_PROBE_MATRIX["pickscore"], "selfopd": 0.25},
}


def dopdS_self_3g(seed=42, name="opd_dopdS_self"):
    config = _with_matrix(_from_dopd_student(opd_gated(), name, seed), DOPDT_SELF_MATRIX)
    config.train.extra_donors = [dict(SELFOPD_DONOR)]
    return config


def dopdS_self_1g():
    return _as_one_gpu(dopdS_self_3g())


def dopdS_self_s1_1g():
    return _as_one_gpu(dopdS_self_3g(1, "opd_dopdS_self_s1"))


def dopdS_self_s2_1g():
    return _as_one_gpu(dopdS_self_3g(2, "opd_dopdS_self_s2"))


DOPDT_ZOO_MATRIX = {**DOPDT_SELF_MATRIX, "geneval": {"ocr": 0.0, "pickscore": 0.0, "selfopd": 1.0}}


def _dopdS_zoo(seed, name, start=None):
    config = _with_matrix(dopdS_self_3g(seed, name), DOPDT_ZOO_MATRIX)
    config.train.own_weight = {"geneval": 0.0}
    config.train.lora_path = start or config.train.lora_path
    return _as_one_gpu(config)


def dopdS_zooA_1g():
    return _dopdS_zoo(42, "opd_dopdS_zooA")


def dopdS_zooA_s1_1g():
    return _dopdS_zoo(1, "opd_dopdS_zooA_s1")


def dopdS_zooA_s2_1g():
    return _dopdS_zoo(2, "opd_dopdS_zooA_s2")


def dopdS_zooB_1g():
    return _dopdS_zoo(42, "opd_dopdS_zooB", SELFOPD_DONOR["lora_path"])


def dopdS_zooB_s1_1g():
    return _dopdS_zoo(1, "opd_dopdS_zooB_s1", SELFOPD_DONOR["lora_path"])


def dopdS_zooB_s2_1g():
    return _dopdS_zoo(2, "opd_dopdS_zooB_s2", SELFOPD_DONOR["lora_path"])


def dopdS_zooB_long_1g():
    return _to_300(dopdS_zooB_1g())


def dopdS_zooB_long_s1_1g():
    return _to_300(dopdS_zooB_s1_1g())


def dopdS_zooB_long_s2_1g():
    return _to_300(dopdS_zooB_s2_1g())


DOPDT_ZROUTE2_MATRIX = {
    "geneval": {"ocr": 0.0, "pickscore": 0.0, "selfopd": 1.0},
    "ocr": {"geneval": 0.0, "pickscore": 0.0, "selfopd": 0.0},
    "pickscore": {"geneval": 0.0, "ocr": 0.0, "selfopd": 0.0},
}


def _dopdS_zroute(seed, name):
    config = _from_dopd_student(opd_route(), name, seed)
    config.train.lora_path = SELFOPD_DONOR["lora_path"]
    return _to_300(_as_one_gpu(config))


def _dopdS_zroute2(seed, name):
    config = _with_matrix(dopdS_self_3g(seed, name), DOPDT_ZROUTE2_MATRIX)
    config.train.own_weight = {"geneval": 0.0}
    config.train.lora_path = SELFOPD_DONOR["lora_path"]
    return _to_300(_as_one_gpu(config))


def dopdS_zroute_s1_1g():
    return _dopdS_zroute(1, "opd_dopdS_zroute_s1")


def dopdS_zroute_s2_1g():
    return _dopdS_zroute(2, "opd_dopdS_zroute_s2")


def dopdS_zroute2_s1_1g():
    return _dopdS_zroute2(1, "opd_dopdS_zroute2_s1")


def dopdS_zroute2_s2_1g():
    return _dopdS_zroute2(2, "opd_dopdS_zroute2_s2")


def dopdS_zooA_long_s1_1g():
    return _to_300(dopdS_zooA_s1_1g())


def dopdS_zooA_long_s2_1g():
    return _to_300(dopdS_zooA_s2_1g())


FLOWOPD_DONOR = {"name": "flowopd", "lora_path": os.path.join(ROOT, "runs/models/flowopd_peft010/lora"), "guidance_scale": 4.5}
DOPDT_ZC_MATRIX = {
    "geneval": {"ocr": 0.0, "pickscore": 0.0, "selfopd": 1.0, "flowopd": 1.0},
    "ocr": {"geneval": 0.25, "pickscore": 0.0, "selfopd": 1.0, "flowopd": 1.0},
    "pickscore": {"geneval": 0.0, "ocr": 0.0, "selfopd": 0.25},
}


def dopdS_zooC_1g():
    config = _with_matrix(dopdS_self_3g(42, "opd_dopdS_zooC"), DOPDT_ZC_MATRIX)
    config.train.own_weight = {"geneval": 0.0}
    config.train.extra_donors = [dict(SELFOPD_DONOR), dict(FLOWOPD_DONOR)]
    return _as_one_gpu(config)


def dopdS_zroute_1g():
    return _dopdS_zroute(42, "opd_dopdS_zroute")


def dopdS_zroute2_1g():
    return _dopdS_zroute2(42, "opd_dopdS_zroute2")


def dopdS_zooA_long42_1g():
    return _to_300(_dopdS_zoo(42, "opd_dopdS_zooA_long"))


def _dopdS_zooG(seed, name):
    config = _dopdS_zoo(seed, name, SELFOPD_DONOR["lora_path"])
    config.train.gamma_cond = list(GCOND_LEVELS)
    config.train.gamma_fixed = {"geneval": ["selfopd"]}
    return _to_300(config)


def dopdS_zooG_s1_1g():
    return _dopdS_zooG(1, "opd_dopdS_zooG_s1")


def dopdS_zooG_s2_1g():
    return _dopdS_zooG(2, "opd_dopdS_zooG_s2")


E29_MATRIX = {**DOPDT_ZOO_MATRIX, "ocr": {"geneval": 0.0, "pickscore": 0.0, "selfopd": 1.0}}


FG_DONOR = {"name": "fg", "lora_path": os.path.join(MODELS, "SD3.5M-FlowGRPO-GenEval"), "guidance_scale": 4.5}
DOPDT_FG_MATRIX = {
    "geneval": {"ocr": 0.0, "pickscore": 0.0, "fg": 1.0},
    "ocr": {"geneval": 0.0, "pickscore": 0.0},
    "pickscore": {"geneval": 0.0, "ocr": 0.0},
}


def _dopdS_fg(seed, name):
    config = _with_matrix(_from_dopd_student(opd_gated(), name, seed), DOPDT_FG_MATRIX)
    config.train.extra_donors = [dict(FG_DONOR)]
    return _as_one_gpu(config)


def dopdS_fg_1g():
    return _dopdS_fg(42, "opd_dopdS_fg")


def dopdS_fg_s1_1g():
    return _dopdS_fg(1, "opd_dopdS_fg_s1")


def dopdS_fg_s2_1g():
    return _dopdS_fg(2, "opd_dopdS_fg_s2")


FGT_DONOR = {"name": "fgt", "lora_path": os.path.join(MODELS, "SD3.5M-FlowGRPO-Text"), "guidance_scale": 4.5}
FGP_DONOR = {"name": "fgp", "lora_path": os.path.join(MODELS, "SD3.5M-FlowGRPO-PickScore"), "guidance_scale": 4.5}
DREOPD_DONOR = {"name": "dreopd", "lora_path": os.path.join(ROOT, "runs/models/dreopd_peft010/lora"), "guidance_scale": 4.5}
FORWARD_ROWS = {
    "p_fgp05": ("pickscore", FGP_DONOR, 0.5, "accept"),
    "p_fgp1": ("pickscore", FGP_DONOR, 1.0, "reject"),
    "o_fgt1": ("ocr", FGT_DONOR, 1.0, "reject"),
    "g_dre1": ("geneval", DREOPD_DONOR, 1.0, "accept"),
    "o_dre05": ("ocr", DREOPD_DONOR, 0.5, "reject"),
    "p_dre1": ("pickscore", DREOPD_DONOR, 1.0, "reject"),
    "g_flow1": ("geneval", FLOWOPD_DONOR, 1.0, "accept"),
    "o_flow1": ("ocr", FLOWOPD_DONOR, 1.0, "accept"),
}


def _dopdS_fwd(row, seed):
    receiver, donor, gamma, _ = FORWARD_ROWS[row]
    matrix = {r: {k: 0.0 for k in ("geneval", "ocr", "pickscore") if k != r} for r in ("geneval", "ocr", "pickscore")}
    matrix[receiver][donor["name"]] = gamma
    name = f"opd_dopdS_fwd{row}" + ("" if seed == 42 else f"_s{seed}")
    config = _with_matrix(_from_dopd_student(opd_gated(), name, seed), matrix)
    config.train.extra_donors = [dict(donor)]
    return _as_one_gpu(config)


def _dopdS_mar(seed, lam=0.25):
    config = _from_dopd_student(opd_gated(), "opd_dopdS_mar025" + ("" if seed == 42 else f"_s{seed}"), seed)
    config.train.extra_donors = [dict(DEQA_DONOR)]
    config.train.gamma = 0.0
    config.train.own_weight = 1.0 / (1.0 + lam)
    config.train.gamma_by_donor = {"deqa": lam / (1.0 + lam)}
    return _as_one_gpu(config)


def dopdS_mar025_1g():
    return _dopdS_mar(42)


def dopdS_mar025_s1_1g():
    return _dopdS_mar(1)


for _row in FORWARD_ROWS:
    globals()[f"dopdS_fwd{_row}_1g"] = (lambda r: lambda: _dopdS_fwd(r, 42))(_row)
    globals()[f"dopdS_fwd{_row}_s1_1g"] = (lambda r: lambda: _dopdS_fwd(r, 1))(_row)


def _long(config):
    config.save_freq = 100
    return config


def dopdS_probe_long_1g():
    return _as_one_gpu(_long(_with_matrix(_from_dopd_student(opd_gated(), "opd_dopdS_probe_long", 42, 1000), DOPDT_PROBE_MATRIX)))


def dopdS_probe_long_s1_1g():
    return _as_one_gpu(_long(_with_matrix(_from_dopd_student(opd_gated(), "opd_dopdS_probe_long_s1", 1, 1000), DOPDT_PROBE_MATRIX)))


def dopdS_probe_long_s2_1g():
    return _as_one_gpu(_long(_with_matrix(_from_dopd_student(opd_gated(), "opd_dopdS_probe_long_s2", 2, 1000), DOPDT_PROBE_MATRIX)))


def dopdS_route_long_1g():
    return _as_one_gpu(_long(_from_dopd_student(opd_route(), "opd_dopdS_route_long", 42, 1000)))


def dopdS_route_long_s1_1g():
    return _as_one_gpu(_long(_from_dopd_student(opd_route(), "opd_dopdS_route_long_s1", 1, 1000)))


def dopdS_route_long_s2_1g():
    return _as_one_gpu(_long(_from_dopd_student(opd_route(), "opd_dopdS_route_long_s2", 2, 1000)))


def _to_300(config):
    config.num_epochs = 300
    return config


def dopdS_probe_long300_s1_1g():
    return _to_300(dopdS_probe_long_s1_1g())


def dopdS_probe_long300_s2_1g():
    return _to_300(dopdS_probe_long_s2_1g())


def dopdS_route_long300_s1_1g():
    return _to_300(dopdS_route_long_s1_1g())


def dopdS_route_long300_s2_1g():
    return _to_300(dopdS_route_long_s2_1g())


def gcond_strict3_1g():
    return _as_one_gpu(gcond_strict3_3g())


def gcond_strict3_s1_1g():
    return _as_one_gpu(gcond_strict3_3g(1, "opd_gcond_strict3_s1"))


def gcond_strict3_s2_1g():
    return _as_one_gpu(gcond_strict3_3g(2, "opd_gcond_strict3_s2"))


def _cont(config):
    config.num_epochs = 1000
    config.save_freq = 100
    return config


def dopdT_probe_cont_1g():
    return _cont(dopdT_probe_1g())


def dopdT_probe_cont_s1_1g():
    return _cont(dopdT_probe_s1_1g())


def dopdT_probe_cont_s2_1g():
    return _cont(dopdT_probe_s2_1g())


def dopdT_route_cont_1g():
    return _cont(dopdT_route_1g())


def dopdT_route_cont_s1_1g():
    return _cont(dopdT_route_s1_1g())


def dopdT_route_cont_s2_1g():
    return _cont(dopdT_route_s2_1g())


def dopdS_probe_ocrpick05_3g():
    matrix = {r: dict(row) for r, row in DOPDT_PROBE_MATRIX.items()}
    matrix["ocr"]["pickscore"] = 0.5
    return _with_matrix(_from_dopd_student(opd_gated(), "opd_dopdS_probe_ocrpick05"), matrix)


def _gated4(name, seed, matrix=None, deqa_weight=None):
    config = _three_gpu(opd_gated(), name, seed)
    config.train.extra_donors = [dict(DEQA_DONOR)]
    if matrix is not None:
        config.train.gamma_matrix = {r: dict(row) for r, row in matrix.items()}
    if deqa_weight is not None:
        config.train.gamma_by_donor = {"deqa": deqa_weight}
    return config


def gated_strict4_3g():
    return _gated4("opd_gated_strict4", 42, {r: {**row, "deqa": 1.0} for r, row in STRICT_MATRIX.items()})


def gated_strict4_s1_3g():
    return _gated4("opd_gated_strict4_s1", 1, {r: {**row, "deqa": 1.0} for r, row in STRICT_MATRIX.items()})


def gated_strict4_s2_3g():
    return _gated4("opd_gated_strict4_s2", 2, {r: {**row, "deqa": 1.0} for r, row in STRICT_MATRIX.items()})


STRICT4_MATRIX = {r: {**row, "deqa": 1.0} for r, row in STRICT_MATRIX.items()}


def gated_strict4_deqa05_3g():
    return _gated4("opd_gated_strict4_deqa05", 42, {r: {**row, "deqa": 0.5} for r, row in STRICT_MATRIX.items()})


def gated_strict4_lowt_3g():
    config = _gated4("opd_gated_strict4_lowt", 42, STRICT4_MATRIX)
    config.train.donor_sigma_max = 0.6
    return config


def _mar(name, seed, lam):
    config = _three_gpu(opd_gated(), name, seed)
    config.train.extra_donors = [dict(DEQA_DONOR)]
    config.train.gamma = 0.0
    config.train.own_weight = 1.0 / (1.0 + lam)
    config.train.gamma_by_donor = {"deqa": lam / (1.0 + lam)}
    return config


def mar002_3g():
    return _mar("opd_mar0.02", 42, 0.02)


def mar025_3g():
    return _mar("opd_mar0.25", 42, 0.25)


GCOND_LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]


def gcond_strict4_3g(seed=42, name="opd_gcond_strict4"):
    config = _gated4(name, seed, STRICT4_MATRIX)
    config.train.gamma_cond = list(GCOND_LEVELS)
    return config


def gcond_strict4_s1_3g():
    return gcond_strict4_3g(1, "opd_gcond_strict4_s1")


def gcond_strict4_s2_3g():
    return gcond_strict4_3g(2, "opd_gcond_strict4_s2")


def gcond_strict3_3g(seed=42, name="opd_gcond_strict3"):
    config = _three_gpu(opd_gated(), name, seed)
    config.train.gamma_matrix = {r: dict(row) for r, row in STRICT_MATRIX.items()}
    config.train.gamma_cond = list(GCOND_LEVELS)
    return config


def gcond_strict3_s1_3g():
    return gcond_strict3_3g(1, "opd_gcond_strict3_s1")


def _strict4_proj(name, seed, beta, patch):
    config = _gated4(name, seed, STRICT4_MATRIX)
    config.train.donor_proj_beta = beta
    config.train.donor_proj_patch = patch
    return config


def gated_strict4_proj1_3g():
    return _strict4_proj("opd_gated_strict4_proj1", 42, 1.0, 0)


def gated_strict4_proj05_3g():
    return _strict4_proj("opd_gated_strict4_proj05", 42, 0.5, 0)


def gated_strict4_projt1_3g():
    return _strict4_proj("opd_gated_strict4_projt1", 42, 1.0, 2)


def gated_strict4_projt1_s1_3g():
    return _strict4_proj("opd_gated_strict4_projt1_s1", 1, 1.0, 2)


def gated_strict4_projt1_s2_3g():
    return _strict4_proj("opd_gated_strict4_projt1_s2", 2, 1.0, 2)


def gated_strict4_proj1_s1_3g():
    return _strict4_proj("opd_gated_strict4_proj1_s1", 1, 1.0, 0)


def gated_strict4_proj1_s2_3g():
    return _strict4_proj("opd_gated_strict4_proj1_s2", 2, 1.0, 0)


PROJ_GE = {"geneval": {"pickscore": 1.0, "deqa": 1.0}}


def gated_strict4_projge_3g():
    return _strict4_proj("opd_gated_strict4_projge", 42, PROJ_GE, 0)


def gated_strict4_projge_s1_3g():
    return _strict4_proj("opd_gated_strict4_projge_s1", 1, PROJ_GE, 0)


def gated_strict4_projge_s2_3g():
    return _strict4_proj("opd_gated_strict4_projge_s2", 2, PROJ_GE, 0)


def gated_probe_single_3g():
    config = gated_probe_3g(42, "opd_gated_probe_single")
    config.train.query = "single"
    config.num_epochs = 1200
    config.save_freq = 300
    return config


def gated_probe_1g(seed=42, name="opd_gated_probe"):
    config = _one_gpu(opd_gated(), name, seed)
    config.train.gamma_by_donor = {"pickscore": 1.0, "ocr": 0.25, "geneval": 0.0}
    return config


def gated_probe_s1_1g():
    return gated_probe_1g(1, "opd_gated_probe_s1")


def gated_probe_s2_1g():
    return gated_probe_1g(2, "opd_gated_probe_s2")


DEQA_DONOR = {"name": "deqa", "lora_path": os.path.join(MODELS, "SD3.5M-FlowGRPO-Deqa-Mix"), "guidance_scale": 4.5}


def get_config(name):
    return globals()[name]()
