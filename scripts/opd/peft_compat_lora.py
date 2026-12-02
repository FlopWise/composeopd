"""Make a LoRA dir written by a newer PEFT loadable by .venv-opd's peft 0.10: copy adapter_config.json without the keys
LoraConfig 0.10 does not know (refusing if any of them is set to a non-default value) and symlink the weights.
  .venv-opd/bin/python scripts/opd/peft_compat_lora.py <src lora dir> <dst lora dir>
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

from peft import LoraConfig

# values that mean "feature off" in newer PEFT releases
OFF = (None, False, {}, [], "", "default")


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = json.loads((src / "adapter_config.json").read_text())
    known = {f.name for f in dataclasses.fields(LoraConfig)} | {"peft_type", "base_model_name_or_path", "revision", "task_type"}
    dropped = {k: v for k, v in cfg.items() if k not in known}
    active = {k: v for k, v in dropped.items() if v not in OFF}
    if not cfg.get("use_qalora"):  # a group size is only read when QA-LoRA is on
        active.pop("qalora_group_size", None)
    if active:
        raise SystemExit(f"{src}: unknown keys with non-default values {active}")
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "adapter_config.json").write_text(json.dumps({k: v for k, v in cfg.items() if k in known}, indent=2))
    for f in src.glob("*.safetensors"):
        link = dst / f.name
        if not link.exists():
            link.symlink_to(f.resolve())
    print(f"{src} -> {dst}; dropped {sorted(dropped)}")


if __name__ == "__main__":
    main()
