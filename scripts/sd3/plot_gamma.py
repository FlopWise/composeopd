"""γ trade-off of domain-gated additive composition (D2b): python scripts/sd3/plot_gamma.py runs/sd3/compose runs/sd3/figs"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a"]
INK2, GRID, SURF = "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "axes.titlesize": 10, "axes.labelsize": 9, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "legend.fontsize": 8, "lines.linewidth": 2})

ROUTE = {"geneval": "teacher_geneval", "ocr": "teacher_ocr", "pickscore": "teacher_pickscore"}
GAMMAS = [(0.0, None), (0.5, "gated_0.5"), (0.75, "gated_0.75"), (1.0, "additive")]  # None = route
IN_DOMAIN = [("geneval", "geneval_overall", "GenEval @ GenEval prompts"), ("ocr", "ocr", "OCR @ OCR prompts"),
             ("pickscore", "pickscore", "PickScore @ PickScore prompts")]


def main(root: str, out: str):
    t = {}
    for f in Path(root).glob("scores*.json"):
        if "smoke" not in f.name:
            t.update(json.loads(f.read_text()))
    get = lambda mode, s, m: t[f"{mode}|{s}"][m]  # noqa: E731
    mode_for = lambda name, s: ROUTE[s] if name is None else name  # noqa: E731
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    ax = axes[0]
    for i, (s, m, lab) in enumerate(IN_DOMAIN):
        base, exp = get("base", s, m), get(ROUTE[s], s, m)
        ys = [(get(mode_for(n, s), s, m) - base) / (exp - base) for _, n in GAMMAS]
        ax.plot([g for g, _ in GAMMAS], ys, color=SLOTS[i], marker="o", ms=5, label=lab)
    ax.axhline(1.0, color=INK2, lw=0.8)
    ax.set_title("In-domain gain kept vs own expert (1 = expert)", loc="left")
    ax.set_xlabel("γ (weight on out-of-domain expert deltas)")
    ax.legend(loc="lower left")
    for ax, (m, lab) in zip(axes[1:], [("pickscore", "PickScore"), ("imagereward", "ImageReward")]):
        for i, s in enumerate(["geneval", "ocr"]):
            ys = [get(mode_for(n, s), s, m) - get(ROUTE[s], s, m) for _, n in GAMMAS]
            ax.plot([g for g, _ in GAMMAS], ys, color=SLOTS[i], marker="o", ms=5, label=f"{s} prompts")
        ax.axhline(0.0, color=INK2, lw=0.8)
        ax.set_title(f"Cross-domain {lab} gain over routing", loc="left")
        ax.set_xlabel("γ")
        ax.legend(loc="upper left")
    fig.tight_layout()
    Path(out).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out) / "d2b_gamma_tradeoff.png", dpi=160)
    print("ok")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
