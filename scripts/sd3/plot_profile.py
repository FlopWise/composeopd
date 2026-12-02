"""Plot D1 delta profiles: python scripts/sd3/plot_profile.py runs/sd3/profile/profile.json runs/sd3/figs"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK2, GRID, SURF = "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update(
    {
        "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
        "axes.titlesize": 10, "axes.labelsize": 9, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2,
    }
)


def main(src: str, out: str):
    d = json.loads(Path(src).read_text())
    experts, sets = d["experts"], list(d["sets"])
    Path(out).mkdir(parents=True, exist_ok=True)
    rows = [("dv2", "E‖v_k − v_base‖² (per dim)"), ("traj2", "Δt²·E‖v_k − v_base‖²"), ("norm", "‖v_k‖ / ‖v_base‖")]
    fig, axes = plt.subplots(len(rows), len(sets), figsize=(4 * len(sets), 2.8 * len(rows)), sharex=True, squeeze=False)
    for c, s in enumerate(sets):
        sig = np.array(d["sets"][s]["sigma"])
        for r, (key, lab) in enumerate(rows):
            ax = axes[r, c]
            for i, k in enumerate(experts):
                ax.plot(sig, d["sets"][s][f"{key}/{k}"], color=SLOTS[i], marker="o", ms=3, label=k)
            if r == 0:
                ax.set_title(f"prompts: {s}", loc="left")
            if c == 0:
                ax.set_ylabel(lab)
            if r == len(rows) - 1:
                ax.set_xlabel("σ = t (1 = pure noise)")
    axes[0, 0].invert_xaxis()
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, [f"expert: {x}" for x in l], loc="lower center", ncol=len(experts))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(Path(out) / "sd3_delta_profile.png", dpi=150)
    plt.close(fig)

    pairs = [k[4:] for k in d["sets"][sets[0]] if k.startswith("cos/")]
    fig, axes = plt.subplots(1, len(sets), figsize=(4 * len(sets), 2.8), sharey=True, squeeze=False)
    for c, s in enumerate(sets):
        ax = axes[0, c]
        sig = np.array(d["sets"][s]["sigma"])
        for i, p in enumerate(pairs):
            ax.plot(sig, d["sets"][s][f"cos/{p}"], color=SLOTS[i], marker="o", ms=3, label=p.replace("|", " vs "))
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"cos(Δ_k, Δ_l), prompts: {s}", loc="left")
        ax.set_xlabel("σ = t (1 = pure noise)")
    axes[0, 0].invert_xaxis()
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(pairs))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(Path(out) / "sd3_delta_cos.png", dpi=150)
    plt.close(fig)

    lines = ["| prompt set | expert | argmax_t dv2 | argmax_t traj2 | dv2 at t≈1 | dv2 at last step | mean ‖v_k‖/‖v_base‖ |", "|---|---|---|---|---|---|---|"]
    for s in sets:
        sig = np.array(d["sets"][s]["sigma"])
        for k in experts:
            dv2 = np.array(d["sets"][s][f"dv2/{k}"])
            tr2 = np.array(d["sets"][s][f"traj2/{k}"])
            nr = np.mean(d["sets"][s][f"norm/{k}"])
            lines.append(f"| {s} | {k} | {sig[dv2.argmax()]:.3f} | {sig[tr2.argmax()]:.3f} | {dv2[0]:.4f} | {dv2[-1]:.4f} | {nr:.3f} |")
    (Path(out) / "sd3_delta_table.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "runs/sd3/figs")
