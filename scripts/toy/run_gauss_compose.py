"""Step 0 of the composition study (CPU only): additive velocity-delta targets vs the exact multi-reward composition.

Experts are reward tilts of the base, p_k ∝ p_b exp(r_k); the exact target is p* ∝ p_b exp(Σ γ_k r_k)
(src/composeopd/toy/gauss_compose.py). Three parts:
  A  time profile of the additive target's excess precision (numeric vs the second-order formula)
  B  diagonal Gaussians (exact mean / covariance propagation): additive vs exact vs sigma gating vs MAR vs projection
  C  a multimodal base (8-mode ring, particles): the same rules, plus mode entropy and pairwise distance

  python scripts/toy/run_gauss_compose.py      # writes runs/toy/toy_gauss_compose.{md,png}
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from composeopd.toy.gauss_compose import (
    Gauss,
    Mixture,
    additive,
    compose,
    composed_velocity,
    diag_gauss,
    excess_precision,
    excess_precision_theory,
    expected_reward,
    kl,
    mix,
    mixture_tilt,
    sample_moments,
    sample_particles,
    sd3_sigmas,
    sigma_gate,
)

SCALES = (4.0, 1.0, 0.25)  # base variance per direction: coarse, mid, fine
EXACT_GAMMAS = (0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def fmt(x, nd=3, sign=False):
    return "—" if x is None else (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}")


def frontier_gap(points, exact):
    """Donor / own gain minus the exact-composition frontier at the same diversity (None outside its range)."""
    ex = sorted(exact, key=lambda p: p["div"])
    xs = [p["div"] for p in ex]
    for p in points:
        if xs[0] <= p["div"] <= xs[-1]:
            p["gap_d"] = p["donor"] - float(np.interp(p["div"], xs, [q["donor"] for q in ex]))
            p["gap_o"] = p["own"] - float(np.interp(p["div"], xs, [q["own"] for q in ex]))
        else:
            p["gap_d"] = p["gap_o"] = None


# ---------------------------------------------------------------- A: time profile
def part_a():
    var = np.array(SCALES)
    ts = np.linspace(0.005, 0.995, 397)
    rows, curves = [], {}
    for tag, ko, kd in (("weak", 0.05, 0.05), ("strong", 1.5, 0.7)):
        base = diag_gauss(0.0, var)
        own, donor = diag_gauss(0.0, var / (1 + ko)), diag_gauss(0.0, var / (1 + kd))
        tgt = compose(base, [own, donor], [1.0, 1.0])
        num = np.stack([excess_precision(base, [(1.0, own), (1.0, donor), (-1.0, base)], tgt, t) for t in ts])
        th = np.stack([excess_precision_theory(var, [ko, kd], [1.0, 1.0], t) for t in ts])
        curves[tag] = (ts, num, th)
        for i, v in enumerate(var):
            rows.append((tag, v, ts[num[:, i].argmax()], np.sqrt(v) / (1 + np.sqrt(v)), num[:, i].max(), th[:, i].max()))
    lines = ["| tilts | base var v | peak t (numeric) | b/a = √v | peak excess (numeric) | 2nd-order formula |", "|---|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]:g} | {r[2]:.2f} | {r[3]:.2f} | {r[4]:.4f} | {r[5]:.4f} |" for r in rows]
    return lines, curves


# ---------------------------------------------------------------- B: diagonal Gaussians
def gauss_scenario(ko, kd, so, sd):
    """Per scale: a direction both experts tilt, a donor-only one and an own-only one."""
    rows = []
    for v in SCALES:
        rows += [(v, ko, kd, so, sd), (v, 0.0, kd, 0.0, sd), (v, ko, 0.0, so, 0.0)]
    r = np.array(rows)
    v = r[:, 0]
    return (diag_gauss(0.0, v), diag_gauss(r[:, 3] * np.sqrt(v), v / (1 + r[:, 1])),
            diag_gauss(r[:, 4] * np.sqrt(v), v / (1 + r[:, 2])))


def part_b(seed):
    rng = np.random.default_rng(seed)
    out, fig = [], {}
    scen = {"agree": (1.5, 0.7, 0.5, 0.5), "conflict": (1.5, 0.7, 0.5, -0.5), "weak": (0.3, 0.3, 0.5, 0.5),
            "strong donor": (0.7, 1.5, 0.5, 0.5)}
    for name, p in scen.items():
        base, own, donor = gauss_scenario(*p)
        d = base.dim
        lr = np.log(np.diag(own.cov))
        g0 = {k: expected_reward(base.mu, base.cov, base, e) for k, e in (("d", donor), ("o", own))}
        g1 = {k: expected_reward(e.mu, e.cov, base, e) - g0[k] for k, e in (("d", donor), ("o", own))}

        def ev(tag, m, c, target=None):
            return {"rule": tag, "div": float(np.mean(np.log(np.diag(c)) - lr)),
                    "donor": (expected_reward(m, c, base, donor) - g0["d"]) / g1["d"],
                    "own": (expected_reward(m, c, base, own) - g0["o"]) / g1["o"],
                    "kl": kl(m, c, target) if target is not None else None}

        exact = [ev(f"exact γ={g}", t.mu, t.cov) for g in EXACT_GAMMAS for t in [compose(base, [own, donor], [1.0, g])]]
        pts = []
        for g in (0.25, 0.5, 1.0):
            pts.append(ev(f"additive γ={g}", *sample_moments(additive(base, own, [donor], [g]), d), compose(base, [own, donor], [1.0, g])))
        t1 = compose(base, [own, donor], [1.0, 1.0])
        for s in (0.6, 0.8):
            pts.append(ev(f"additive γ=1, σ≤{s}", *sample_moments(additive(base, own, [donor], [1.0], sigma_gate(s)), d), t1))
        pts.append(ev("MAR λ=1", *sample_moments(mix([(0.5, own), (0.5, donor)]), d), t1))
        pts.append(ev("additive γ=1, Euler 40", *sample_moments(additive(base, own, [donor], [1.0]), d, sigmas=sd3_sigmas(40)), t1))
        pts.append(ev("exact γ=1, Euler 40", *sample_moments(mix([(1.0, t1)]), d, sigmas=sd3_sigmas(40)), t1))
        x1 = rng.normal(size=(20000, d))
        vel = lambda g: (lambda x, t: x @ g.field(t)[0].T + g.field(t)[1])
        for beta in (0.5, 1.0):
            for g in (0.5, 1.0):
                x = sample_particles(composed_velocity(vel(base), vel(own), [vel(donor)], [g], beta=beta), x1, 150)
                pts.append(ev(f"projection β={beta} γ={g}", x.mean(0), np.cov(x.T)))
        frontier_gap(pts, exact)
        out += [f"\n**{name}**（κ_own={p[0]}, κ_donor={p[1]}, 均值偏移 own {p[2]:+} / donor {p[3]:+} 个基座标准差）\n",
                "| 规则 | Δlog var vs route | donor 收益 | own 收益 | KL(·‖p*_γ) | 与精确前沿之差：donor / own |", "|---|---|---|---|---|---|"]
        out += [f"| {q['rule']} | {fmt(q['div'], sign=True)} | {fmt(q['donor'])} | {fmt(q['own'])} | {fmt(q['kl'])} | — |"
                for q in exact if q["rule"] in ("exact γ=0.25", "exact γ=0.5", "exact γ=1.0")]
        out += [f"| {q['rule']} | {fmt(q['div'], sign=True)} | {fmt(q['donor'])} | {fmt(q['own'])} | {fmt(q['kl'])} | "
                f"{fmt(q['gap_d'], sign=True)} / {fmt(q['gap_o'], sign=True)} |" for q in pts]
        fig[name] = (exact, pts)
    return out, fig


# ---------------------------------------------------------------- C: multimodal ring
def part_c(seed):
    rng = np.random.default_rng(seed)
    n_modes = 8
    ang = 2 * np.pi * np.arange(n_modes) / n_modes
    centers = 3 * np.stack([np.cos(ang), np.sin(ang)], 1)
    base = Mixture(np.ones(n_modes) / n_modes, tuple(Gauss(c, 0.16 * np.eye(2)) for c in centers))

    def qtilt(c, a):  # r(x) = −½ a |x − c|²
        return a * np.asarray(c, float), a * np.eye(2)

    def rew(x, ta):
        eta, a = ta
        return x @ eta - 0.5 * np.einsum("nd,de,ne->n", x, a, x)

    def mode_entropy(x):
        p = np.bincount(((x[:, None] - centers[None]) ** 2).sum(-1).argmin(1), minlength=n_modes) / len(x)
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    def pdist(x, n=1500):
        y = x[:n]
        return float(np.sqrt(((y[:, None] - y[None]) ** 2).sum(-1)).mean())

    x1 = rng.normal(size=(3000, 2))
    out, fig = [], {}
    scen = {"agree": ((3, 0), 0.25, (2.1, 2.1), 0.25), "agree strong": ((3, 0), 0.6, (2.1, 2.1), 0.6),
            "conflict": ((3, 0), 0.25, (-3, 0), 0.25)}
    for name, (co, ao, cd, ad) in scen.items():
        to, td = qtilt(co, ao), qtilt(cd, ad)
        own, donor = mixture_tilt(base, [to], [1.0]), mixture_tilt(base, [td], [1.0])
        bs, os_, ds = base.sample(100000, rng), own.sample(100000, rng), donor.sample(100000, rng)

        def ev(tag, vel):
            x = sample_particles(vel, x1, 150)
            gd = (rew(x, td).mean() - rew(bs, td).mean()) / (rew(ds, td).mean() - rew(bs, td).mean())
            go = (rew(x, to).mean() - rew(bs, to).mean()) / (rew(os_, to).mean() - rew(bs, to).mean())
            return {"rule": tag, "div": pdist(x), "H": mode_entropy(x), "donor": float(gd), "own": float(go)}

        exact = [ev(f"exact γ={g}", mixture_tilt(base, [to, td], [1.0, g]).velocity) for g in EXACT_GAMMAS]
        pts = [ev("route", own.velocity)]
        cv = lambda g, **kw: composed_velocity(base.velocity, own.velocity, [donor.velocity], [g], **kw)
        pts += [ev(f"additive γ={g}", cv(g)) for g in (0.125, 0.25, 0.5, 1.0)]
        pts += [ev(f"additive γ=1, σ≤{s}", cv(1.0, gate=sigma_gate(s))) for s in (0.6, 0.8)]
        soft = lambda t: 0.25 + 0.75 / (1 + np.exp((t - 0.7) / 0.05))
        pts.append(ev("additive γ=1.5, 平滑 γ(t)", cv(1.5, gate=soft)))
        pts.append(ev("MAR λ=1", lambda x, t: 0.5 * own.velocity(x, t) + 0.5 * donor.velocity(x, t)))
        pts += [ev(f"projection β={b} γ={g}", cv(g, beta=b)) for b in (0.5, 1.0) for g in (0.25, 0.5, 1.0)]
        frontier_gap(pts, exact)
        out += [f"\n**{name}**（own 中心 {co}、强度 {ao}；donor 中心 {cd}、强度 {ad}；8 模式环，模式标准差 0.4）\n",
                "| 规则 | 模式熵 | 平均成对距离 | donor 收益 | own 收益 | 与精确前沿之差：donor / own |", "|---|---|---|---|---|---|"]
        out += [f"| {q['rule']} | {q['H']:.3f} | {q['div']:.3f} | {q['donor']:.3f} | {q['own']:.3f} | — |"
                for q in exact if q["rule"] in ("exact γ=0.25", "exact γ=0.5", "exact γ=1.0")]
        out += [f"| {q['rule']} | {q['H']:.3f} | {q['div']:.3f} | {q['donor']:.3f} | {q['own']:.3f} | "
                f"{fmt(q['gap_d'], sign=True)} / {fmt(q['gap_o'], sign=True)} |" for q in pts]
        fig[name] = (exact, pts)
    return out, fig


def plot(curves, fig_b, fig_c, path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ts, num, th = curves["weak"]
    for i, v in enumerate(SCALES):
        axes[0].plot(ts, num[:, i] / num[:, i].max(), label=f"v={v:g} numeric")
        axes[0].plot(ts, th[:, i] / th[:, i].max(), "k:", lw=1)
    axes[0].set(xlabel="t (= SD3 sigma)", ylabel="excess precision (normalized)", title="A: when the additive target over-sharpens\n(dotted: second-order formula)")
    axes[0].legend(fontsize=8)
    for ax, (panel, name, (exact, pts), xl) in zip(axes[1:], [("B", "agree (Gaussian)", fig_b["agree"], "Δ log var vs route"),
                                                                ("C", "agree strong (8-mode ring)", fig_c["agree strong"], "mean pairwise distance")]):
        ex = sorted(exact, key=lambda p: p["div"])
        ax.plot([p["div"] for p in ex], [p["donor"] for p in ex], "k-o", ms=3, label="exact composition (γ sweep)")
        for prefix, style, lab in (("additive γ", "C0-s", "additive (γ sweep)"), ("projection β=0.5", "C2-^", "projection β=0.5"),
                                   ("projection β=1.0", "C3-v", "projection β=1")):
            sel = [p for p in pts if p["rule"].startswith(prefix) and "σ" not in p["rule"] and "Euler" not in p["rule"] and "平滑" not in p["rule"]]
            ax.plot([p["div"] for p in sel], [p["donor"] for p in sel], style, ms=5, label=lab)
        sel = [p for p in pts if "σ≤" in p["rule"]]
        ax.plot([p["div"] for p in sel], [p["donor"] for p in sel], "C1D", ms=6, ls="none", label="additive γ=1, σ gating")
        ax.set(xlabel=xl + " (→ more diverse)", ylabel="donor reward gain", title=f"{panel}: {name}")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=130)


PAPER_COLORS = {"exact": "black", "additive": "#3B6FD4", "proj05": "#2E8B57", "proj1": "#C0392B", "sigma": "#E07B00"}


def plot_paper(curves, fig_b, fig_c, path):
    """The three panels at the paper's column width (vector PDF, 6-7 pt serif text, one shared legend for B and C)."""
    import matplotlib as mpl

    mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5, "legend.fontsize": 5.8,
                         "xtick.labelsize": 5.8, "ytick.labelsize": 5.8, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                         "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2, "lines.linewidth": 1.0,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(3.3, 1.32))
    ts, num, th = curves["weak"]
    for i, (v, c) in enumerate(zip(SCALES, ["#08306B", "#2171B5", "#6BAED6"])):
        y = num[:, i] / num[:, i].max()
        axes[0].plot(ts, y, color=c)
        axes[0].plot(ts, th[:, i] / th[:, i].max(), color="k", ls=":", lw=0.7)
        tp = ts[int(np.argmax(y))]  # direct labels, staggered so that neighbours do not collide
        dx, ha, yy = {0: (0.02, "left", 1.04), 1: (0.0, "center", 1.22), 2: (0.0, "center", 1.04)}[int(np.argsort(np.argsort([-s for s in SCALES]))[i])]
        axes[0].text(tp + dx, yy, f"$v\\!=\\!{v:g}$", ha=ha, va="bottom", fontsize=5.6, color=c)
    axes[0].set(xlabel="noise level $t$", ylabel="excess precision", yticks=[0, 0.5, 1], ylim=(0, 1.4))
    axes[0].set_title("(a) error vs. noise", pad=2)
    handles = None
    for ax, (panel, (exact, pts), xl) in zip(axes[1:], [("(b) Gaussian tilts", fig_b["agree"], "diversity"),
                                                         ("(c) 8-mode ring", fig_c["agree strong"], "diversity")]):
        ex = sorted(exact, key=lambda p: p["div"])
        ax.plot([p["div"] for p in ex], [p["donor"] for p in ex], "-o", color=PAPER_COLORS["exact"], ms=2, label="exact")
        for prefix, key, mk, lab in (("additive γ", "additive", "s", "additive"), ("projection β=0.5", "proj05", "^", "projection 0.5"),
                                     ("projection β=1.0", "proj1", "v", "projection 1")):
            sel = [p for p in pts if p["rule"].startswith(prefix) and "σ" not in p["rule"] and "Euler" not in p["rule"] and "平滑" not in p["rule"]]
            ax.plot([p["div"] for p in sel], [p["donor"] for p in sel], "-" + mk, color=PAPER_COLORS[key], ms=2.5, label=lab)
        sel = [p for p in pts if "σ≤" in p["rule"]]
        ax.plot([p["div"] for p in sel], [p["donor"] for p in sel], "D", color=PAPER_COLORS["sigma"], ms=2.8, ls="none", label="noise-gated")
        ax.set(xlabel=xl + r" $\rightarrow$", ylabel="donor gain")
        ax.set_title(panel, pad=2)
        handles = ax.get_legend_handles_labels()
    fig.legend(*handles, loc="lower center", ncol=5, frameon=False, handlelength=1.2, columnspacing=0.8, borderaxespad=0.0,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(pad=0.2, w_pad=0.6, rect=(0, 0.09, 1, 1))
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/toy/toy_gauss_compose")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    a_lines, curves = part_a()
    b_lines, fig_b = part_b(args.seed)
    c_lines, fig_c = part_c(args.seed)
    md = ["# 加性组合目标 vs 精确多奖励组合（高斯 / 混合高斯玩具，CPU）", "",
          "由 `scripts/toy/run_gauss_compose.py` 生成。专家 = 基座的奖励倾斜 p_k ∝ p_b exp(r_k)；精确目标 p*_γ ∝ p_b exp(r_own + γ r_donor)。"
          "收益按“该专家自身相对基座的收益”归一化（1 = 与该专家相同）。“与精确前沿之差”：在相同多样性下，与精确组合 γ 扫描曲线（插值）的 donor / own 收益之差；超出其范围记 —。", "",
          "## A. 过度锐化出现在哪个噪声段（γ=1）", "", *a_lines, "",
          "## B. 对角高斯（均值 / 协方差精确传播；投影规则用 20000 个粒子）",
          "每个尺度（v = 4 / 1 / 0.25）各有三个方向：两个专家都倾斜、只有 donor 倾斜、只有 own 倾斜。多样性 = 各方向 log 方差相对 route 的平均变化。", *b_lines, "",
          "## C. 多模态基座（8 模式环，3000 个粒子，RK4 150 步）",
          "多样性 = 平均成对距离（与 DINOv2 距离同类）；模式熵 = 按最近模式中心统计的占比熵。", *c_lines, ""]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".md").write_text("\n".join(md))
    plot(curves, fig_b, fig_c, args.out + ".png")
    plot_paper(curves, fig_b, fig_c, args.out + "_paper.pdf")
    print(f"wrote {args.out}.md / .png / _paper.pdf")


if __name__ == "__main__":
    main()
