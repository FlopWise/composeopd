"""Select a per-(receiver domain, donor expert) gamma from the inference-time probe (scripts/sd3/run_gamma_probe.sh).

For every receiver prompt set (128 held-out training prompts of a domain) and donor expert k, the probe modes
`probe:<k>:<gamma>` (own expert + gamma * Δ_k) are compared with `route` (own expert, gamma = 0) on the same prompts
and initial noise. Do-no-harm rule: the selected gamma is the largest grid value at which none of the checks
(the domain's own reward, HPSv2, UnifiedReward) is significantly worse than gamma = 0 (paired 95% bootstrap CI).
The modes `diag:<a>` (own expert x (1 + a)) get the same rule; their second selected value also asks for a
positive point estimate of the own reward, since extrapolating has no other purpose.
  python scripts/sd3/select_gamma.py --root runs/sd3/probe --out runs/sd3/probe/gamma_selection.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_d2 import paired_ci  # noqa: E402

OWN = {"geneval": "geneval", "ocr": "ocr", "pickscore": "pickscore"}
CHECKS = ["own", "hpsv2", "unifiedreward"]
REPORT = ["own", "hpsv2", "unifiedreward", "pickscore", "imagereward", "deqa"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/sd3/probe")
    ap.add_argument("--out", default=None)
    ap.add_argument("--alpha", type=float, default=0.05, help="CI level 1 - alpha; 0.10 = stricter do-no-harm (one-sided 5%%)")
    ap.add_argument("--max_idx", type=int, default=None, help="only prompts with idx < max_idx (e.g. the first 128 of ocr_train512)")
    ap.add_argument("--baseline", default="route", help="mode the others are compared with (e.g. a row without one donor)")
    a = ap.parse_args()
    root = Path(a.root)
    rows = {}
    for f in sorted(root.glob("scores*_per_image.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if a.max_idx is not None and r["idx"] >= a.max_idx:
                continue
            rows.setdefault((r["mode"], r["set"], r["idx"]), {}).update(r)
    sets = sorted({k[1] for k in rows})
    lines, selected, diagonal = [], {}, {}
    for st in sets:
        dom = st.split("_")[0]
        own = OWN[dom]
        tags = None
        if own == "geneval":
            tags = {json.loads(l)["idx"]: json.loads(l)["tag"] for l in (root / "route" / st / "prompts.jsonl").read_text().splitlines()}

        def series(mode, metric):
            m = own if metric == "own" else metric
            return {k[2]: v[m] for k, v in rows.items() if k[0] == mode and k[1] == st and m in v}

        modes = sorted({k[0] for k in rows if k[1] == st and k[0].startswith(("probe_", "gated", "mix_", "diag_", "teacher_"))})
        base = "own expert (gamma = 0)" if a.baseline == "route" else f"`{a.baseline}`"
        lines += [f"## Receiver `{st}` (own reward: {own}); difference vs {base}, {100 * (1 - a.alpha):.0f}% CI; bold = significant", ""]
        report = [m for m in REPORT if m == "own" or any(m in v for k, v in rows.items() if k[1] == st)]
        lines.append("| mode | " + " | ".join(report) + " | harm |")
        lines.append("|---" * (len(report) + 2) + "|")
        harm, own_gain = {}, {}
        for mode in modes:
            cells, hurt = [], False
            for metric in report:
                x, r = series(mode, metric), series(a.baseline, metric)
                idx = sorted(set(x) & set(r))
                if not idx:
                    cells.append("—")
                    continue
                t = [tags[i] for i in idx] if (metric == "own" and tags) else None
                d, lo, hi = paired_ci([x[i] for i in idx], [r[i] for i in idx], t, n_boot=2000, alpha=a.alpha)
                s = f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                cells.append(f"**{s}**" if lo > 0 or hi < 0 else s)
                hurt |= metric in CHECKS and hi < 0
                if metric == "own":
                    own_gain[mode] = d
            harm[mode] = hurt
            lines.append(f"| {mode} | " + " | ".join(cells) + f" | {'yes' if hurt else 'no'} |")
        for donor in sorted({m.split("_")[1] for m in modes if m.startswith("probe_")}):
            grid = sorted((float(m.rsplit("_", 1)[1]), m) for m in modes if re.fullmatch(rf"probe_{donor}_[0-9.]+", m))
            g_sel = 0.0
            for g, m in grid:  # largest gamma such that it and every smaller grid value do no harm
                if harm[m]:
                    break
                g_sel = g
            selected[(dom, donor)] = g_sel
        grid = sorted((float(m.split("_")[1]), m) for m in modes if re.fullmatch(r"diag_[0-9.]+", m))
        if grid:
            d_sel = 0.0
            for g, m in grid:
                if harm[m]:
                    break
                d_sel = g
            diagonal[dom] = d_sel, max((g for g, m in grid if g <= d_sel and own_gain.get(m, 0.0) > 0), default=0.0)
        lines.append("")
    donors = sorted({d for _, d in selected})
    if donors:
        lines += ["## Selected gamma (receiver <- donor)", "", "| receiver | " + " | ".join(donors) + " |", "|---" * (len(donors) + 1) + "|"]
        for dom in sorted(OWN):
            lines.append(f"| {dom} | " + " | ".join("—" if d == dom else (f"{selected[(dom, d)]:g}" if (dom, d) in selected else "?") for d in donors) + " |")
    if diagonal:
        lines += ["", "## Selected diagonal alpha", "", "| receiver | no harm (contiguous) | and own reward up (point estimate) |", "|---|---|---|"]
        lines += [f"| {dom} | {diagonal[dom][0]:g} | {diagonal[dom][1]:g} |" for dom in sorted(diagonal)]
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
