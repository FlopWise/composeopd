"""Quality-diversity frontier of overlap-aware composition vs plain gamma.

For every receiver prompt set (128 held-out training prompts, runs/sd3/probe) and donor expert k, the reference family
is the gamma probe: route (gamma = 0) and probe_<k>_<gamma>. The candidates are proj_<k>_<gamma>_<beta> and
projt_<k>_<gamma>_<beta> (scripts/sd3/compose_sample.py). Diversity comes from runs/sd3/probe_div (32 of the same
prompts x 4 initial noises, scripts/sd3/diversity.py). Reported per mode: difference vs route (paired 95% bootstrap CI)
of the receiver's own reward, the donor's reward, HPSv2, UnifiedReward and LPIPS / DINOv2 diversity; then, for each
candidate, its gap to the gamma-probe frontier at equal LPIPS (linear interpolation over gamma, point estimate; — when
outside the probe's range) and a paired comparison with the probe at the same gamma.
  python scripts/sd3/proj_frontier.py --root runs/sd3/probe --div_root runs/sd3/probe_div --out runs/sd3/probe/proj_frontier.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_d2 import paired_ci  # noqa: E402

OWN = {"geneval": "geneval", "ocr": "ocr", "pickscore": "pickscore"}
DONOR_REWARD = {"pickscore": "pickscore", "deqa": "deqa", "ocr": "ocr", "geneval": "geneval"}
CAND = re.compile(r"^(proj|projt)_(\w+?)_([\d.]+)_([\d.]+)$")
PROBE = re.compile(r"^probe_(\w+?)_([\d.]+)$")


def fmt(d, lo, hi, nd=3):
    s = f"{d:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"
    return f"**{s}**" if lo > 0 or hi < 0 else s


def overlap_section(root, modes, sets):
    """Overlap of the donor delta with the own delta along the sampling path (proj_stats.jsonl written by compose_sample):
    mean cosine, share of samples whose projection coefficient is > 0 (where proj acts), mean share of agreeing 2x2 tokens
    (where projt acts), by SD3 timestep band."""
    bands = [("t > 700", 700, 1001), ("300–700", 300, 700), ("t < 300", -1, 300)]
    out = ["## Overlap of donor and own deltas along the path (proj_stats.jsonl)", "",
           "cos = cosine of the two deltas; coef>0 = share of samples where the whole-sample projection acts; agree tok = mean share "
           "of 2x2 tokens where they agree. Timesteps are SD3's (1000 x sigma).", "",
           "| mode | set | " + " | ".join(f"{b[0]}: cos / coef>0 / agree tok" for b in bands) + " |", "|---" * (len(bands) + 2) + "|"]
    for m in modes:
        if not CAND.match(m):  # stats are taken along each mode's own sampling path
            continue
        for st in sets:
            f = root / m / st / "proj_stats.jsonl"
            if not f.exists():
                continue
            recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
            cells = []
            for _, lo, hi in bands:
                r = [x for x in recs if lo < x["t"] <= hi]
                if not r:
                    cells.append("—")
                    continue
                cos = np.concatenate([x["cos"] for x in r])
                coef = np.concatenate([x["coef"] for x in r])
                tok = np.concatenate([x["agree_tok"] for x in r])
                cells.append(f"{cos.mean():+.3f} / {(coef > 0).mean():.2f} / {tok.mean():.2f}")
            out.append(f"| {m} | {st} | " + " | ".join(cells) + " |")
    return out + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/sd3/probe")
    ap.add_argument("--div_root", default="runs/sd3/probe_div")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    rows = {}
    for f in sorted(root.glob("scores*_per_image.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            rows.setdefault((r["mode"], r["set"], r["idx"]), {}).update(r)
    div_file = Path(a.div_root) / "diversity.json"
    div = json.loads(div_file.read_text()) if div_file.exists() else {}

    def series(mode, st, metric):
        return {k[2]: v[metric] for k, v in rows.items() if k[0] == mode and k[1] == st and metric in v}

    def dseries(mode, st, metric):
        pp = div.get(mode, {}).get(st, {}).get("per_prompt")
        return dict(zip(pp["idx"], pp[metric])) if pp else {}

    def diff(x, r, tags=None):
        idx = sorted(set(x) & set(r))
        if not idx:
            return None
        t = [tags[i] for i in idx] if tags else None
        return paired_ci([x[i] for i in idx], [r[i] for i in idx], t)

    modes = sorted({k[0] for k in rows})
    sets = sorted({k[1] for k in rows})
    lines = ["# Overlap-aware composition vs gamma probe (inference, SD3.5-M)", "",
             "Differences vs route (own expert, gamma = 0) with paired 95% bootstrap CIs; bold = CI excludes 0. "
             "Rewards on 128 held-out prompts per receiver; LPIPS / DINOv2 diversity on 32 of them x 4 noises (higher = more diverse). "
             "proj = projection over the whole sample, projt = per 2x2 latent token; mode names end in _<gamma>_<beta>.", ""]
    for donor in sorted({m.group(2) for m in map(CAND.match, modes) if m}):
        dr = DONOR_REWARD[donor]
        for st in sets:
            own = OWN[st.split("_")[0]]
            if own == donor:
                continue
            tags = None
            if own == "geneval":
                pf = root / "route" / st / "prompts.jsonl"
                tags = {json.loads(l)["idx"]: json.loads(l)["tag"] for l in pf.read_text().splitlines()} if pf.exists() else None
            metrics = [("own", own), ("donor", dr), ("hpsv2", "hpsv2"), ("UR", "unifiedreward")]
            fam = [("route", 0.0)] + sorted(((m, float(PROBE.match(m).group(2))) for m in modes
                                             if PROBE.match(m) and PROBE.match(m).group(1) == donor), key=lambda p: p[1])
            cands = [m for m in modes if CAND.match(m) and CAND.match(m).group(2) == donor]
            if not cands:
                continue
            res = {}
            for m in [f[0] for f in fam] + cands:
                cell = {}
                for name, key in metrics:
                    cell[name] = diff(series(m, st, key), series("route", st, key), tags if key == "geneval" else None)
                for key in ("lpips", "dino"):
                    cell[key] = diff(dseries(m, st, key), dseries("route", st, key))
                res[m] = cell
            cols = ["own (" + own + ")", "donor (" + dr + ")", "HPSv2", "UR", "LPIPS", "DINOv2"]
            lines += [f"## Receiver `{st}`, donor `{donor}`", "", "| mode | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
            for m in [f[0] for f in fam if f[0] != "route"] + cands:
                c = res[m]
                lines.append(f"| {m} | " + " | ".join("—" if c[k] is None else fmt(*c[k], nd=4 if k in ("hpsv2", "lpips", "dino") else 3)
                                                      for k in ("own", "donor", "hpsv2", "UR", "lpips", "dino")) + " |")
            # frontier gap at equal LPIPS, interpolating the probe family over gamma
            pts = [(res[m]["lpips"][0] if res[m]["lpips"] else (0.0 if m == "route" else None), m) for m, _ in fam]
            pts = sorted((x, m) for x, m in pts if x is not None)
            lines += ["", "Gap to the gamma-probe frontier at equal LPIPS (point estimates; — = outside the probe's LPIPS range), "
                      "and the candidate minus probe at the same gamma (paired CI):", "",
                      "| mode | Δown @ equal LPIPS | Δdonor @ equal LPIPS | ΔHPSv2 @ equal LPIPS | vs probe same γ: own / donor / LPIPS |", "|---|---|---|---|---|"]
            xs = [p[0] for p in pts]
            for m in cands:
                c = res[m]
                gaps = []
                for k in ("own", "donor", "hpsv2"):
                    ys = [0.0 if pm == "route" else (res[pm][k][0] if res[pm][k] else np.nan) for _, pm in pts]
                    ok = c["lpips"] is not None and c[k] is not None and len(xs) > 1 and xs[0] <= c["lpips"][0] <= xs[-1] and not np.isnan(ys).any()
                    gaps.append(f"{c[k][0] - float(np.interp(c['lpips'][0], xs, ys)):+.{4 if k == 'hpsv2' else 3}f}" if ok else "—")
                g = CAND.match(m).group(3)
                ref = next((pm for pm, gv in fam if pm != "route" and abs(gv - float(g)) < 1e-9), None)
                same = "—"
                if ref:
                    parts = []
                    for k, key, src in (("own", own, series), ("donor", dr, series), ("lpips", "lpips", dseries)):
                        d = diff(src(m, st, key), src(ref, st, key), tags if key == "geneval" else None)
                        parts.append("—" if d is None else fmt(*d, nd=4 if k == "lpips" else 3))
                    same = f"vs {ref}: " + " / ".join(parts)
                lines.append(f"| {m} | " + " | ".join(gaps) + f" | {same} |")
            lines.append("")
    lines += overlap_section(root, modes, sets)
    text = "\n".join(lines)
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
