"""Aggregate the quantitative results across the independent replicate runs.

Computes mean +/- SD across runs for:
- per-seed semantic drift (mean & total)   -> Table 1 error bars
- per-round cross-seed convergence         -> Fig. 2b error bars
- per-round theme shares (body+desire, authenticity)

And significance tests for the round-1 vs round-5 change:
- somatic turn: body+desire tag share, paired across the 10 seeds (Wilcoxon)
- convergence:  pairwise cosine similarity, paired across the 45 seed-pairs (Wilcoxon)

A run counts as "complete" when it has 50 round data.json files (10 seeds x 5 rounds).

Run from the project root:
    python3 paper/figures/aggregate_runs.py
"""

import sys
import json
from pathlib import Path
from itertools import combinations

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline.analysis_extra import theme_of  # noqa: E402

RUNS_DIR = ROOT / "data/runs"
BODY = {"Bodily colonization", "Desire & the double"}
AUTH = {"Authenticity & authorship"}


def complete_runs():
    return [d for d in sorted(RUNS_DIR.glob("run_*"))
            if len(list(d.glob("*/round_*/data.json"))) == 50]


def cos(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def seed_body_share(per_seed_evolution):
    """{seed: [share_r1..share_r5]} where share = body+desire tags / total tags."""
    out = {}
    for seed, rounds in per_seed_evolution.items():
        shares = []
        for tags in rounds:
            if not tags:
                shares.append(0.0)
                continue
            b = sum(1 for t in tags if theme_of(t) in BODY)
            shares.append(b / len(tags))
        out[seed] = shares
    return out


def ms(vals):
    """mean, sample SD as plain floats."""
    vals = np.asarray(vals, float)
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return float(np.mean(vals)), sd


def main():
    runs = complete_runs()
    print(f"Complete runs ({len(runs)}):")
    for r in runs:
        print("  ", r.name)
    if len(runs) < 2:
        sys.exit("Need at least 2 complete runs to aggregate.")

    drift = [json.loads((r / "drift_analysis.json").read_text()) for r in runs]
    extra = [json.loads((r / "analysis_extra.json").read_text()) for r in runs]
    tags = [json.loads((r / "tag_analysis.json").read_text()) for r in runs]
    emb = [json.loads((r / "embeddings.json").read_text()) for r in runs]

    seeds = sorted(drift[0].keys())
    rounds = [f"r{i}" for i in range(1, 6)]

    # ---- drift table: mean +/- SD across runs ----
    print("\n=== Drift (mean +/- SD across runs) ===")
    drift_tab = {}
    for s in seeds:
        md = ms([d[s]["mean_drift"] for d in drift])
        td = ms([d[s]["total_drift"] for d in drift])
        drift_tab[s] = {"mean_drift": md, "total_drift": td}
        print(f"  {s:34s} mean {md[0]:.3f}±{md[1]:.3f}   total {td[0]:.3f}±{td[1]:.3f}")

    # ---- convergence: mean +/- SD across runs ----
    print("\n=== Cross-seed convergence (mean +/- SD across runs) ===")
    conv = {}
    for rk in rounds:
        vals = [e["cross_seed_sim"][rk] for e in extra]
        conv[rk] = ms(vals)
        print(f"  {rk}: {conv[rk][0]:.3f} ± {conv[rk][1]:.3f}   runs={[round(v, 3) for v in vals]}")
    rise = conv["r5"][0] - conv["r1"][0]
    print(f"  rise r1->r5: {rise:+.3f} ({rise / conv['r1'][0] * 100:+.1f}%)")

    # ---- theme shares: body+desire, authenticity (mean +/- SD across runs) ----
    print("\n=== Theme shares (mean +/- SD across runs) ===")
    body_share, auth_share = {}, {}
    for rk in rounds:
        body_share[rk] = ms([sum(e["round_props"][rk].get(n, 0) for n in BODY) for e in extra])
        auth_share[rk] = ms([sum(e["round_props"][rk].get(n, 0) for n in AUTH) for e in extra])
        print(f"  {rk}: body+desire {body_share[rk][0]*100:.0f}±{body_share[rk][1]*100:.0f}%"
              f"   auth {auth_share[rk][0]*100:.0f}±{auth_share[rk][1]*100:.0f}%")

    # ---- significance: somatic turn (seed-level, n=10) ----
    per_run_shares = [seed_body_share(t["per_seed_evolution"]) for t in tags]
    common = sorted(set.intersection(*[set(d) for d in per_run_shares]))
    r1v = np.array([np.mean([d[s][0] for d in per_run_shares]) for s in common])
    r5v = np.array([np.mean([d[s][4] for d in per_run_shares]) for s in common])
    stat, p = wilcoxon(r5v, r1v, alternative="greater")
    n_up = int(np.sum(r5v > r1v))
    print(f"\n=== Somatic turn test (n={len(common)} seeds) ===")
    print(f"  body+desire r1={r1v.mean()*100:.0f}%  r5={r5v.mean()*100:.0f}%  up in {n_up}/{len(common)} seeds")
    print(f"  Wilcoxon signed-rank (r5>r1): W={stat:.1f}, p={p:.4g}")

    # ---- significance: convergence (pair-level, n=45) ----
    def by_round(e):
        out = {}
        for vec, lab in zip(e["fragment_embeddings"], e["labels"]):
            seed = lab.rsplit("_r", 1)[0]
            rnd = int(lab.rsplit("_r", 1)[1])
            out.setdefault(rnd, {})[seed] = vec
        return out

    runmaps = [by_round(e) for e in emb]
    allseeds = sorted(runmaps[0][1].keys())
    pairs = list(combinations(allseeds, 2))
    d1 = np.array([np.mean([cos(rm[1][a], rm[1][b]) for rm in runmaps]) for a, b in pairs])
    d5 = np.array([np.mean([cos(rm[5][a], rm[5][b]) for rm in runmaps]) for a, b in pairs])
    stat2, p2 = wilcoxon(d5, d1, alternative="greater")
    n_up2 = int(np.sum(d5 > d1))
    print(f"\n=== Convergence test (n={len(pairs)} seed-pairs) ===")
    print(f"  pairwise sim r1={d1.mean():.3f}  r5={d5.mean():.3f}  up in {n_up2}/{len(pairs)} pairs")
    print(f"  Wilcoxon signed-rank (r5>r1): W={stat2:.1f}, p={p2:.4g}")

    out = {
        "n_runs": len(runs),
        "runs": [r.name for r in runs],
        "drift": drift_tab,
        "convergence": conv,
        "body_share": body_share,
        "auth_share": auth_share,
        "somatic_test": {"n": len(common), "r1": float(r1v.mean()), "r5": float(r5v.mean()),
                         "n_up": n_up, "W": float(stat), "p": float(p)},
        "convergence_test": {"n": len(pairs), "r1": float(d1.mean()), "r5": float(d5.mean()),
                             "n_up": n_up2, "W": float(stat2), "p": float(p2)},
    }
    (Path(__file__).resolve().parent / "aggregate.json").write_text(json.dumps(out, indent=2))
    print("\nSaved paper/figures/aggregate.json")


if __name__ == "__main__":
    main()
