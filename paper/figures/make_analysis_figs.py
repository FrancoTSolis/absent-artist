"""Figure: quantitative findings, aggregated over the independent replicate runs.

(a) Thematic composition of the analyst's tags by round (the "somatic turn"),
    averaged across runs.
(b) Cross-seed convergence: mean pairwise cosine similarity of the ten seeds'
    fragment embeddings by round, mean +/- SD across runs (error bars).

Reads every complete run's data/runs/<run>/analysis_extra.json (50 chains) and
writes paper/figures/analysis.{pdf,png}.

Usage:
    python3 paper/figures/make_analysis_figs.py
"""

from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "data/runs"
OUT = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
})

# bottom -> top stacking order, with colors
STACK = [
    ("Authenticity & authorship", "#9fb3c8"),
    ("Dissolution of self",       "#b9a7c9"),
    ("Surveillance & control",    "#c9b89f"),
    ("Death & time",              "#8d9aa8"),
    ("Desire & the double",       "#e0879a"),
    ("Bodily colonization",       "#b5394e"),
]
ACCENT = "#2C5FA8"


def complete_runs():
    return [d for d in sorted(RUNS_DIR.glob("run_*"))
            if len(list(d.glob("*/round_*/data.json"))) == 50]


def theme_share(rp, theme):
    if theme == "Death & time":
        return rp.get("Death & obsolescence", 0) + rp.get("Time & belatedness", 0)
    return rp.get(theme, 0)


def main() -> None:
    runs = complete_runs()
    extra = [json.loads((r / "analysis_extra.json").read_text()) for r in runs]
    rounds = [f"r{i}" for i in range(1, 6)]
    x = list(range(1, 6))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.45, 1]})

    # --- (a) stacked composition by round (mean share across runs) ---
    bottom = [0.0] * 5
    for name, color in STACK:
        vals = [np.mean([theme_share(e["round_props"][rk], name) for e in extra]) * 100 for rk in rounds]
        ax1.bar(x, vals, bottom=bottom, width=0.72, color=color, label=name,
                edgecolor="white", linewidth=0.6)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"R{i}" for i in x])
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("share of tags (%)")
    ax1.set_xlabel("round")
    ax1.set_title("(a) The somatic turn", fontsize=9.5, loc="left", pad=6)
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(True, color="#e6e6e6", linewidth=0.6)
    ax1.legend(fontsize=6.3, ncol=1, frameon=False, loc="center left",
               bbox_to_anchor=(1.005, 0.5), handlelength=1.1, labelspacing=0.35)

    # --- (b) cross-seed convergence: mean +/- SD across runs ---
    sims = np.array([[e["cross_seed_sim"][rk] for rk in rounds] for e in extra])  # runs x rounds
    y = sims.mean(axis=0)
    yerr = sims.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros(5)
    ax2.errorbar(x, y, yerr=yerr, fmt="-o", color=ACCENT, linewidth=1.8,
                 markersize=5, capsize=2.5, elinewidth=1.0, zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"R{i}" for i in x])
    ax2.set_ylim(0.60, 0.82)
    ax2.set_ylabel("cross-seed cosine similarity")
    ax2.set_xlabel("round")
    ax2.set_title("(b) Convergence onto one attractor", fontsize=9.5, loc="left", pad=6)
    ax2.set_axisbelow(True)
    ax2.yaxis.grid(True, color="#e6e6e6", linewidth=0.6)
    delta = (y[-1] - y[0]) / y[0] * 100
    ax2.annotate(f"+{delta:.0f}%", xy=(5, y[-1]), xytext=(4.0, y[-1] + 0.006),
                 color=ACCENT, fontsize=8.5, fontweight="bold")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "analysis.pdf", bbox_inches="tight")
    fig.savefig(OUT / "analysis.png", dpi=220, bbox_inches="tight")
    print(f"Saved analysis.pdf / analysis.png  (aggregated over {len(runs)} runs)")


if __name__ == "__main__":
    main()
