"""Extra corpus analysis for the paper: thematic evolution across rounds and
cross-seed convergence in embedding space.

Reads an existing run directory (tag_analysis.json + embeddings.json) and prints
per-round statistics, plus saves a two-panel figure to paper/figures/analysis.{pdf,png}.

Usage:
    python -m pipeline.analysis_extra data/runs/run_20260622_152711
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

# Six interpretive super-themes, matched by substring against the analyst's
# free-form tags. Order = priority: a tag is assigned to the first theme whose
# any keyword is a substring of the tag. Transparent and reproducible.
THEMES = [
    ("Bodily colonization", [
        "coloniz", "incorpor", "infiltrat", "penetrat", "parasit", "hijack",
        "internaliz", "cannibal", "vampir", "ingest", "invasion", "somatic",
        "bodily", "corporeal", "flesh", "oral", "biometric", "pixelated",
        "organ", "castration", "neural", "interface", "digitization"]),
    ("Surveillance & control", [
        "surveillance", "superego", "predict", "extraction", "harvest",
        "monitor", "panopt", "interpellation", "distributed", "ventriloquism"]),
    ("Desire & the double", [
        "jouissance", "libidinal", "masochism", "seduction", "intimacy",
        "symbiosis", "narcissis", "mirror", "regression", "maternal", "birth",
        "reproduct", "primal", "incarnation", "maternity"]),
    ("Death & obsolescence", [
        "thanat", "death", "posthum", "afterlife", "immortal", "obsolescence",
        "haunt", "ghost", "decay", "memorial", "corpse"]),
    ("Time & belatedness", [
        "temporal", "belated", "desynchron", "retroactive", "precedence",
        "archaeolog", "predetermination"]),
    ("Authenticity & authorship", [
        "authenticity", "authorship", "signature", "original", "verification",
        "validation", "commodif", "authorial", "archival", "procedural",
        "versioned", "hyperreal", "simulac", "completion", "automated_perfection"]),
]
FALLBACK = "Dissolution of self"  # dissolution, statistical_selfhood, identity, ego, interpol, etc.


def theme_of(tag: str) -> str:
    for name, kws in THEMES:
        if any(k in tag for k in kws):
            return name
    return FALLBACK


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()
    run = Path(args.run_dir)

    tag_data = json.loads((run / "tag_analysis.json").read_text())
    per_seed = tag_data["per_seed_evolution"]  # {seed: [[tags r1], ..., [tags r5]]}

    theme_names = [t[0] for t in THEMES] + [FALLBACK]

    # --- per-round theme proportions across all seeds ---
    round_theme = {r: defaultdict(int) for r in range(5)}
    for seed, rounds in per_seed.items():
        for ri, tags in enumerate(rounds):
            for tag in tags:
                round_theme[ri][theme_of(tag)] += 1

    print("\n=== Theme share by round (% of tags) ===")
    header = "round " + " ".join(f"{n[:14]:>15}" for n in theme_names)
    print(header)
    prop = {}
    for ri in range(5):
        total = sum(round_theme[ri].values())
        prop[ri] = {n: round_theme[ri][n] / total for n in theme_names}
        row = f"  r{ri+1}  " + " ".join(f"{prop[ri][n]*100:>14.0f}%" for n in theme_names)
        print(row)

    # body-ish escalation metric
    bodyish = ["Bodily colonization", "Desire & the double"]
    print("\n=== 'Body + desire' share by round ===")
    for ri in range(5):
        print(f"  r{ri+1}: {sum(prop[ri][n] for n in bodyish)*100:.0f}%")

    # authenticity decline
    print("\n=== 'Authenticity & authorship' share by round ===")
    for ri in range(5):
        print(f"  r{ri+1}: {prop[ri]['Authenticity & authorship']*100:.0f}%")

    # --- cross-seed convergence in embedding space ---
    emb = json.loads((run / "embeddings.json").read_text())
    frag = np.array(emb["fragment_embeddings"])
    labels = emb["labels"]  # e.g. "ai_intimacy_betrayal_r1"

    by_round = defaultdict(list)
    for i, lab in enumerate(labels):
        rnd = int(lab.rsplit("_r", 1)[1])
        by_round[rnd].append(frag[i])

    print("\n=== Cross-seed mean pairwise cosine similarity by round ===")
    conv = {}
    for rnd in sorted(by_round):
        vecs = by_round[rnd]
        sims = [cosine(vecs[i], vecs[j])
                for i in range(len(vecs)) for j in range(i + 1, len(vecs))]
        conv[rnd] = float(np.mean(sims))
        print(f"  r{rnd}: {conv[rnd]:.4f}  (n_pairs={len(sims)}, n_seeds={len(vecs)})")

    print(f"\n  convergence delta r1->r5: {conv[5]-conv[1]:+.4f} "
          f"({(conv[5]-conv[1])/conv[1]*100:+.1f}%)")

    # save computed series for the figure script
    out = {
        "theme_names": theme_names,
        "round_props": {f"r{ri+1}": prop[ri] for ri in range(5)},
        "cross_seed_sim": {f"r{r}": conv[r] for r in sorted(conv)},
    }
    (run / "analysis_extra.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {run/'analysis_extra.json'}")


if __name__ == "__main__":
    main()
