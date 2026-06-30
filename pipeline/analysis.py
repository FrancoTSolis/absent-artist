"""Post-hoc analysis tools for pipeline outputs.

Produces:
- Semantic drift trajectories (UMAP projection of text embeddings per round)
- Emotion/sentiment curves across iterations
- Tag frequency and co-occurrence analysis
- Image CLIP embedding clustering (optional, requires transformers)

Usage:
    python -m pipeline.analysis data/runs/run_YYYYMMDD_HHMMSS
"""

import argparse
import json
import sys
from pathlib import Path
from collections import Counter

import numpy as np

from . import config
from .clients import OpenRouterClient


def load_run_data(run_dir: Path) -> list[dict]:
    """Load all round data.json files from a run directory."""
    rounds = []
    for seed_dir in sorted(run_dir.iterdir()):
        if not seed_dir.is_dir() or seed_dir.name.startswith("."):
            continue
        if seed_dir.name in ("config.json", "summary.json"):
            continue
        for round_dir in sorted(seed_dir.iterdir()):
            if not round_dir.is_dir():
                continue
            data_file = round_dir / "data.json"
            if data_file.exists():
                with open(data_file) as f:
                    data = json.load(f)
                    data["_seed_dir"] = seed_dir.name
                    rounds.append(data)
    return rounds


def compute_embeddings(run_dir: Path, rounds: list[dict]) -> dict:
    """Compute embeddings for all Id fragments and analyst interpretations."""
    client = OpenRouterClient()

    fragments = [r["id_fragment"] for r in rounds]
    interpretations = [r["analyst_interpretation"] for r in rounds]

    print("  Computing fragment embeddings...", end=" ", flush=True)
    frag_embeddings = client.embed(fragments)
    print("done")

    print("  Computing interpretation embeddings...", end=" ", flush=True)
    interp_embeddings = client.embed(interpretations)
    print("done")

    result = {
        "fragment_embeddings": frag_embeddings,
        "interpretation_embeddings": interp_embeddings,
        "labels": [f"{r['_seed_dir']}_r{r['round']}" for r in rounds],
        "seeds": [r["_seed_dir"] for r in rounds],
    }

    out_path = run_dir / "embeddings.json"
    with open(out_path, "w") as f:
        json.dump(result, f)
    print(f"  Saved: {out_path}")
    return result


def compute_drift_trajectories(run_dir: Path, rounds: list[dict], embeddings: dict):
    """Compute per-seed semantic drift using cosine distance between consecutive rounds."""
    from numpy.linalg import norm

    seeds = sorted(set(r["_seed_dir"] for r in rounds))
    drift_data = {}

    frag_emb = np.array(embeddings["fragment_embeddings"])
    labels = embeddings["labels"]

    for seed in seeds:
        seed_indices = [i for i, r in enumerate(rounds) if r["_seed_dir"] == seed]
        if len(seed_indices) < 2:
            continue

        drifts = []
        for j in range(1, len(seed_indices)):
            prev = frag_emb[seed_indices[j - 1]]
            curr = frag_emb[seed_indices[j]]
            cos_dist = 1 - np.dot(prev, curr) / (norm(prev) * norm(curr))
            drifts.append(float(cos_dist))

        drift_data[seed] = {
            "round_drifts": drifts,
            "total_drift": float(
                1 - np.dot(frag_emb[seed_indices[0]], frag_emb[seed_indices[-1]])
                / (norm(frag_emb[seed_indices[0]]) * norm(frag_emb[seed_indices[-1]]))
            ),
            "mean_drift": float(np.mean(drifts)),
        }

    out_path = run_dir / "drift_analysis.json"
    with open(out_path, "w") as f:
        json.dump(drift_data, f, indent=2)
    print(f"  Saved: {out_path}")
    return drift_data


def compute_umap_projection(run_dir: Path, embeddings: dict):
    """Project embeddings to 2D with UMAP for visualization."""
    try:
        import umap
    except ImportError:
        print("  SKIP UMAP: install umap-learn (`pip install umap-learn`)")
        return None

    frag_emb = np.array(embeddings["fragment_embeddings"])
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=min(15, len(frag_emb) - 1))
    projection = reducer.fit_transform(frag_emb)

    result = {
        "x": projection[:, 0].tolist(),
        "y": projection[:, 1].tolist(),
        "labels": embeddings["labels"],
        "seeds": embeddings["seeds"],
    }

    out_path = run_dir / "umap_projection.json"
    with open(out_path, "w") as f:
        json.dump(result, f)
    print(f"  Saved: {out_path}")
    return result


def analyze_tags(run_dir: Path, rounds: list[dict]):
    """Frequency analysis of thematic tags across all rounds."""
    all_tags = [tag for r in rounds for tag in r.get("tags", [])]
    tag_counts = Counter(all_tags)

    # Per-seed tag evolution
    seeds = sorted(set(r["_seed_dir"] for r in rounds))
    per_seed = {}
    for seed in seeds:
        seed_rounds = [r for r in rounds if r["_seed_dir"] == seed]
        per_seed[seed] = [r.get("tags", []) for r in seed_rounds]

    result = {
        "global_counts": dict(tag_counts.most_common()),
        "per_seed_evolution": per_seed,
        "total_unique_tags": len(tag_counts),
    }

    out_path = run_dir / "tag_analysis.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved: {out_path}")
    return result


def generate_analysis_report(run_dir: Path, drift_data: dict, tag_data: dict):
    """Generate a human-readable markdown analysis report."""
    lines = [
        f"# Analysis Report: {run_dir.name}\n",
        f"Generated: {__import__('datetime').datetime.now().isoformat()}\n",
        "## Semantic Drift\n",
        "| Seed | Mean Drift | Total Drift |",
        "|------|-----------|-------------|",
    ]

    for seed, data in sorted(drift_data.items()):
        lines.append(f"| {seed} | {data['mean_drift']:.4f} | {data['total_drift']:.4f} |")

    lines.extend([
        "\n## Thematic Tags (Global)\n",
        "| Tag | Count |",
        "|-----|-------|",
    ])
    for tag, count in sorted(tag_data["global_counts"].items(), key=lambda x: -x[1]):
        lines.append(f"| {tag} | {count} |")

    lines.extend([
        f"\n**Unique tags**: {tag_data['total_unique_tags']}",
        "\n## Per-Seed Tag Evolution\n",
    ])
    for seed, evolution in tag_data["per_seed_evolution"].items():
        lines.append(f"### {seed}")
        for i, tags in enumerate(evolution, 1):
            lines.append(f"- Round {i}: {', '.join(tags) if tags else '(none)'}")
        lines.append("")

    report = "\n".join(lines)
    out_path = run_dir / "analysis_report.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze pipeline run outputs")
    parser.add_argument("run_dir", type=str, help="Path to run directory")
    parser.add_argument("--skip-embeddings", action="store_true",
                        help="Skip embedding computation (uses cached if available)")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        print(f"ERROR: Run directory not found: {run_dir}")
        sys.exit(1)

    print(f"\nAnalyzing: {run_dir}\n")

    rounds = load_run_data(run_dir)
    print(f"  Loaded {len(rounds)} rounds from {len(set(r['_seed_dir'] for r in rounds))} seeds\n")

    # Embeddings
    emb_cache = run_dir / "embeddings.json"
    if args.skip_embeddings and emb_cache.exists():
        with open(emb_cache) as f:
            embeddings = json.load(f)
        print("  Using cached embeddings")
    else:
        embeddings = compute_embeddings(run_dir, rounds)

    # Drift
    print("\n  Computing drift trajectories...")
    drift_data = compute_drift_trajectories(run_dir, rounds, embeddings)

    # UMAP
    print("\n  Computing UMAP projection...")
    compute_umap_projection(run_dir, embeddings)

    # Tags
    print("\n  Analyzing tags...")
    tag_data = analyze_tags(run_dir, rounds)

    # Report
    print("\n  Generating report...")
    generate_analysis_report(run_dir, drift_data, tag_data)

    print("\nDone.\n")


if __name__ == "__main__":
    main()
