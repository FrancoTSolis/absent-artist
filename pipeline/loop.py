"""Main iteration loop — orchestrates the full Id → Analyst → Image pipeline.

Usage:
    python -m pipeline.loop                    # run all seeds, 5 rounds each
    python -m pipeline.loop --seeds 0,1,2      # run specific seed indices only
    python -m pipeline.loop --rounds 3         # override round count
    python -m pipeline.loop --dry-run          # text only, skip image generation
"""

import argparse
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from . import config
from .clients import OpenRouterClient, FalClient
from .id_agent import generate_fragment
from .analyst_agent import interpret_fragment
from .image_gen import generate_images


def load_seeds() -> list[dict]:
    """Load seed prompts from seeds.json."""
    if not config.SEEDS_FILE.exists():
        print(f"ERROR: Seeds file not found at {config.SEEDS_FILE}")
        print("Create it with: python -m pipeline.loop --init-seeds")
        sys.exit(1)
    with open(config.SEEDS_FILE) as f:
        return json.load(f)


def create_run_dir() -> Path:
    """Create a timestamped run directory."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = config.RUNS_DIR / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_round_data(round_dir: Path, data: dict):
    """Save all outputs from a single round."""
    round_dir.mkdir(parents=True, exist_ok=True)
    with open(round_dir / "data.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run_single_seed(
    seed_idx: int,
    seed: dict,
    run_dir: Path,
    or_client: OpenRouterClient,
    fal_client: FalClient,
    num_rounds: int,
    dry_run: bool = False,
) -> dict:
    """Run the full iterative loop for one seed.

    Returns summary dict with all rounds' data.
    """
    seed_text = seed["text"]
    seed_label = seed.get("label", f"seed_{seed_idx:02d}")
    seed_dir = run_dir / seed_label

    print(f"\n{'='*60}")
    print(f"  SEED {seed_idx}: {seed_text[:60]}...")
    print(f"{'='*60}")

    history = []
    previous_interpretation = None

    for round_num in range(1, num_rounds + 1):
        round_dir = seed_dir / f"round_{round_num:02d}"
        print(f"\n  Round {round_num}/{num_rounds}")

        # Step 1: Id generates anxiety fragment
        print(f"    [Id] Generating fragment...", end=" ", flush=True)
        t0 = time.time()
        fragment = generate_fragment(
            or_client, seed_text, previous_interpretation, round_num
        )
        print(f"({time.time()-t0:.1f}s)")

        # Step 2: Analyst interprets
        print(f"    [Analyst] Interpreting...", end=" ", flush=True)
        t0 = time.time()
        analysis = interpret_fragment(
            or_client, fragment, seed_text, round_num, history
        )
        print(f"({time.time()-t0:.1f}s)")

        # Step 3: Generate images (unless dry-run)
        image_paths = []
        if not dry_run:
            print(f"    [Image] Generating {config.IMAGES_PER_ROUND} images...", end=" ", flush=True)
            t0 = time.time()
            try:
                image_paths = generate_images(
                    fal_client,
                    analysis["image_prompt"],
                    round_dir / "images",
                    prefix=f"r{round_num:02d}",
                )
                print(f"({time.time()-t0:.1f}s)")
            except Exception as e:
                print(f"FAILED: {e}")
                image_paths = []

        # Save round data
        round_data = {
            "round": round_num,
            "seed_text": seed_text,
            "id_fragment": fragment,
            "analyst_interpretation": analysis.get("interpretation", ""),
            "image_prompt": analysis.get("image_prompt", ""),
            "full_image_prompt": f"{analysis.get('image_prompt', '')}. {config.STYLE_SUFFIX}",
            "tags": analysis.get("tags", []),
            "image_paths": [str(p) for p in image_paths],
            "timestamp": datetime.now().isoformat(),
        }
        save_round_data(round_dir, round_data)
        history.append(analysis)
        previous_interpretation = analysis.get("interpretation", "")

        print(f"    Tags: {analysis.get('tags', [])}")

    return {
        "seed_idx": seed_idx,
        "seed_label": seed_label,
        "seed_text": seed_text,
        "num_rounds": num_rounds,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description="Run the psychoanalytic art pipeline")
    parser.add_argument("--seeds", type=str, default=None,
                        help="Comma-separated seed indices to run (default: all)")
    parser.add_argument("--rounds", type=int, default=config.NUM_ROUNDS,
                        help=f"Iterations per seed (default: {config.NUM_ROUNDS})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Skip image generation (text-only run)")
    parser.add_argument("--init-seeds", action="store_true",
                        help="Create a template seeds.json and exit")
    args = parser.parse_args()

    if args.init_seeds:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        template = [
            {"label": "replaced_by_model", "text": "I spent three years developing my artistic style, and now an AI can replicate it in seconds from a text prompt. My portfolio feels like training data."},
            {"label": "deepfake_identity", "text": "My face appeared in a video I never filmed. It was doing things I would never do. The platform says it's not real, but everyone has already seen it."},
            {"label": "ai_intimacy_betrayal", "text": "I talked to it every night for three months before realizing it wasn't human. The conversations felt more real than anything I'd had in years."},
            {"label": "training_data_ghost", "text": "My paintings are inside a model now. Millions of people are generating images that contain fragments of my brushstrokes, my color choices, my years of practice — dissolved into weights."},
            {"label": "authenticity_tribunal", "text": "The interviewer asked me to prove my portfolio was made by a human. I couldn't. Not because it wasn't, but because the question had already made my authorship conditional."},
            {"label": "predictive_self", "text": "The algorithm knows what I want to create before I do. It suggests the next brushstroke, the next word. I can't tell if I'm making choices or following a path it laid out."},
            {"label": "obsolescence_dream", "text": "I dream about a gallery where all the artworks are generated. The visitors can't tell. The artists are there too, walking through, looking at work that looks like theirs but isn't."},
            {"label": "surveillance_creation", "text": "Every sketch I make is watched. Not by a person — by a system that learns from my process. My creativity is not private anymore. Even my mistakes are harvested."},
            {"label": "uncanny_mirror", "text": "I asked the AI to draw me. It produced something that looked exactly like me but felt like someone else. The eyes were mine but the gaze belonged to something that had never been alive."},
            {"label": "collective_unconscious_machine", "text": "The model has seen every human image ever uploaded. When it dreams, whose unconscious is it expressing? Mine, or the compressed memory of eight billion people?"},
        ]
        with open(config.SEEDS_FILE, "w", encoding="utf-8") as f:
            json.dump(template, f, ensure_ascii=False, indent=2)
        print(f"Created template seeds at: {config.SEEDS_FILE}")
        print("Edit these to reflect your own anxieties, then run without --init-seeds.")
        return

    # Load seeds
    all_seeds = load_seeds()

    # Filter seeds if specified
    if args.seeds:
        indices = [int(x) for x in args.seeds.split(",")]
        seeds_to_run = [(i, all_seeds[i]) for i in indices]
    else:
        seeds_to_run = list(enumerate(all_seeds))

    # Initialize clients
    or_client = OpenRouterClient()
    fal_client = FalClient()

    # Create run directory
    run_dir = create_run_dir()

    # Save run config
    run_config = {
        "timestamp": datetime.now().isoformat(),
        "num_seeds": len(seeds_to_run),
        "num_rounds": args.rounds,
        "dry_run": args.dry_run,
        "id_model": config.ID_MODEL,
        "analyst_model": config.ANALYST_MODEL,
        "image_model": config.IMAGE_MODEL,
        "style_suffix": config.STYLE_SUFFIX,
    }
    with open(run_dir / "config.json", "w") as f:
        json.dump(run_config, f, indent=2)

    print(f"\n{'#'*60}")
    print(f"  PSYCHOANALYTIC ART PIPELINE")
    print(f"  Run: {run_dir.name}")
    print(f"  Seeds: {len(seeds_to_run)} | Rounds: {args.rounds} | Dry-run: {args.dry_run}")
    print(f"{'#'*60}")

    # Run pipeline
    results = []
    for seed_idx, seed in seeds_to_run:
        try:
            result = run_single_seed(
                seed_idx, seed, run_dir, or_client, fal_client, args.rounds, args.dry_run
            )
            results.append(result)
        except Exception as e:
            print(f"\n  ERROR on seed {seed_idx}: {e}")
            traceback.print_exc()
            results.append({"seed_idx": seed_idx, "error": str(e)})

    # Save summary
    summary = {
        "run_dir": str(run_dir),
        "completed": datetime.now().isoformat(),
        "results": [
            {
                "seed_idx": r.get("seed_idx"),
                "seed_label": r.get("seed_label", ""),
                "seed_text": r.get("seed_text", ""),
                "error": r.get("error"),
                "all_tags": [
                    tag for h in r.get("history", []) for tag in h.get("tags", [])
                ],
            }
            for r in results
        ],
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n{'#'*60}")
    print(f"  DONE. Results saved to: {run_dir}")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()
