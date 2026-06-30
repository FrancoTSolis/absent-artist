"""Central configuration for the auto-research pipeline."""

import os
from pathlib import Path

# ─── API Keys (read from environment; never hard-code secrets) ───────────────
# export OPENROUTER_API_KEY="..."   and   export FAL_API_KEY="..."
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
FAL_API_KEY = os.environ.get("FAL_API_KEY", "")

# ─── Model Selection ────────────────────────────────────────────────────────
# "Id" agent: generates raw anxiety fragments — creative, less safety-constrained
ID_MODEL = "deepseek/deepseek-chat-v3-0324"

# "Analyst" agent: psychoanalytic interpretation — strong reasoning, structured output
ANALYST_MODEL = "anthropic/claude-sonnet-4"

# Vision analysis (optional): describe/analyze generated images
VISION_MODEL = "anthropic/claude-sonnet-4"

# Embeddings: for semantic drift tracking
EMBEDDING_MODEL = "openai/text-embedding-3-large"

# Image generation: Flux 1.1 Pro on fal.ai
IMAGE_MODEL = "fal-ai/flux-pro/v1.1"

# ─── Pipeline Parameters ────────────────────────────────────────────────────
NUM_ROUNDS = 5              # iterations per seed
IMAGES_PER_ROUND = 3        # image variants per round
IMAGE_WIDTH = 1024
IMAGE_HEIGHT = 1024

# ─── Style Lock ─────────────────────────────────────────────────────────────
# Appended to every image prompt to maintain cyberpunk aesthetic coherence
STYLE_SUFFIX = (
    "cyberpunk aesthetic, neon noir, rain-soaked megacity, "
    "holographic glitch artifacts, neural interface imagery, "
    "deep shadows with electric blue and magenta accents, "
    "dystopian atmosphere, high detail, cinematic composition"
)

# ─── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SEEDS_FILE = DATA_DIR / "seeds.json"
RUNS_DIR = DATA_DIR / "runs"
PAPER_DIR = PROJECT_ROOT / "paper"
