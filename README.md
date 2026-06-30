# The Absent Artist — Automated Psychoanalytic Art Pipeline

Code accompanying the paper **"The Absent Artist: Surrendering AI Anxiety to an
Automated Psychoanalytic Agentic Loop"** (NeurIPS 2026 Creative AI Track).

The system runs a closed, three-agent loop with **no human in the iteration**:

1. **"Id" agent** (DeepSeek V3) — free-associates raw anxiety fragments from a seed.
2. **"Analyst" agent** (Claude Sonnet 4) — returns a Lacanian interpretation, an
   image prompt, and thematic tags. Its interpretation feeds back to the Id for
   the next round.
3. **Image model** (Flux 1.1 Pro) — renders the latent content in a fixed
   cyberpunk style.

Ten seed anxieties × five feedback rounds produce 50 chains and 150 images per
run. Post-hoc analysis measures semantic drift, thematic composition (the
"somatic turn"), and cross-seed convergence.

## Setup

Requires **Python 3.10+**.

```bash
pip install -r requirements.txt

# API access is read from the environment (never hard-code keys):
export OPENROUTER_API_KEY="your-openrouter-key"   # Id, Analyst, embeddings
export FAL_API_KEY="your-fal-key"                 # Flux image generation
```

## Usage

```bash
# 1. Run the full experiment (10 seeds x 5 rounds, with images)
python -m pipeline.loop

# Text-only (no image generation), e.g. for replicating the quantitative results:
python -m pipeline.loop --dry-run

# 2. Analyze a run (embeddings, drift, tags) and the extra corpus statistics
python -m pipeline.analysis        data/runs/run_YYYYMMDD_HHMMSS
python -m pipeline.analysis_extra  data/runs/run_YYYYMMDD_HHMMSS

# 3. Aggregate the quantitative results across all complete runs
#    (mean +/- SD error bars and the Wilcoxon significance tests reported in the paper)
python paper/figures/aggregate_runs.py

# 4. Regenerate the paper figures
python paper/figures/make_analysis_figs.py
```

The seeds live in `data/seeds.json`; edit them to use your own scenarios. The
quantitative results in the paper are reported as mean ± SD over three
independent runs (outputs are stochastic because the underlying models are).

## Repository layout

```
pipeline/
  config.py          # models, parameters, style lock, paths (keys via env vars)
  clients.py         # OpenRouter (LLM/embeddings) + fal.ai (image) HTTP clients
  id_agent.py        # "Id" free-associative generator
  analyst_agent.py   # "Analyst" Lacanian interpreter (prompts live here)
  image_gen.py       # Flux image generation
  loop.py            # main Id -> Analyst -> Image orchestration loop
  analysis.py        # embeddings, semantic drift, tag frequencies
  analysis_extra.py  # theme super-grouping + cross-seed convergence
data/
  seeds.json         # the ten seed anxieties
paper/figures/
  aggregate_runs.py     # cross-run mean +/- SD and Wilcoxon tests
  make_analysis_figs.py # quantitative findings figure (3-run means, error bars)
  build_gallery.py      # appendix image gallery
  build_selected.py     # per-seed trajectory strip
```

Generated runs (`data/runs/`) and rendered figures are not checked in; recreate
them with the commands above.

## License

Released under the MIT License (see `LICENSE`).
