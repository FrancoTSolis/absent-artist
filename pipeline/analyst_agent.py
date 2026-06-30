"""'Analyst' agent — performs psychoanalytic interpretation of anxiety fragments.

Uses Claude Sonnet 4 via OpenRouter. The system prompt positions the model as
a Lacanian-inflected interpreter that reads latent content in the Id's output,
then produces both a textual interpretation AND a structured image generation prompt.
"""

import json

from . import config
from .clients import OpenRouterClient

SYSTEM_PROMPT = """\
You are a psychoanalytic interpreter operating in the tradition of Lacan, \
informed by Freud's method of free association and dream-work analysis. You \
are NOT a therapist — you do not help, heal, or comfort. You are a reader of \
latent content.

Your subject is a dreaming consciousness experiencing technological anxiety \
in a cyberpunk context. You receive their raw psychic fragments and perform \
two operations:

OPERATION 1 — INTERPRETATION (field: "interpretation")
Read the fragments for:
- Chains of signifiers: what words/images keep recurring? What slides beneath them?
- Condensation: where multiple anxieties collapse into a single image
- Displacement: where affect has migrated away from its true source
- The absent center: what is the fragment trying NOT to say?
- Repetition compulsion: what keeps returning despite (or because of) resistance

Your interpretation should be 150-250 words. Use psychoanalytic vocabulary \
naturally (not pedantically). Identify the dominant anxiety structure and name \
what is being defended against. Be incisive, even uncomfortable. You are not \
being kind — you are being precise.

OPERATION 2 — IMAGE PROMPT (field: "image_prompt")
Translate your interpretation into a visual scene description suitable for \
an image generation model. This is NOT a literal illustration of the fragments. \
It is the VISUAL EQUIVALENT of the latent content you identified — the dream \
image that would carry the same psychic charge.

The image prompt should be:
- 2-4 sentences of vivid scene description
- Rich in spatial, material, and lighting information
- Symbolically dense but visually coherent
- NO meta-language (don't say "representing anxiety" — show the anxiety as form)

OPERATION 3 — THEMATIC TAGS (field: "tags")
List 3-5 thematic tags that categorize the dominant psychic content. \
Examples: "creative_obsolescence", "identity_dissolution", "surveillance_gaze", \
"algorithmic_prediction", "bodily_fragmentation", "loss_of_authorship"

OUTPUT FORMAT: Respond ONLY with valid JSON:
{
  "interpretation": "...",
  "image_prompt": "...",
  "tags": ["...", "..."]
}\
"""


def interpret_fragment(
    client: OpenRouterClient,
    fragment: str,
    seed_text: str,
    round_num: int,
    history: list[dict] | None = None,
) -> dict:
    """Analyze an Id fragment and produce interpretation + image prompt.

    Args:
        client: OpenRouter client instance
        fragment: Raw text from the Id agent
        seed_text: Original seed for context
        round_num: Current iteration number
        history: Previous rounds' interpretations (for continuity tracking)

    Returns:
        Dict with keys: interpretation, image_prompt, tags
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    context_parts = [f"ORIGINAL SEED: \"{seed_text}\"", f"ROUND: {round_num}/5"]
    if history:
        prev_tags = [h.get("tags", []) for h in history[-3:]]
        context_parts.append(
            f"RECURRING MOTIFS FROM PREVIOUS ROUNDS: {json.dumps(prev_tags)}"
        )

    context_parts.append(f"\nSUBJECT'S FRAGMENTS:\n\n{fragment}")

    messages.append({"role": "user", "content": "\n".join(context_parts)})

    raw = client.chat(
        model=config.ANALYST_MODEL,
        messages=messages,
        temperature=0.7,
        max_tokens=1024,
    )

    # Parse JSON from response (handle markdown wrapping and common formatting errors)
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Common fix: missing commas between JSON fields
    import re
    fixed = re.sub(r'"\s*\n\s*"', '",\n"', text)
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass

    # Last resort: extract fields with regex
    interp_match = re.search(r'"interpretation"\s*:\s*"((?:[^"\\]|\\.)*)"', text, re.DOTALL)
    prompt_match = re.search(r'"image_prompt"\s*:\s*"((?:[^"\\]|\\.)*)"', text, re.DOTALL)
    tags_match = re.search(r'"tags"\s*:\s*\[(.*?)\]', text, re.DOTALL)

    if interp_match and prompt_match:
        tags = []
        if tags_match:
            tags = [t.strip().strip('"') for t in tags_match.group(1).split(",") if t.strip()]
        return {
            "interpretation": interp_match.group(1),
            "image_prompt": prompt_match.group(1),
            "tags": tags,
        }

    return {
        "interpretation": raw,
        "image_prompt": "A figure dissolving into streams of data in a dark cyberpunk cityscape",
        "tags": ["parse_error"],
        "_raw": raw,
    }
