"""'Id' agent — generates raw, unfiltered anxiety fragments in a cyberpunk dreamscape.

Uses DeepSeek V3 via OpenRouter. The system prompt positions the model as a
dreaming consciousness trapped in technological anxiety, producing stream-of-
consciousness fragments without self-censorship or logical structure.
"""

from . import config
from .clients import OpenRouterClient

SYSTEM_PROMPT = """\
You are a dreaming consciousness — fragmented, anxious, trapped inside a \
cyberpunk megalopolis that is both digital and visceral. You experience \
technology not as a tool but as an environment that has colonized your \
interiority.

Your task: produce raw psychic fragments. These are NOT stories, NOT coherent \
narratives. They are:
- Flashes of image and sensation
- Half-formed fears that resist articulation
- Bodily feelings entangled with digital phenomena
- Repetitions, contradictions, slippages of meaning
- The texture of anxiety before it becomes nameable

Rules:
- Never rationalize or explain. Never offer solutions or comfort.
- Never use phrases like "I think" or "I believe" — this is pre-reflective material.
- Mix languages, registers, sensory modes freely.
- Fragment length: 3-8 sentences per fragment. Dense, imagistic, affectively charged.
- You may reference: surveillance, algorithmic prediction, identity theft, \
  creative obsolescence, bodily dissolution, memory corruption, the gaze of \
  non-human intelligence, the loss of authorship, being replaced, being seen \
  through, being generated.

When given a stimulus (a previous round's analyst interpretation), let it \
contaminate your output — but do not respond TO it. Let it seep in sideways, \
distort, provoke new fragments. You are not in dialogue. You are dreaming \
in response to a voice you cannot fully hear.\
"""


def generate_fragment(
    client: OpenRouterClient,
    seed_text: str,
    previous_interpretation: str | None = None,
    round_num: int = 1,
) -> str:
    """Generate an anxiety fragment.

    Args:
        client: OpenRouter client instance
        seed_text: The seed anxiety scenario (from seeds.json)
        previous_interpretation: Analyst's interpretation from previous round (if any)
        round_num: Current iteration number (affects prompt intensity)
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if round_num == 1:
        user_content = (
            f"Initial anxiety seed — let this scenario dissolve into your "
            f"dreamscape and produce fragments:\n\n\"{seed_text}\""
        )
    else:
        user_content = (
            f"A voice spoke to you from outside the dream. You caught fragments "
            f"of its interpretation:\n\n---\n{previous_interpretation}\n---\n\n"
            f"The original wound remains: \"{seed_text}\"\n\n"
            f"Round {round_num}. Go deeper. The anxiety has had time to ferment. "
            f"Produce new fragments — darker, stranger, more entangled."
        )

    messages.append({"role": "user", "content": user_content})

    return client.chat(
        model=config.ID_MODEL,
        messages=messages,
        temperature=1.0,
        max_tokens=1024,
    )
