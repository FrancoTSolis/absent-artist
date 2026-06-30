"""Image generation via Flux 1.1 Pro on fal.ai."""

from pathlib import Path

from . import config
from .clients import FalClient


def generate_images(
    client: FalClient,
    image_prompt: str,
    output_dir: Path,
    num_images: int = config.IMAGES_PER_ROUND,
    prefix: str = "img",
) -> list[Path]:
    """Generate cyberpunk images from analyst's prompt.

    Appends the style suffix from config to maintain aesthetic coherence.

    Args:
        client: fal.ai client instance
        image_prompt: Scene description from analyst agent
        output_dir: Directory to save images
        num_images: How many variants to generate
        prefix: Filename prefix

    Returns:
        List of paths to saved images
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    full_prompt = f"{image_prompt}. {config.STYLE_SUFFIX}"

    urls = client.generate_image(
        prompt=full_prompt,
        num_images=num_images,
        width=config.IMAGE_WIDTH,
        height=config.IMAGE_HEIGHT,
    )

    saved = []
    for i, url in enumerate(urls):
        filename = f"{prefix}_{i:02d}.png"
        save_path = output_dir / filename
        client.download_image(url, str(save_path))
        saved.append(save_path)

    return saved
