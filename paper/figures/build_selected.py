"""Build the Figure 2 image strip: one seed's trajectory across the five rounds.

Shows training_data_ghost rounds 1-5 (variant _00) left to right, with small
round labels. This makes the figure demonstrate a finding (the somatic turn)
rather than showing disconnected images. Each panel is a real, unretouched
Flux output whose round is labeled, so figure and caption stay in exact
correspondence.

Usage:
    python paper/figures/build_selected.py
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN = PROJECT_ROOT / "data/runs/run_20260622_152711"
OUT_DIR = Path(__file__).resolve().parent

SEED = "training_data_ghost"
ROUNDS = [1, 2, 3, 4, 5]

PANEL = 760
GAP = 10
BG = (255, 255, 255)
LABEL_BG = (15, 18, 28)
LABEL_FG = (255, 255, 255)


def load_font(size):
    for p in [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main() -> None:
    font = load_font(40)
    imgs = []
    for r in ROUNDS:
        path = RUN / SEED / f"round_{r:02d}" / "images" / f"r{r:02d}_00.png"
        img = Image.open(path).convert("RGB").resize((PANEL, PANEL), Image.LANCZOS)
        d = ImageDraw.Draw(img)
        label = f"Round {r}"
        tb = d.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = 12
        d.rectangle([14, 14, 14 + tw + 2 * pad, 14 + th + 2 * pad], fill=LABEL_BG)
        d.text((14 + pad, 14 + pad - tb[1]), label, font=font, fill=LABEL_FG)
        imgs.append(img)

    n = len(imgs)
    W = n * PANEL + (n - 1) * GAP
    canvas = Image.new("RGB", (W, PANEL), BG)
    x = 0
    for img in imgs:
        canvas.paste(img, (x, 0))
        x += PANEL + GAP

    png = OUT_DIR / "selected_images.png"
    pdf = OUT_DIR / "selected_images.pdf"
    canvas.save(png)
    canvas.convert("RGB").save(pdf, "PDF", resolution=600.0)
    print(f"Saved {png} ({canvas.size[0]}x{canvas.size[1]})")
    print(f"Saved {pdf}")


if __name__ == "__main__":
    main()
