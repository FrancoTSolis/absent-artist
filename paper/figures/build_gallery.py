"""Build the appendix gallery: representative images across seeds and rounds (4x4 grid).

Curated to show breadth across the ten seeds at round 1 (initial professional fears)
plus selected later rounds demonstrating the somatic convergence, while excluding
images dominated by nude figures. Each panel is a real, unretouched Flux output
labeled with its seed and round.

Usage:
    python paper/figures/build_gallery.py
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN = PROJECT_ROOT / "data/runs/run_20260622_152711"
OUT_DIR = Path(__file__).resolve().parent

# (seed, round, variant) per panel, row-major (4 per row, 4 rows).
# Rows 1-2: all 10 seeds at R1 (+ 2 early-round variants showing initial diversity)
# Rows 3-4: later rounds demonstrating the somatic turn and cross-seed convergence
PANELS = [
    ("deepfake_identity", 1, 0),
    ("ai_intimacy_betrayal", 1, 0),
    ("predictive_self", 1, 0),
    ("obsolescence_dream", 1, 0),
    ("surveillance_creation", 1, 0),
    ("replaced_by_model", 1, 0),
    ("uncanny_mirror", 1, 0),
    ("collective_unconscious_machine", 1, 0),
    ("training_data_ghost", 1, 0),
    ("authenticity_tribunal", 1, 0),
    ("deepfake_identity", 4, 1),
    ("surveillance_creation", 4, 0),
    ("ai_intimacy_betrayal", 4, 1),
    ("predictive_self", 5, 0),
    ("collective_unconscious_machine", 5, 1),
    ("authenticity_tribunal", 5, 0),
]
COLS = 4
PANEL = 560
GAP = 10
BG = (255, 255, 255)
LABEL_BG = (15, 18, 28)
LABEL_FG = (255, 255, 255)


def load_font(size):
    for p in [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main() -> None:
    font = load_font(26)
    tiles = []
    for seed, rnd, var in PANELS:
        path = RUN / seed / f"round_{rnd:02d}" / "images" / f"r{rnd:02d}_{var:02d}.png"
        img = Image.open(path).convert("RGB").resize((PANEL, PANEL), Image.LANCZOS)
        d = ImageDraw.Draw(img)
        label = f"{seed}  R{rnd}"
        tb = d.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = 9
        d.rectangle([10, 10, 10 + tw + 2 * pad, 10 + th + 2 * pad], fill=LABEL_BG)
        d.text((10 + pad, 10 + pad - tb[1]), label, font=font, fill=LABEL_FG)
        tiles.append(img)

    rows = (len(tiles) + COLS - 1) // COLS
    W = COLS * PANEL + (COLS - 1) * GAP
    H = rows * PANEL + (rows - 1) * GAP
    canvas = Image.new("RGB", (W, H), BG)
    for i, img in enumerate(tiles):
        r, c = divmod(i, COLS)
        canvas.paste(img, (c * (PANEL + GAP), r * (PANEL + GAP)))

    png = OUT_DIR / "appendix_gallery.png"
    pdf = OUT_DIR / "appendix_gallery.pdf"
    canvas.save(png)
    canvas.save(pdf, "PDF", resolution=600.0)
    print(f"Saved {png} ({canvas.size[0]}x{canvas.size[1]})")
    print(f"Saved {pdf}")


if __name__ == "__main__":
    main()
