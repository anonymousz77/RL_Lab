"""Compress the README images captured by ``capture-readme.mjs`` (run from ``site/``).

    python scripts/readme_media.py <raw-dir> <out-dir>

Writes ``site.png`` (the first screen of the site, 256-colour PNG) and ``demo.gif`` (the demo
episode, one frame per environment step, on one shared palette so the colours do not
flicker). Needs only Pillow, which the project already installs through matplotlib.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

WIDTH = 960
FRAME_MS = 260
HOLD_MS = 2600


def _palette(frames: list[Image.Image]) -> Image.Image:
    """One adaptive palette for every frame, built from a strip of sampled frames."""
    sample = frames[:: max(1, len(frames) // 6)]
    w, h = sample[0].size
    strip = Image.new("RGB", (w, h * len(sample)))
    for i, frame in enumerate(sample):
        strip.paste(frame, (0, i * h))
    return strip.quantize(colors=255, method=Image.Quantize.MEDIANCUT)


def main(raw: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    site = Image.open(raw / "site.png").convert("RGB")
    site.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
        out / "site.png", optimize=True
    )
    paths = sorted((raw / "demo").glob("*.png"))
    if not paths:
        raise SystemExit(f"no demo frames in {raw / 'demo'}")
    frames = []
    for path in paths:
        im = Image.open(path).convert("RGB")
        size = (WIDTH, round(im.height * WIDTH / im.width))
        frames.append(im.resize(size, Image.Resampling.LANCZOS))
    palette = _palette(frames)
    indexed = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    indexed[0].save(
        out / "demo.gif",
        save_all=True,
        append_images=indexed[1:],
        duration=[FRAME_MS] * (len(indexed) - 1) + [HOLD_MS],
        loop=0,
        optimize=True,
        disposal=1,
    )
    for name in ("site.png", "demo.gif"):
        print(f"{name}: {(out / name).stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
