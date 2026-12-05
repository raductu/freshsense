"""Create a tiny synthetic image folder to smoke-test the CNN pipeline end to end.

Fresh = bright saturated colour, spoiled = darker brownish with spots. The
numbers obtained on it mean NOTHING about real performance.

    python scripts/make_smoke_dataset.py data/smoke
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BASE = {"apples": (200, 30, 40), "banana": (235, 210, 50), "oranges": (245, 140, 20)}
rng = np.random.default_rng(0)
root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/smoke")
for split, n in (("train", 24), ("test", 8)):
    for food, rgb in BASE.items():
        for state in ("fresh", "rotten"):
            d = root / split / f"{state}{food}"; d.mkdir(parents=True, exist_ok=True)
            for k in range(n):
                c = np.array(rgb) * (1.0 if state == "fresh" else 0.45) + rng.normal(0, 12, 3)
                img = Image.new("RGB", (96, 96), (240, 240, 235)); dr = ImageDraw.Draw(img)
                r = int(rng.integers(28, 42)); cx, cy = rng.integers(40, 56, 2)
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tuple(int(v) for v in np.clip(c, 0, 255)))
                if state == "rotten":
                    for _ in range(6):
                        x, y = rng.integers(cx - r // 2, cx + r // 2, 2)
                        dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(60, 40, 20))
                img.save(d / f"{k}.png")
print("smoke dataset ->", root)
