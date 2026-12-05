"""Freshness prediction service (Radu, wraps Clara's CNN).

* If models/freshness_<arch>.keras exists and TensorFlow is installed, the real CNN is used.
* Otherwise a transparent colour heuristic keeps the demo usable (mode = "demo-heuristic");
  the UI shows a banner so nobody mistakes it for the trained model.
"""
from __future__ import annotations

import colorsys
import io
import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


class VisionService:
    def __init__(self, arch: str | None = None):
        self.arch = arch or os.getenv("FRESHSENSE_ARCH", "mobilenetv2")
        self.clf, self.mode = None, "demo-heuristic"
        if (ROOT / "models" / f"freshness_{self.arch}.keras").exists():
            try:
                from src.vision.predict import FreshnessClassifier
                self.clf = FreshnessClassifier(str(ROOT / "models"), self.arch)
                self.mode = f"cnn-{self.arch}"
            except Exception as e:  # TF missing or model incompatible -> keep the demo alive
                print(f"[vision] CNN unavailable ({e}); using heuristic")

    def predict(self, data: bytes) -> dict:
        if self.clf is not None:
            return self.clf.predict_bytes(data)
        return self._heuristic(data)

    @staticmethod
    def _heuristic(data: bytes) -> dict:
        img = Image.open(io.BytesIO(data)).convert("RGB").resize((128, 128))
        a = np.asarray(img, dtype=float) / 255.0
        c = a[32:96, 32:96].reshape(-1, 3)              # centre crop = the food
        hsv = np.array([colorsys.rgb_to_hsv(*p) for p in c[::4]])
        fg = hsv[hsv[:, 1] > 0.25]                     # ignore background-ish pixels
        if len(fg) == 0:
            fg = hsv
        hue = float(np.median(fg[:, 0]) * 360)
        food = ("apple" if hue < 15 or hue > 330 else "orange" if hue < 40 else
                "banana" if hue < 70 else "cucumber" if hue < 170 else "apple")
        dark = float(((fg[:, 2] < 0.35) | ((fg[:, 0] * 360 < 40) & (fg[:, 1] > 0.3) & (fg[:, 2] < 0.5))).mean())
        p_fresh = float(np.clip(1 - 2.2 * dark, 0.02, 0.98))
        fresh = p_fresh >= 0.5
        return {"food": food, "freshness": "fresh" if fresh else "spoiled",
                "confidence": p_fresh if fresh else 1 - p_fresh, "p_fresh": p_fresh,
                "model": "demo-heuristic", "probabilities": {}}
