"""Single-image inference for the web app (owner: Clara, used by Radu's backend).

    python -m src.vision.predict path/to/banana.jpg --arch mobilenetv2
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .config import IMG_SIZE, parse_class


class FreshnessClassifier:
    def __init__(self, model_dir: str = "models", arch: str = "mobilenetv2"):
        import tensorflow as tf  # imported lazily so the app can start without TF

        self.model = tf.keras.models.load_model(Path(model_dir) / f"freshness_{arch}.keras")
        self.class_names = json.loads((Path(model_dir) / f"freshness_{arch}_classes.json").read_text())
        self.img_size = self.model.input_shape[1] or IMG_SIZE
        self.arch = arch

    def predict_bytes(self, data: bytes) -> dict:
        img = Image.open(io.BytesIO(data)).convert("RGB").resize((self.img_size, self.img_size))
        probs = self.model.predict(np.asarray(img, dtype="float32")[None], verbose=0)[0]
        i = int(probs.argmax())
        food, freshness = parse_class(self.class_names[i])
        p_fresh = float(sum(p for c, p in zip(self.class_names, probs) if parse_class(c)[1] == "fresh"))
        return {"food": food, "freshness": freshness, "confidence": float(probs[i]),
                "p_fresh": p_fresh, "model": self.arch,
                "probabilities": {c: float(p) for c, p in zip(self.class_names, probs)}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("--arch", default="mobilenetv2"); ap.add_argument("--model-dir", default="models")
    a = ap.parse_args()
    print(json.dumps(FreshnessClassifier(a.model_dir, a.arch).predict_bytes(Path(a.image).read_bytes()), indent=2))
