"""Evaluate a trained freshness classifier (owner: Clara).

Computes on the held-out test split:
  * accuracy, macro precision / recall / F1 over all classes (food x freshness)
  * per-class precision / recall / F1 / support
  * binary fresh-vs-spoiled metrics (classes collapsed with config.parse_class)
  * food-recognition accuracy (freshness ignored)
  * confusion matrix + average inference latency per image (CPU or GPU used)

Usage:
    python -m src.vision.evaluate --arch mobilenetv2 --data-dir data/raw/fruits
    python -m src.vision.plots          # regenerate all CNN figures afterwards

Output: results/cnn_metrics_<arch>.json  (read by scripts/update_blog.py)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from . import config
from .data import load_splits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=config.ARCHS, default="mobilenetv2")
    ap.add_argument("--data-dir", default="data/raw/fruits")
    ap.add_argument("--img-size", type=int, default=config.IMG_SIZE)
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--data-kind", default="real", choices=["real", "smoke"],
                    help="'smoke' marks results from the tiny synthetic CI dataset")
    args = ap.parse_args()

    model = tf.keras.models.load_model(Path(args.model_dir) / f"freshness_{args.arch}.keras")
    _, _, test_ds, class_names, has_test = load_splits(args.data_dir, args.img_size)

    y_true, y_prob, n_imgs = [], [], 0
    t0 = time.time()
    for x, y in test_ds:
        y_prob.append(model.predict_on_batch(x)); y_true.append(y.numpy()); n_imgs += len(y)
    latency_ms = (time.time() - t0) / max(n_imgs, 1) * 1000
    y_true = np.concatenate(y_true); y_prob = np.concatenate(y_prob); y_pred = y_prob.argmax(1)

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(class_names)), zero_division=0)
    parsed = [config.parse_class(c) for c in class_names]
    fresh_t = np.array([parsed[i][1] == "fresh" for i in y_true])
    fresh_p = np.array([parsed[i][1] == "fresh" for i in y_pred])
    food_t = np.array([parsed[i][0] for i in y_true]); food_p = np.array([parsed[i][0] for i in y_pred])
    bp, br, bf, _ = precision_recall_fscore_support(~fresh_t, ~fresh_p, average="binary", zero_division=0)

    hist_path = Path(args.results_dir) / f"history_{args.arch}.json"
    hist = json.loads(hist_path.read_text()) if hist_path.exists() else {}

    out = {
        "arch": args.arch, "data_kind": args.data_kind, "separate_test_split": has_test,
        "n_test": int(n_imgs), "class_names": class_names,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p.mean()), "recall_macro": float(r.mean()),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(class_names)},
        "binary_spoiled": {"accuracy": float((fresh_t == fresh_p).mean()), "precision": float(bp),
                           "recall": float(br), "f1": float(bf)},
        "food_recognition_accuracy": float((food_t == food_p).mean()),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(class_names))).tolist(),
        "latency_ms_per_image": round(latency_ms, 2), "device": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
        "params": hist.get("params", int(model.count_params())), "train_time_s": hist.get("train_time_s"),
    }
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    dest = Path(args.results_dir) / f"cnn_metrics_{args.arch}.json"
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")}, indent=2))
    print(f"Saved {dest}")


if __name__ == "__main__":
    main()
