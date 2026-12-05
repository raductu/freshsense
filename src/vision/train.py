"""Train a freshness classifier (owner: Clara).

Examples:
    # full run on a GPU / Colab (recommended)
    python -m src.vision.train --arch mobilenetv2 --data-dir data/raw/fruits
    python -m src.vision.train --arch efficientnetb0 --data-dir data/raw/fruits

    # quick CPU check of the whole pipeline (no ImageNet download)
    python -m src.vision.train --arch mobilenetv2 --data-dir data/smoke --img-size 96 \
        --epochs 1 --fine-tune-epochs 0 --no-pretrained

Outputs:
    models/freshness_<arch>.keras           trained model
    models/freshness_<arch>_classes.json    class names (order of the softmax)
    results/history_<arch>.json             loss / accuracy per epoch (both stages)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import tensorflow as tf

from . import config
from .data import load_splits
from .models import build_model, compile_model, unfreeze_top


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=config.ARCHS, default="mobilenetv2")
    ap.add_argument("--data-dir", default="data/raw/fruits")
    ap.add_argument("--img-size", type=int, default=config.IMG_SIZE)
    ap.add_argument("--batch", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--epochs", type=int, default=config.HEAD_EPOCHS)
    ap.add_argument("--fine-tune-epochs", type=int, default=config.FINE_TUNE_EPOCHS)
    ap.add_argument("--no-pretrained", action="store_true", help="random init (smoke tests only)")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(config.SEED)
    train_ds, val_ds, _, class_names, _ = load_splits(args.data_dir, args.img_size, args.batch)
    model, backbone = build_model(args.arch, len(class_names), args.img_size, not args.no_pretrained)

    model_dir, res_dir = Path(args.model_dir), Path(args.results_dir)
    model_dir.mkdir(parents=True, exist_ok=True); res_dir.mkdir(parents=True, exist_ok=True)
    ckpt = model_dir / f"freshness_{args.arch}.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
    ]

    t0 = time.time()
    compile_model(model, config.HEAD_LR)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    history = {k: list(map(float, v)) for k, v in h1.history.items()}
    head_epochs = len(history["loss"])

    if args.fine_tune_epochs > 0:
        unfreeze_top(backbone, args.arch)
        compile_model(model, config.FINE_TUNE_LR)
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs + args.fine_tune_epochs,
                       initial_epoch=head_epochs, callbacks=callbacks)
        for k, v in h2.history.items():
            history.setdefault(k, []).extend(map(float, v))

    model.save(ckpt)
    (model_dir / f"freshness_{args.arch}_classes.json").write_text(json.dumps(class_names))
    history["head_epochs"] = head_epochs
    history["train_time_s"] = round(time.time() - t0, 1)
    history["pretrained"] = not args.no_pretrained
    history["params"] = int(model.count_params())
    (res_dir / f"history_{args.arch}.json").write_text(json.dumps(history, indent=2))
    print(f"Saved {ckpt} ({history['train_time_s']} s)")


if __name__ == "__main__":
    main()
