"""Image data loading for the CNN freshness classifier (owner: Clara).

Expected layout (Kalluri "Fruits fresh and rotten for classification"):

    data/raw/fruits/
        train/  freshapples/ freshbanana/ freshoranges/ rottenapples/ rottenbanana/ rottenoranges/
        test/   (same 6 folders)

Any folder-per-class dataset works; class names are parsed by config.parse_class.
Preprocessing: resize to 224x224, model-specific normalisation is applied *inside*
the model (preprocess layer), augmentation (flip / rotation / zoom / contrast) is
applied only during training.
"""
from __future__ import annotations

from pathlib import Path

import tensorflow as tf

from . import config


def load_splits(data_dir: str, img_size: int = config.IMG_SIZE, batch: int = config.BATCH_SIZE):
    root = Path(data_dir)
    train_dir = root / "train" if (root / "train").is_dir() else root
    test_dir = root / "test" if (root / "test").is_dir() else None

    common = dict(image_size=(img_size, img_size), batch_size=batch, label_mode="int", seed=config.SEED)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, validation_split=config.VAL_SPLIT, subset="training", shuffle=True, **common)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, validation_split=config.VAL_SPLIT, subset="validation", shuffle=False, **common)
    if test_dir is not None:
        test_ds = tf.keras.utils.image_dataset_from_directory(test_dir, shuffle=False, **common)
    else:  # no separate test folder: reuse validation (documented in the results JSON)
        test_ds = val_ds
    class_names = train_ds.class_names

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)
    test_ds = test_ds.prefetch(autotune)
    return train_ds, val_ds, test_ds, class_names, test_dir is not None


def augmentation() -> tf.keras.Sequential:
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.15),
    ], name="augmentation")
