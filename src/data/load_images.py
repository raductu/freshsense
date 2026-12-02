"""Chargement des images pretraitees pour l'entrainement (partie 2, Vision).

A utiliser apres prepare_images.py. Exemple (Colab, TensorFlow/Keras) :

    from src.data.load_images import make_datasets
    train_ds, val_ds, test_ds, class_names = make_datasets("data/processed", backbone="mobilenet_v2")

Normalisation selon la documentation Keras :
* MobileNetV2 : keras.applications.mobilenet_v2.preprocess_input attend des pixels
  dans [0, 255] et les ramene dans [-1, 1]
  (https://keras.io/api/applications/mobilenet/mobilenet_preprocessing/).
* EfficientNet (Keras) : la normalisation est incluse dans le modele, preprocess_input
  ne fait rien ; on donne donc les pixels bruts [0, 255]
  (https://keras.io/api/applications/efficientnet/efficientnet_preprocessing/).

L'augmentation (retournement, rotation, zoom, contraste) n'est appliquee qu'au jeu
d'entrainement, jamais a val/test.
"""
from __future__ import annotations

from pathlib import Path


def make_datasets(root: str | Path, backbone: str = "mobilenet_v2", size: int = 224,
                  batch_size: int = 32, seed: int = 42, augment: bool = True):
    import tensorflow as tf
    from tensorflow import keras

    root = Path(root)
    common = dict(image_size=(size, size), batch_size=batch_size, label_mode="int", seed=seed)
    train = keras.utils.image_dataset_from_directory(root / "train", shuffle=True, **common)
    val = keras.utils.image_dataset_from_directory(root / "val", shuffle=False, **common)
    test = keras.utils.image_dataset_from_directory(root / "test", shuffle=False, **common)
    class_names = train.class_names

    if backbone == "mobilenet_v2":
        prep = keras.applications.mobilenet_v2.preprocess_input
    elif backbone.startswith("efficientnet"):
        prep = lambda x: x  # normalisation integree au modele Keras
    else:
        raise ValueError(f"backbone inconnu : {backbone}")

    aug = keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.1),
        keras.layers.RandomZoom(0.1),
        keras.layers.RandomContrast(0.1),
    ], name="augmentation")

    AUTOTUNE = tf.data.AUTOTUNE
    if augment:
        train = train.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
    train = train.map(lambda x, y: (prep(x), y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    val = val.map(lambda x, y: (prep(x), y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    test = test.map(lambda x, y: (prep(x), y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    return train, val, test, class_names
