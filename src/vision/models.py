"""Transfer-learning CNNs: MobileNetV2 and EfficientNetB0 (owner: Clara).

Both backbones are pre-trained on ImageNet. We remove the original 1000-class
top, add GlobalAveragePooling -> Dropout(0.3) -> Dense(n_classes, softmax) and
train in two stages (frozen backbone, then fine-tuning of the top layers).
"""
from __future__ import annotations

import tensorflow as tf

from . import config
from .data import augmentation


def build_model(arch: str, n_classes: int, img_size: int = config.IMG_SIZE, pretrained: bool = True):
    weights = "imagenet" if pretrained else None
    shape = (img_size, img_size, 3)
    if arch == "mobilenetv2":
        backbone = tf.keras.applications.MobileNetV2(include_top=False, weights=weights, input_shape=shape)
        preprocess = tf.keras.layers.Rescaling(1 / 127.5, offset=-1, name="preprocess")  # [-1, 1]
    elif arch == "efficientnetb0":
        backbone = tf.keras.applications.EfficientNetB0(include_top=False, weights=weights, input_shape=shape)
        preprocess = None  # EfficientNet rescales internally, expects raw [0, 255]
    else:
        raise ValueError(f"unknown arch {arch!r}, choose from {config.ARCHS}")

    backbone.trainable = False
    inputs = tf.keras.Input(shape=shape)
    x = augmentation()(inputs)
    if preprocess is not None:
        x = preprocess(x)
    x = backbone(x, training=False)  # keep BatchNorm in inference mode while fine-tuning
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name=f"freshsense_{arch}")
    return model, backbone


def compile_model(model, lr: float):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def unfreeze_top(backbone, arch: str):
    backbone.trainable = True
    for layer in backbone.layers[: config.FINE_TUNE_AT[arch]]:
        layer.trainable = False
