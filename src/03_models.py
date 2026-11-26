"""03_models.py — Model factories: custom CNN (from scratch) and frozen-backbone transfer models."""
from __future__ import annotations

import tensorflow as tf

INPUT_SHAPE = (224, 224, 3)
BACKBONES = {
    "VGG16": tf.keras.applications.VGG16,
    "ResNet50": tf.keras.applications.ResNet50,
}


def build_cnn(input_shape: tuple[int, int, int] = INPUT_SHAPE) -> tf.keras.Model:
    """3x[Conv-BN-Pool] -> GAP -> Dropout -> Dense(64) -> Dense(1, sigmoid). Expects inputs in [0,1]."""
    layers = [tf.keras.layers.Input(shape=input_shape)]
    for filters in (32, 64, 128):
        layers += [
            tf.keras.layers.Conv2D(filters, 3, activation="relu"),
            # momentum=0.9 (default 0.99): with ~9 steps/epoch the default leaves moving
            # mean/var near init, so eval-mode predictions collapse to one class.
            tf.keras.layers.BatchNormalization(momentum=0.9),
            tf.keras.layers.MaxPooling2D(2),
        ]
    layers += [
        # GAP instead of Flatten: Flatten -> Dense(64) had 5.5M params and never fit
        # ~143 training images; GAP leaves ~8K params in the head.
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ]
    return tf.keras.Sequential(layers, name="CNN")


def build_transfer(
    base_name: str,
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    weights: str | None = "imagenet",
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Frozen ImageNet backbone -> GAP -> Dropout -> Dense(1, sigmoid). Returns (model, base).

    `base(x, training=False)` pins BatchNorm to inference mode even after unfreezing for fine-tuning.
    Inputs must already be preprocessed with the matching `preprocess_input` (done in 02_pipeline).
    """
    if base_name not in BACKBONES:
        raise ValueError(f"base_name must be one of {list(BACKBONES)}, got {base_name!r}")
    base = BACKBONES[base_name](weights=weights, include_top=False, input_shape=input_shape)
    base.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs, name=base_name), base


if __name__ == "__main__":
    build_cnn().summary()
    for name in BACKBONES:
        m, b = build_transfer(name, weights=None)
        print(f"{name}: total={m.count_params():,}  base_layers={len(b.layers)}")
