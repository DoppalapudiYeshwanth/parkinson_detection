"""02_pipeline.py — tf.data input pipeline: label mapping, class weights, preprocessing,
train-only augmentation, and a sanity-check grid.

Order of ops (train):  load[0,255] -> cache -> shuffle -> augment[0,255] -> normalize(mode) -> batch -> prefetch
Augmenting in raw [0,255] space BEFORE mode-specific normalization keeps ranges valid for
every mode (scratch / vgg16 / resnet50) with a single clip to [0,255].
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

# ----------------------------------------------------------------------------- config
ROOT = Path(__file__).resolve().parents[1]
ART_DIR = ROOT / "artifacts"
MANIFEST = ART_DIR / "clean_manifest.csv"

LABEL_MAP = {"healthy": 0, "parkinson": 1}
IDX_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}
IMG_SIZE = (224, 224)
INPUT_SHAPE = (*IMG_SIZE, 3)
MODES = ("scratch", "vgg16", "resnet50")
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE

# Augmentation hyper-params
ROT_DEG = 10
ZOOM = 0.1
SHIFT = 0.1
BRIGHTNESS_DELTA = 0.1          # fraction of full range -> 0.1 * 255 in raw space
CONTRAST_RANGE = (0.9, 1.1)

# Built once (stateful RNG layers must not be re-created per call). fill_mode="nearest"
# avoids mirrored stroke artefacts that "reflect" produces on line drawings.
_geo_aug = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal", seed=SEED),
        tf.keras.layers.RandomRotation(ROT_DEG / 360.0, fill_mode="nearest", seed=SEED),
        tf.keras.layers.RandomZoom(ZOOM, fill_mode="nearest", seed=SEED),
        tf.keras.layers.RandomTranslation(SHIFT, SHIFT, fill_mode="nearest", seed=SEED),
    ],
    name="geometric_aug",
)


# ----------------------------------------------------------------------------- labels / weights
def load_manifest(manifest_path: str | Path = MANIFEST) -> pd.DataFrame:
    """Read manifest, resolve paths to absolute, add integer `y` column."""
    df = pd.read_csv(manifest_path)
    unknown = set(df["label"]) - set(LABEL_MAP)
    if unknown:
        raise ValueError(f"Unknown labels in manifest: {unknown}")
    df["abs_path"] = df["path"].map(lambda p: str(p if Path(p).is_absolute() else ROOT / p))
    df["y"] = df["label"].map(LABEL_MAP).astype("int32")
    return df


def compute_class_weights(y_train: np.ndarray) -> dict[int, float]:
    """Balanced weights: n_samples / (n_classes * count_c)."""
    classes = np.array(sorted(LABEL_MAP.values()))
    w = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return {int(c): float(wi) for c, wi in zip(classes, w)}


# ----------------------------------------------------------------------------- preprocessing
def load_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Decode -> RGB -> resize(224,224) -> float32 in [0,255]."""
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE, method="bilinear", antialias=True)
    img = tf.clip_by_value(tf.cast(img, tf.float32), 0.0, 255.0)
    return img, label


def normalize(img: tf.Tensor, label: tf.Tensor, mode: str = "scratch") -> tuple[tf.Tensor, tf.Tensor]:
    """Mode-specific normalization of a [0,255] float32 image."""
    if mode == "scratch":
        img = img / 255.0
    elif mode == "vgg16":
        img = tf.keras.applications.vgg16.preprocess_input(img)       # RGB->BGR, ImageNet mean-sub
    elif mode == "resnet50":
        img = tf.keras.applications.resnet50.preprocess_input(img)    # RGB->BGR, ImageNet mean-sub
    else:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return img, label


def preprocess(path: tf.Tensor, label: tf.Tensor, mode: str = "scratch") -> tuple[tf.Tensor, tf.Tensor]:
    """Full non-augmented path: load + normalize. Output (224,224,3) float32."""
    img, label = load_image(path, label)
    return normalize(img, label, mode)


def augment(img: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Train-only augmentation on [0,255] float32 images (unbatched (H,W,3) or batched (B,H,W,3)).

    Output is clipped back to [0,255] so any subsequent `normalize(mode)` stays valid.
    """
    img = _geo_aug(img, training=True)
    img = tf.image.random_brightness(img, max_delta=BRIGHTNESS_DELTA * 255.0)
    img = tf.image.random_contrast(img, *CONTRAST_RANGE)
    img = tf.clip_by_value(img, 0.0, 255.0)
    return img, label


# ----------------------------------------------------------------------------- datasets
def _base_ds(df: pd.DataFrame) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((df["abs_path"].to_numpy(), df["y"].to_numpy()))
    return ds.map(load_image, num_parallel_calls=AUTOTUNE)


def get_datasets(
    manifest_path: str | Path = MANIFEST,
    mode: str = "scratch",
    batch_size: int = 16,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, dict[int, float]]:
    """Return (train_ds, val_ds, test_ds, class_weights).

    Element spec: images (None,224,224,3) float32, labels (None,) int32.
    Only train is shuffled + augmented; val/test keep manifest order (deterministic eval).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    df = load_manifest(manifest_path)
    splits = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "valid", "test")}
    for s, d in splits.items():
        if d.empty:
            raise ValueError(f"Split {s!r} is empty in {manifest_path}")

    class_weights = compute_class_weights(splits["train"]["y"].to_numpy())
    norm = lambda x, y: normalize(x, y, mode)  # noqa: E731

    train_ds = (
        _base_ds(splits["train"])
        .cache()                                                   # cache decoded raw images, pre-augment
        .shuffle(len(splits["train"]), seed=SEED, reshuffle_each_iteration=True)
        .map(augment, num_parallel_calls=AUTOTUNE)
        .map(norm, num_parallel_calls=AUTOTUNE)
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    def _eval_ds(d: pd.DataFrame) -> tf.data.Dataset:
        return _base_ds(d).map(norm, num_parallel_calls=AUTOTUNE).cache().batch(batch_size).prefetch(AUTOTUNE)

    return train_ds, _eval_ds(splits["valid"]), _eval_ds(splits["test"]), class_weights


def get_eval_labels(manifest_path: str | Path = MANIFEST, split: str = "test") -> np.ndarray:
    """Ground-truth y for val/test in the exact order the (unshuffled) dataset yields them."""
    df = load_manifest(manifest_path)
    return df.loc[df["split"] == split, "y"].to_numpy()


# ----------------------------------------------------------------------------- sanity check
def save_aug_grid(manifest_path: str | Path = MANIFEST, out: Path = ART_DIR / "aug_sanity_check.png") -> None:
    df = load_manifest(manifest_path)
    row = df[df["split"] == "train"].sample(1, random_state=SEED).iloc[0]
    img, _ = load_image(tf.constant(row["abs_path"]), tf.constant(row["y"]))

    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for i, ax in enumerate(axes.flat):
        aug, _ = augment(img, row["y"])
        aug, _ = normalize(aug, row["y"], "scratch")
        a = aug.numpy()
        assert a.min() >= 0.0 and a.max() <= 1.0, "scratch range violated"
        ax.imshow(a)
        ax.set_title(f"aug #{i + 1}  [{a.min():.2f}, {a.max():.2f}]", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{row['label']} — {Path(row['path']).name}", fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[aug] saved {out}")


if __name__ == "__main__":
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    train_ds, val_ds, test_ds, cw = get_datasets(mode="scratch")
    print("[pipeline] class_weights:", cw)
    print("[pipeline] element_spec:", train_ds.element_spec)
    xb, yb = next(iter(train_ds))
    print(f"[pipeline] train batch x{tuple(xb.shape)} {xb.dtype} range=[{float(tf.reduce_min(xb)):.3f}, "
          f"{float(tf.reduce_max(xb)):.3f}]  y{tuple(yb.shape)} {yb.dtype}")

    save_aug_grid()
