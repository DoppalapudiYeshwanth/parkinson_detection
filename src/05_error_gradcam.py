"""05_error_gradcam.py — Error analysis for all models + Grad-CAM for the best model.

Grad-CAM utilities here (`find_last_conv`, `make_gradcam`, `overlay_heatmap`, `load_display_image`)
are reused by app.py.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
ART_DIR = ROOT / "artifacts"
MANIFEST = ART_DIR / "clean_manifest.csv"
COMPARISON = ART_DIR / "model_comparison.csv"


def _load(name: str, file: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pipeline = _load("pipeline", "02_pipeline.py")

MODEL_MODES = {"CNN": "scratch", "VGG16": "vgg16", "ResNet50": "resnet50"}
CLASS_NAMES = {0: "Healthy", 1: "Parkinson"}
THRESHOLD = 0.5
N_CAM_EACH = 3
SEED = 42


# ----------------------------------------------------------------------------- model selection / io
def select_best_model(comparison_path: Path = COMPARISON) -> str:
    """Highest recall (tie-break F1) among non-degenerate models (specificity > 0, AUC > 0.5)."""
    df = pd.read_csv(comparison_path)
    ok = df[(df["specificity"] > 0) & (df["recall"] > 0) & (df["auc"] > 0.5)]
    if ok.empty:
        return str(df.sort_values("auc", ascending=False).iloc[0]["model"])
    return str(ok.sort_values(["recall", "f1"], ascending=False).iloc[0]["model"])


def load_model(name: str) -> tf.keras.Model:
    path = ART_DIR / f"{name}_best.keras"
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    return tf.keras.models.load_model(path, compile=False)


def load_display_image(path: str | Path) -> np.ndarray:
    """(224,224,3) float32 in [0,1] — same decode/resize as the model input, without normalization."""
    img, _ = pipeline.load_image(tf.constant(str(path)), tf.constant(0))
    return (img / 255.0).numpy()


def predict_split(model: tf.keras.Model, mode: str, split: str = "test") -> pd.DataFrame:
    """Predictions for an unshuffled split, aligned with manifest order."""
    _, val_ds, test_ds, _ = pipeline.get_datasets(MANIFEST, mode=mode)
    ds = test_ds if split == "test" else val_ds
    df = pipeline.load_manifest(MANIFEST)
    df = df[df["split"] == split].reset_index(drop=True)
    df["prob"] = model.predict(ds, verbose=0).ravel()
    df["y_pred"] = (df["prob"] >= THRESHOLD).astype(int)
    df["confidence"] = np.where(df["y_pred"] == 1, df["prob"], 1.0 - df["prob"])
    return df


# ----------------------------------------------------------------------------- 2. error grids
def save_error_grid(name: str, preds: pd.DataFrame, out: Path, ncols: int = 4) -> int:
    err = preds[preds["y_pred"] != preds["y"]].reset_index(drop=True)
    n = len(err)
    if n == 0:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, f"{name}: no misclassified test images ({len(preds)} total)",
                ha="center", va="center", fontsize=12)
        ax.axis("off")
    else:
        nrows = math.ceil(n / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.6 * nrows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (_, r) in zip(axes.flat, err.iterrows()):
            ax.imshow(load_display_image(r["abs_path"]))
            kind = "FN" if r["y"] == 1 else "FP"
            ax.set_title(f"{kind} | Pred: {CLASS_NAMES[r['y_pred']]} ({r['confidence']:.2f})\n"
                         f"Actual: {CLASS_NAMES[r['y']]} | P(PD)={r['prob']:.2f}",
                         fontsize=8, color="crimson")
    fig.suptitle(f"{name} — misclassified test images: {n}/{len(preds)}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return n


# ----------------------------------------------------------------------------- 3. Grad-CAM
def _find_base(model: tf.keras.Model) -> tf.keras.Model | None:
    """Nested backbone (VGG16/ResNet50) if present."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            return layer
    return None


def find_last_conv(model: tf.keras.Model) -> tuple[tf.keras.Model, str]:
    """Return (container, layer_name) of the last Conv2D, searching inside a nested base if any."""
    container = _find_base(model) or model
    for layer in reversed(container.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return container, layer.name
    raise ValueError(f"No Conv2D layer found in {model.name}")


def _forward_with_conv(model: tf.keras.Model, x: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Forward pass in inference mode returning (last_conv_activations, sigmoid_output)."""
    base = _find_base(model)
    if base is None:  # Sequential CNN: walk layers, capture last Conv2D output
        _, conv_name = find_last_conv(model)
        conv_out, h = None, x
        for layer in model.layers:
            h = layer(h, training=False)
            if layer.name == conv_name:
                conv_out = h
        return conv_out, h

    # Transfer: sub-model over the backbone graph gives both tensors from one call,
    # so gradients flow conv_out -> base_out -> head.
    _, conv_name = find_last_conv(model)
    feat = tf.keras.Model(base.inputs, [base.get_layer(conv_name).output, base.output])
    conv_out, h = feat(x, training=False)
    for layer in model.layers[model.layers.index(base) + 1:]:
        h = layer(h, training=False)
    return conv_out, h


def make_gradcam(model: tf.keras.Model, x: tf.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, float]:
    """Grad-CAM for a single preprocessed image batch x: (1,224,224,3).

    class_idx: 1 explains P(parkinson), 0 explains P(healthy)=1-p; None -> predicted class.
    Returns (heatmap[h,w] in [0,1], prob_parkinson).
    """
    x = tf.convert_to_tensor(x, tf.float32)
    with tf.GradientTape() as tape:
        conv_out, prob = _forward_with_conv(model, x)
        p = prob[:, 0]
        if class_idx is None:
            class_idx = int(float(p[0]) >= THRESHOLD)
        score = p if class_idx == 1 else 1.0 - p
    grads = tape.gradient(score, conv_out)                       # (1,h,w,c)
    weights = tf.reduce_mean(grads, axis=(1, 2))                 # (1,c)
    cam = tf.nn.relu(tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy(), float(p[0])


def overlay_heatmap(img01: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend jet-coloured CAM (resized to image) over an RGB [0,1] image. Returns RGB [0,1]."""
    h, w = img01.shape[:2]
    cam_r = tf.image.resize(cam[..., None], (h, w), method="bilinear").numpy()[..., 0]
    heat = matplotlib.colormaps["jet"](np.clip(cam_r, 0, 1))[..., :3]
    return np.clip((1 - alpha) * img01 + alpha * heat, 0, 1)


def pick_cam_samples(preds: pd.DataFrame, n_each: int = N_CAM_EACH) -> pd.DataFrame:
    """3 TPs + 3 FNs; if fewer FNs exist, fill with TNs, then FPs."""
    cat = np.select(
        [(preds.y == 1) & (preds.y_pred == 1), (preds.y == 1) & (preds.y_pred == 0),
         (preds.y == 0) & (preds.y_pred == 0)], ["TP", "FN", "TN"], default="FP")
    p = preds.assign(category=cat)
    tp = p[p.category == "TP"].sort_values("prob", ascending=False).head(n_each)
    rest = pd.concat([p[p.category == c] for c in ("FN", "TN", "FP")]).head(n_each)
    return pd.concat([tp, rest]).reset_index(drop=True)


def save_gradcam_grid(name: str, model: tf.keras.Model, preds: pd.DataFrame, out: Path) -> None:
    mode = MODEL_MODES[name]
    sel = pick_cam_samples(preds)
    container, conv_name = find_last_conv(model)
    n = len(sel)
    fig, axes = plt.subplots(2, max(n, 1), figsize=(3.2 * max(n, 1), 6.8), squeeze=False)
    for i, r in sel.iterrows():
        x, _ = pipeline.preprocess(tf.constant(r["abs_path"]), tf.constant(0), mode)
        cam, p = make_gradcam(model, x[None, ...])
        img = load_display_image(r["abs_path"])
        axes[0, i].imshow(img)
        axes[0, i].set_title(f"{r['category']} | Actual: {CLASS_NAMES[r['y']]}", fontsize=9)
        axes[1, i].imshow(overlay_heatmap(img, cam))
        axes[1, i].set_title(f"Pred: {CLASS_NAMES[int(p >= THRESHOLD)]} | P(PD)={p:.2f}", fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    fig.suptitle(f"Grad-CAM — {name} (layer: {container.name}/{conv_name})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------- 4. report
def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return max(0.0, c - h), min(1.0, c + h)


def print_report(best: str, preds: pd.DataFrame, n_errors: dict[str, int]) -> None:
    n = len(preds)
    pos = int((preds.y == 1).sum())
    tp = int(((preds.y == 1) & (preds.y_pred == 1)).sum())
    correct = int((preds.y == preds.y_pred).sum())
    acc_lo, acc_hi = wilson_ci(correct, n)
    rec_lo, rec_hi = wilson_ci(tp, pos)
    bar = "=" * 72
    print(f"\n{bar}\nCLINICAL DISCLAIMER & LIMITATIONS REPORT\n{bar}")
    print(f"Best model (recall, tie-break F1): {best}")
    print(f"Test set: {n} images ({pos} parkinson / {n - pos} healthy)")
    print(f"  Accuracy {correct}/{n} = {correct / n:.3f}  (95% Wilson CI {acc_lo:.2f}–{acc_hi:.2f})")
    print(f"  Recall   {tp}/{pos} = {tp / max(pos, 1):.3f}  (95% Wilson CI {rec_lo:.2f}–{rec_hi:.2f})")
    print("  Misclassified per model: " + ", ".join(f"{k}={v}" for k, v in n_errors.items()))
    print(f"""
- RESEARCH PROTOTYPE ONLY. Not a medical device; not validated for diagnosis or screening.
  Outputs must not replace assessment by a qualified neurologist.
- Small data: {n} test images means one image shifts accuracy by ~{1 / n:.1%}; the wide CIs above
  show model ranking is not statistically reliable. Differences between models may be noise.
- Single fixed split: results depend on which images landed in test. Recommended next step:
  stratified 5-fold (or repeated) cross-validation over train+valid, reporting mean ± std,
  with a held-out test set touched once; prefer patient-level splits if subject IDs exist.
- Dataset bias: source, drawing device, demographics and disease stage are undocumented;
  external validation on an independent cohort is required before any clinical claim.
- Grad-CAM shows where the model looked, not why; attention on background/borders indicates
  shortcut learning and should be investigated.
- Threshold 0.5 is uncalibrated; for screening, tune it on validation data for target sensitivity.
{bar}""")


# ----------------------------------------------------------------------------- main
def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    best = select_best_model()
    print(f"[best] {best}")

    n_errors, best_preds, best_model = {}, None, None
    for name, mode in MODEL_MODES.items():
        if not (ART_DIR / f"{name}_best.keras").exists():
            print(f"[skip] {name}: checkpoint not found")
            continue
        model = load_model(name)
        preds = predict_split(model, mode)
        n_errors[name] = save_error_grid(name, preds, ART_DIR / f"errors_{name}.png")
        print(f"[errors] {name}: {n_errors[name]}/{len(preds)} misclassified -> errors_{name}.png")
        if name == best:
            best_preds, best_model = preds, model

    if best_model is None:
        sys.exit(f"[gradcam] best model {best} could not be loaded")
    container, conv = find_last_conv(best_model)
    print(f"[gradcam] target layer: {container.name}/{conv}")
    save_gradcam_grid(best, best_model, best_preds, ART_DIR / "gradcam_best_model.png")
    print(f"[gradcam] saved {ART_DIR / 'gradcam_best_model.png'}")
    print_report(best, best_preds, n_errors)


if __name__ == "__main__":
    main()
