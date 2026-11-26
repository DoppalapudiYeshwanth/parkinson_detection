"""04_train_eval.py — Train CNN / VGG16 / ResNet50, evaluate on test, save comparison + plots.

Usage:
    python src/04_train_eval.py                      # full run (all models)
    python src/04_train_eval.py --models CNN VGG16   # subset
    python src/04_train_eval.py --quick              # 1 epoch per phase smoke test
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
ART_DIR = ROOT / "artifacts"
MANIFEST = ART_DIR / "clean_manifest.csv"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, SRC / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pipeline = _load("pipeline", "02_pipeline.py")
models = _load("models", "03_models.py")

SEED = 42
BATCH_SIZE = 16
THRESHOLD = 0.5
# NOTE: VGG16 (include_top=False) has only 19 layers -> 20 unfreezes the ENTIRE backbone (~14.7M params).
# Set "VGG16": 4 to fine-tune block5 only. ResNet50 has 175 layers -> 20 ≈ last part of conv5_block3.
FINE_TUNE_LAST_N = {"VGG16": 20, "ResNet50": 20}
MODEL_SPECS = {          # name -> (pipeline mode, kind)
    "CNN": ("scratch", "scratch"),
    "VGG16": ("vgg16", "transfer"),
    "ResNet50": ("resnet50", "transfer"),
}
EPOCHS = {"scratch": 60, "phase1": 15, "phase2": 15}
LR = {"scratch": 3e-4, "phase1": 1e-3, "phase2": 1e-5}   # scratch 1e-3 diverged (loss 9.1 at epoch 1)
PATIENCE = {"scratch": 15, "transfer": 5}                 # from-scratch CNN needs longer to settle

# A model is "degenerate" if it predicts a single class (or ranks worse than chance);
# it must never win the recall-based selection.
MIN_SPECIFICITY = 0.0
MIN_AUC = 0.5


def select_best(df: pd.DataFrame) -> str:
    """Highest recall (tie-break F1) among non-degenerate models; falls back to AUC if none qualify."""
    ok = df[(df["specificity"] > MIN_SPECIFICITY) & (df["recall"] > 0) & (df["auc"] > MIN_AUC)]
    if ok.empty:
        print("[results] WARNING: every model is degenerate; falling back to highest AUC")
        return str(df.sort_values("auc", ascending=False).index[0])
    dropped = sorted(set(df.index) - set(ok.index))
    if dropped:
        print(f"[results] Excluded degenerate model(s) from selection: {dropped}")
    return str(ok.sort_values(["recall", "f1"], ascending=False).index[0])

sns.set_theme(style="whitegrid")


# ----------------------------------------------------------------------------- training utils
def make_optimizer(lr: float) -> tf.keras.optimizers.Optimizer:
    """Adam; uses the legacy implementation on Apple Silicon with Keras 2 (new one is slow on M-series)."""
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            return tf.keras.optimizers.legacy.Adam(learning_rate=lr)
        except (AttributeError, ImportError, ValueError):
            pass  # Keras 3: legacy optimizers removed
    return tf.keras.optimizers.Adam(learning_rate=lr)


def compile_model(model: tf.keras.Model, lr: float) -> None:
    model.compile(optimizer=make_optimizer(lr), loss="binary_crossentropy", metrics=["accuracy"])


def make_callbacks(model_name: str, best_so_far: float | None = None, patience: int = 5) -> list[tf.keras.callbacks.Callback]:
    """Fresh callbacks per fit() call. `best_so_far` stops phase 2 overwriting a better phase-1 checkpoint."""
    ckpt_kwargs = {"initial_value_threshold": best_so_far} if best_so_far is not None else {}
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(
            str(ART_DIR / f"{model_name}_best.keras"), monitor="val_loss",
            save_best_only=True, verbose=1, **ckpt_kwargs),
    ]


def _merge_histories(*hists: dict[str, list[float]]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for h in hists:
        for k in ("loss", "accuracy", "val_loss", "val_accuracy"):
            out.setdefault(k, []).extend(h.get(k, []))
    return out


def unfreeze_for_finetune(base: tf.keras.Model, last_n: int = 20) -> int:
    """Unfreeze last `last_n` layers of `base`, keep all BatchNorm frozen. Returns #trainable layers."""
    base.trainable = True
    for layer in base.layers[:-last_n]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    return sum(l.trainable for l in base.layers)


def train_scratch(name: str, train_ds, val_ds, cw, epochs: int) -> tuple[tf.keras.Model, dict, float, int]:
    model = models.build_cnn()
    compile_model(model, LR["scratch"])
    t0 = time.perf_counter()
    h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=cw,
                  callbacks=make_callbacks(name, patience=PATIENCE["scratch"]), verbose=2)
    return model, _merge_histories(h.history), time.perf_counter() - t0, 0


def train_transfer(name: str, train_ds, val_ds, cw, ep1: int, ep2: int) -> tuple[tf.keras.Model, dict, float, int]:
    model, base = models.build_transfer(name)
    t0 = time.perf_counter()

    # Phase 1 — frozen backbone, train head only.
    compile_model(model, LR["phase1"])
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=ep1, class_weight=cw,
                   callbacks=make_callbacks(name), verbose=2)
    best_p1 = float(np.min(h1.history["val_loss"]))
    n_p1 = len(h1.history["loss"])

    # Phase 2 — fine-tune last N layers (BN frozen), low LR. Must recompile after trainable changes.
    n_tr = unfreeze_for_finetune(base, FINE_TUNE_LAST_N.get(name, 20))
    print(f"[{name}] phase 2: {n_tr} trainable base layers, "
          f"{sum(np.prod(w.shape) for w in model.trainable_weights):,} trainable params")
    compile_model(model, LR["phase2"])
    h2 = model.fit(train_ds, validation_data=val_ds, initial_epoch=n_p1, epochs=n_p1 + ep2,
                   class_weight=cw, callbacks=make_callbacks(name, best_so_far=best_p1), verbose=2)
    return model, _merge_histories(h1.history, h2.history), time.perf_counter() - t0, n_p1


# ----------------------------------------------------------------------------- evaluation
def evaluate(model: tf.keras.Model, test_ds, y_true: np.ndarray) -> dict:
    y_prob = model.predict(test_ds, verbose=0).ravel()
    if len(y_prob) != len(y_true):
        raise RuntimeError(f"Prediction/label length mismatch: {len(y_prob)} vs {len(y_true)}")
    y_pred = (y_prob >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan"),
        "y_prob": y_prob, "y_pred": y_pred, "cm": np.array([[tn, fp], [fn, tp]]),
    }


# ----------------------------------------------------------------------------- plots
def plot_grouped_bar(df: pd.DataFrame, out: Path) -> None:
    long = df.reset_index().melt(id_vars="model", value_vars=["accuracy", "precision", "recall", "f1"],
                                 var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=long, x="metric", y="score", hue="model", ax=ax, palette="Set2")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    ax.set(ylim=(0, 1.08), title="Test-set metrics by model", xlabel="", ylabel="score")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusion(results: dict, out: Path) -> None:
    names = list(results)
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.3), squeeze=False)
    ticks = [pipeline.IDX_TO_LABEL[i] for i in (0, 1)]
    for ax, n in zip(axes[0], names):
        sns.heatmap(results[n]["cm"], annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=ticks, yticklabels=ticks, ax=ax)
        ax.set(title=f"{n} (recall={results[n]['recall']:.2f})", xlabel="Predicted", ylabel="True")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_roc(results: dict, y_true: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for n, r in results.items():
        fpr, tpr, _ = roc_curve(y_true[n], r["y_prob"])
        ax.plot(fpr, tpr, lw=2, label=f"{n} (AUC={r['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance (AUC=0.500)")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate", ylabel="True positive rate",
           title="ROC curves — test set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_training_curves(histories: dict, boundaries: dict, out: Path) -> None:
    names = list(histories)
    fig, axes = plt.subplots(2, len(names), figsize=(5.5 * len(names), 8), squeeze=False)
    for c, n in enumerate(names):
        h = histories[n]
        ep = np.arange(1, len(h["loss"]) + 1)
        for r, (key, label) in enumerate((("loss", "Loss"), ("accuracy", "Accuracy"))):
            ax = axes[r, c]
            ax.plot(ep, h[key], "o-", ms=3, label="train")
            ax.plot(ep, h[f"val_{key}"], "o-", ms=3, label="val")
            if boundaries.get(n):
                ax.axvline(boundaries[n] + 0.5, color="grey", ls="--", lw=1, label="fine-tune start")
            ax.set(title=f"{n} — {label}", xlabel="epoch", ylabel=label.lower())
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main(model_names: list[str], quick: bool = False) -> pd.DataFrame:
    tf.keras.utils.set_random_seed(SEED)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    ep = {k: 1 for k in EPOCHS} if quick else EPOCHS

    results, histories, boundaries, y_true, rows = {}, {}, {}, {}, []
    for name in model_names:
        mode, kind = MODEL_SPECS[name]
        print(f"\n{'=' * 70}\n[{name}] mode={mode}\n{'=' * 70}")
        train_ds, val_ds, test_ds, cw = pipeline.get_datasets(MANIFEST, mode=mode, batch_size=BATCH_SIZE)
        print(f"[{name}] class_weights={cw}")

        if kind == "scratch":
            model, hist, t, b = train_scratch(name, train_ds, val_ds, cw, ep["scratch"])
        else:
            model, hist, t, b = train_transfer(name, train_ds, val_ds, cw, ep["phase1"], ep["phase2"])

        # Evaluate the global-best checkpoint (best val_loss across both phases).
        ckpt = ART_DIR / f"{name}_best.keras"
        if ckpt.exists():
            model = tf.keras.models.load_model(ckpt)
        y_true[name] = pipeline.get_eval_labels(MANIFEST, split="test")
        r = evaluate(model, test_ds, y_true[name])
        results[name], histories[name], boundaries[name] = r, hist, b
        rows.append({"model": name, **{k: r[k] for k in
                     ("accuracy", "precision", "recall", "f1", "specificity", "auc")},
                     "params": int(model.count_params()), "train_time": round(t, 2),
                     "epochs_run": len(hist["loss"])})
        tf.keras.backend.clear_session()

    df = pd.DataFrame(rows).set_index("model")
    df.to_csv(ART_DIR / "model_comparison.csv")
    print("\n[results] Test-set comparison:")
    print(df.round(3).to_string())

    best = select_best(df)
    print(f"\n[results] best_model = {best} (highest recall among non-degenerate models, tie-break f1)")
    (ART_DIR / "best_model.json").write_text(json.dumps({
        "best_model": best, "mode": MODEL_SPECS[best][0],
        "checkpoint": f"artifacts/{best}_best.keras", "threshold": THRESHOLD,
        "metrics": {k: float(v) for k, v in df.loc[best].items()},
    }, indent=2))

    plot_grouped_bar(df, ART_DIR / "eval_grouped_bar.png")
    plot_confusion(results, ART_DIR / "eval_confusion_matrices.png")
    plot_roc(results, y_true, ART_DIR / "eval_roc_curves.png")
    plot_training_curves(histories, boundaries, ART_DIR / "eval_training_curves.png")
    print(f"[done] artifacts written to {ART_DIR}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODEL_SPECS), choices=list(MODEL_SPECS))
    ap.add_argument("--quick", action="store_true", help="1 epoch per phase (smoke test)")
    args = ap.parse_args()
    main(args.models, quick=args.quick)
