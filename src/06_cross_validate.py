"""06_cross_validate.py — Reliable accuracy estimate via repeated stratified k-fold CV.

Why: the fixed test split has ~30 images, so one error moves accuracy by ~3.3 points.
CV evaluates every one of the ~204 images as a held-out sample, repeated with different
shuffles, and reports mean ± std and a 95% interval.

Method (mirrors the frozen-backbone models from 04): ImageNet backbone with global average
pooling extracts a fixed embedding per image (no augmentation), then a logistic-regression
head (= GAP -> Dense(1, sigmoid)) is trained/evaluated per fold. Features are computed once,
so the whole run takes ~1–2 min on CPU.

Usage:
    python src/06_cross_validate.py                    # ResNet50 + VGG16, 5x3 CV
    python src/06_cross_validate.py --backbones ResNet50 --folds 10 --repeats 5
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
ART_DIR = ROOT / "artifacts"
MANIFEST = ART_DIR / "clean_manifest.csv"


def _load(name: str, file: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pipeline = _load("pipeline", "02_pipeline.py")

SEED = 42
THRESHOLD = 0.5
BACKBONES = {
    "ResNet50": ("resnet50", tf.keras.applications.ResNet50),
    "VGG16": ("vgg16", tf.keras.applications.VGG16),
}


def extract_features(df: pd.DataFrame, backbone: str, weights: str | None = "imagenet",
                     batch_size: int = 16) -> np.ndarray:
    """(N, D) GAP embeddings, same decode/resize/preprocess_input as training (no augmentation)."""
    mode, ctor = BACKBONES[backbone]
    base = ctor(weights=weights, include_top=False, pooling="avg", input_shape=pipeline.INPUT_SHAPE)
    ds = (tf.data.Dataset.from_tensor_slices((df["abs_path"].to_numpy(), df["y"].to_numpy()))
          .map(lambda p, y: pipeline.preprocess(p, y, mode), num_parallel_calls=tf.data.AUTOTUNE)
          .batch(batch_size).prefetch(tf.data.AUTOTUNE))
    feats = base.predict(ds.map(lambda x, y: x), verbose=0)
    tf.keras.backend.clear_session()
    return feats


def fold_metrics(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    pred = (prob >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": (tp + tn) / len(y_true),
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y_true, pred, zero_division=0),
        "auc": roc_auc_score(y_true, prob) if len(np.unique(y_true)) > 1 else np.nan,
    }


def cross_validate(X: np.ndarray, y: np.ndarray, folds: int, repeats: int) -> pd.DataFrame:
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=SEED)
    rows = []
    for i, (tr, te) in enumerate(cv.split(X, y)):
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
        clf.fit(X[tr], y[tr])
        rows.append({"fold": i, **fold_metrics(y[te], clf.predict_proba(X[te])[:, 1])})
    return pd.DataFrame(rows)


def summarize(name: str, folds_df: pd.DataFrame) -> dict:
    out = {"model": name}
    for m in ("accuracy", "precision", "recall", "specificity", "f1", "auc"):
        v = folds_df[m].dropna().to_numpy()
        out[f"{m}_mean"] = v.mean()
        out[f"{m}_std"] = v.std(ddof=1)
        out[f"{m}_ci_lo"], out[f"{m}_ci_hi"] = np.percentile(v, [2.5, 97.5])
    return out


def main(backbones: list[str], folds: int, repeats: int, weights: str | None = "imagenet") -> pd.DataFrame:
    tf.keras.utils.set_random_seed(SEED)
    df = pipeline.load_manifest(MANIFEST)  # all clean images, every split
    y = df["y"].to_numpy()
    print(f"[cv] {len(df)} images ({int(y.sum())} parkinson / {int((1 - y).sum())} healthy), "
          f"{folds}-fold x {repeats} repeats = {folds * repeats} evaluations")

    summaries = []
    for name in backbones:
        t0 = time.perf_counter()
        X = extract_features(df, name, weights=weights)
        res = cross_validate(X, y, folds, repeats)
        res.to_csv(ART_DIR / f"cv_folds_{name}.csv", index=False)
        s = summarize(name, res)
        summaries.append(s)
        print(f"\n[cv] {name}  (features {X.shape}, {time.perf_counter() - t0:.1f}s)")
        for m in ("accuracy", "recall", "specificity", "f1", "auc"):
            print(f"     {m:<12} {s[f'{m}_mean']:.3f} ± {s[f'{m}_std']:.3f}   "
                  f"(95% of folds: {s[f'{m}_ci_lo']:.2f}–{s[f'{m}_ci_hi']:.2f})")

    out = pd.DataFrame(summaries).set_index("model")
    out.to_csv(ART_DIR / "cv_results.csv")
    best = out["accuracy_mean"].idxmax()
    print(f"\n[cv] Most accurate: {best} — {out.loc[best, 'accuracy_mean']:.1%} "
          f"± {out.loc[best, 'accuracy_std']:.1%} accuracy across {folds * repeats} held-out folds")
    print("[cv] Report THIS figure as the model's accuracy; the single 30-image test split is too small.")
    print(f"[cv] Saved {ART_DIR / 'cv_results.csv'} and per-fold cv_folds_<model>.csv")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=list(BACKBONES))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    main(args.backbones, args.folds, args.repeats)
