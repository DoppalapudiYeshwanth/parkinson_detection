"""Streamlit app — Parkinson's spiral/wave drawing screening demo with live Grad-CAM.

Run:  streamlit run app.py
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
ART_DIR = ROOT / "artifacts"


def _load(name: str, file: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pipeline = _load("pipeline", "02_pipeline.py")
gc = _load("gradcam", "05_error_gradcam.py")

MODELS = list(gc.MODEL_MODES)        # ["CNN", "VGG16", "ResNet50"]
DISPLAY_SIZE = 448


@st.cache_resource(show_spinner="Loading model…")
def get_model(name: str) -> tf.keras.Model:
    return gc.load_model(name)


@st.cache_data
def get_comparison() -> pd.DataFrame | None:
    p = ART_DIR / "model_comparison.csv"
    return pd.read_csv(p).set_index("model") if p.exists() else None


def is_degenerate(name: str) -> bool:
    """Model predicts a single class / ranks no better than chance on the test set."""
    comp = get_comparison()
    if comp is None or name not in comp.index:
        return False
    r = comp.loc[name]
    return bool(r["specificity"] <= 0 or r["recall"] <= 0 or r["auc"] <= 0.5)


@st.cache_data
def get_samples(per_class: int = 5) -> dict[str, tuple[Path, str]]:
    """Up to `per_class` test-split images per class: {display_name: (path, true_label)}."""
    manifest = ART_DIR / "clean_manifest.csv"
    if not manifest.exists():
        return {}
    df = pd.read_csv(manifest)
    out: dict[str, tuple[Path, str]] = {}
    for label in ("healthy", "parkinson"):
        sub = df[(df["split"] == "test") & (df["label"] == label)].head(per_class)
        for i, rel in enumerate(sub["path"], 1):
            p = Path(rel) if Path(rel).is_absolute() else ROOT / rel
            if p.exists():
                out[f"{label.capitalize()} #{i}"] = (p, gc.CLASS_NAMES[pipeline.LABEL_MAP[label]])
    return out


def default_model() -> str:
    try:
        return gc.select_best_model()
    except Exception:  # noqa: BLE001
        return MODELS[0]


def run_inference(model: tf.keras.Model, mode: str, data: bytes, suffix: str) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact training preprocessing: write bytes to a temp file and reuse pipeline.preprocess."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        tmp = f.name
    try:
        x, _ = pipeline.preprocess(tf.constant(tmp), tf.constant(0), mode)
        img01 = gc.load_display_image(tmp)
    finally:
        os.unlink(tmp)
    cam, prob = gc.make_gradcam(model, x[None, ...])
    return prob, img01, gc.overlay_heatmap(img01, cam)


def _upscale(img01: np.ndarray) -> np.ndarray:
    return tf.image.resize(img01, (DISPLAY_SIZE, DISPLAY_SIZE), method="bilinear").numpy().clip(0, 1)


# ----------------------------------------------------------------------------- UI
st.set_page_config(page_title="Parkinson's Detection model", page_icon="🧠", layout="centered")
st.title("Parkinson's Detection model")

with st.sidebar:
    st.header("Settings")
    best = default_model()
    available = [m for m in MODELS if (ART_DIR / f"{m}_best.keras").exists()]
    if not available:
        st.error("No trained models found in `artifacts/`. Run `src/04_train_eval.py` first.")
        st.stop()
    idx = available.index(best) if best in available else 0
    model_name = st.selectbox(
        "Model", available, index=idx,
        format_func=lambda m: f"{m} ★ best" if m == best else (f"{m} ⚠ unreliable" if is_degenerate(m) else m))
    if is_degenerate(model_name):
        st.error(f"{model_name} failed evaluation (predicts one class / AUC ≤ 0.5). "
                 f"Its predictions are not meaningful — use {best}.")
    mode = gc.MODEL_MODES[model_name]

    st.divider()
    samples = get_samples()
    sample_key = None
    if samples:
        st.subheader("Try a sample")
        sample_key = st.selectbox("Test-set image", ["—"] + list(samples),
                                  help="Images from the held-out test split (never seen in training).")

uploaded = st.file_uploader("Upload a spiral or wave drawing", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    data, suffix = uploaded.getvalue(), Path(uploaded.name).suffix
    true_label = None
elif sample_key and sample_key != "—":
    path, true_label = samples[sample_key]
    data, suffix = path.read_bytes(), path.suffix
else:
    st.info("Upload an image, or pick a sample in the sidebar, to get a prediction and Grad-CAM explanation.")
    st.stop()

try:
    with st.spinner("Running inference…"):
        model = get_model(model_name)
        prob, img01, overlay = run_inference(model, mode, data, suffix)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not process this image: {e}")
    st.stop()

pred = int(prob >= gc.THRESHOLD)
label = gc.CLASS_NAMES[pred]
conf = prob if pred == 1 else 1.0 - prob

st.subheader("Result")
c1, c2, c3 = st.columns(3)
c1.metric("Prediction", label)
c2.metric("P(Parkinson)", f"{prob:.1%}")
c3.metric("Confidence", f"{conf:.1%}")
st.progress(float(np.clip(prob, 0, 1)), text=f"Healthy ◀ {prob:.2f} ▶ Parkinson  (threshold {gc.THRESHOLD})")
if pred == 1:
    st.error(f"Pattern consistent with **Parkinson's** features ({model_name}).")
else:
    st.success(f"Pattern consistent with **Healthy** drawing ({model_name}).")
if true_label is not None:
    ok = true_label == label
    st.caption(f"Sample ground truth: **{true_label}** — {'✅ correct' if ok else '❌ misclassified'}")

col_a, col_b = st.columns(2)
col_a.image(_upscale(img01), caption="Input (224×224 model view)", clamp=True)
col_b.image(_upscale(overlay), caption=f"Grad-CAM — explains '{label}'", clamp=True)
container, conv = gc.find_last_conv(model)
st.caption(f"Grad-CAM layer: `{container.name}/{conv}`. Red = regions that most increased the "
           "predicted-class score. Heatmaps show *where* the model looked, not *why*.")
