"""01_download_eda.py — Download Roboflow dataset, run EDA, verify integrity,
remove cross-split leakage, and write artifacts/clean_manifest.csv.

Run from anywhere:  python src/01_download_eda.py
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe on macOS / CI
import imagehash
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

# ----------------------------------------------------------------------------- config
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"

# Fork of gokul-vscgs/parkinson-disease-detection (original has no downloadable versions).
RF_WORKSPACE = os.environ.get("ROBOFLOW_WORKSPACE", "doppalapudi-yeshwanth")
RF_PROJECT = os.environ.get("ROBOFLOW_PROJECT", "parkinson-disease-detection-loly0")
RF_VERSION = os.environ.get("ROBOFLOW_VERSION")  # None -> latest available version
RF_FORMAT = "folder"

SPLITS = ("train", "valid", "test")
CLASSES = ("healthy", "parkinson")
SPLIT_PRIORITY = {"train": 0, "valid": 1, "test": 2}  # lower = reference split
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

SEED = 42
IMBALANCE_THRESHOLD = 1.5
PHASH_THRESHOLD = 5          # Hamming distance (of 64 bits) to count as near-duplicate
SAMPLES_PER_ROW = 8
INTENSITY_SAMPLES = 50

sns.set_theme(style="whitegrid")


# ----------------------------------------------------------------------------- helpers
def _abs(rel: str) -> Path:
    return ROOT / rel


def _find_dataset_root(base: Path) -> Path | None:
    """Return the first dir under `base` (inclusive) that contains a `train` folder."""
    if (base / "train").is_dir():
        return base
    for p in sorted(base.rglob("train")):
        if p.is_dir():
            return p.parent
    return None


def _normalize_label(name: str) -> str | None:
    n = name.lower()
    if "healthy" in n or "normal" in n:
        return "healthy"
    if "parkinson" in n:
        return "parkinson"
    return None


# ----------------------------------------------------------------------------- 1. download
def _list_versions(project) -> list[int]:
    """Version numbers available in a Roboflow project (robust to SDK return-type differences)."""
    nums: set[int] = set()
    try:
        for v in project.versions():
            raw = getattr(v, "version", None) or getattr(v, "id", "")
            tail = str(raw).rstrip("/").split("/")[-1]
            if tail.isdigit():
                nums.add(int(tail))
    except Exception as e:  # noqa: BLE001
        print(f"[download] project.versions() failed: {e}")
    if not nums:
        try:
            for info in project.get_version_information():
                tail = str(info.get("id", "")).rstrip("/").split("/")[-1]
                if tail.isdigit():
                    nums.add(int(tail))
        except Exception as e:  # noqa: BLE001
            print(f"[download] get_version_information() failed: {e}")
    return sorted(nums)


def download_dataset(dest: Path = DATA_DIR) -> Path:
    """Download via Roboflow unless already present. Returns dataset root (contains train/valid/test)."""
    existing = _find_dataset_root(dest) if dest.exists() else None
    if existing is not None:
        print(f"[download] Using existing dataset at {existing}")
        return existing

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        sys.exit("[download] ROBOFLOW_API_KEY not set and no local dataset found in ./data")

    from roboflow import Roboflow  # lazy import: not needed for offline reruns

    dest.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(RF_WORKSPACE).project(RF_PROJECT)
    available = _list_versions(project)
    print(f"[download] Available versions: {available or 'none'}")
    if RF_VERSION is not None:
        version = int(RF_VERSION)
        if available and version not in available:
            sys.exit(f"[download] ROBOFLOW_VERSION={version} not in {available}")
    elif available:
        version = max(available)
    else:
        sys.exit("[download] Project has no generated versions. Open it on Roboflow Universe and "
                 "use 'Download Dataset', or set ROBOFLOW_VERSION=<n> from the project's Versions tab.")
    print(f"[download] Using version {version}")
    # Roboflow skips the download if `location` already exists, so target a fresh sub-folder.
    target = dest / f"{RF_PROJECT}-v{version}"
    ds = project.version(version).download(RF_FORMAT, location=str(target), overwrite=True)
    root = _find_dataset_root(Path(ds.location))
    if root is None:
        sys.exit(f"[download] No train/ split found under {ds.location}")
    print(f"[download] Dataset downloaded to {root}")
    return root


# ----------------------------------------------------------------------------- 2. scan
def scan_dataset(root: Path) -> pd.DataFrame:
    """Build DataFrame[path, split, label]; `path` is POSIX, relative to project ROOT."""
    rows = []
    for split in SPLITS:
        split_dir = root / split
        if not split_dir.is_dir():
            print(f"[scan] WARNING: missing split dir {split_dir}")
            continue
        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            label = _normalize_label(cls_dir.name)
            if label is None:
                print(f"[scan] WARNING: skipping unknown class folder {cls_dir}")
                continue
            for f in sorted(cls_dir.rglob("*")):
                if f.is_file() and f.suffix.lower() in IMG_EXTS:
                    rows.append({"path": f.relative_to(ROOT).as_posix(), "split": split, "label": label})
    df = pd.DataFrame(rows, columns=["path", "split", "label"])
    if df.empty:
        sys.exit(f"[scan] No images found under {root}")
    return df


# ----------------------------------------------------------------------------- 7a. integrity
def verify_integrity(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop files failing PIL verify() or full decode. Returns (clean_df, corrupt_paths)."""
    corrupt = []
    for rel in df["path"]:
        p = _abs(rel)
        try:
            with Image.open(p) as im:
                im.verify()                 # header / structure check
            with Image.open(p) as im:
                im.load()                   # verify() misses truncated pixel data
        except Exception as e:  # noqa: BLE001
            corrupt.append(rel)
            print(f"[integrity] CORRUPT {rel}: {type(e).__name__}: {e}")
    clean = df[~df["path"].isin(corrupt)].reset_index(drop=True)
    print(f"[integrity] {len(corrupt)} corrupt file(s) dropped; {len(clean)} remain")
    return clean, corrupt


# ----------------------------------------------------------------------------- 4a. metadata
def extract_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Add width, height, channels, format columns."""
    meta = []
    for rel in df["path"]:
        with Image.open(_abs(rel)) as im:
            meta.append({"width": im.width, "height": im.height,
                         "channels": len(im.getbands()), "format": im.format, "mode": im.mode})
    return pd.concat([df, pd.DataFrame(meta)], axis=1)


# ----------------------------------------------------------------------------- 3. class balance
def report_class_balance(df: pd.DataFrame, out: Path) -> float:
    """Print counts, save plots, return imbalance_ratio (overall, by label)."""
    print(f"\n[balance] Total images: {len(df)}")
    table = pd.crosstab(df["split"], df["label"], margins=True).reindex(
        index=[*SPLITS, "All"], columns=[*CLASSES, "All"], fill_value=0)
    print(table.to_string())

    counts = df["label"].value_counts().reindex(CLASSES, fill_value=0)
    imbalance_ratio = float(counts.max() / max(counts.min(), 1))
    flag = "IMBALANCED" if imbalance_ratio > IMBALANCE_THRESHOLD else "balanced"
    print(f"[balance] imbalance_ratio = {imbalance_ratio:.3f} -> {flag} (threshold {IMBALANCE_THRESHOLD})")
    for s in SPLITS:
        c = df.loc[df["split"] == s, "label"].value_counts().reindex(CLASSES, fill_value=0)
        if c.min() > 0:
            print(f"[balance]   {s:<5} ratio = {c.max() / c.min():.3f}")
        else:
            print(f"[balance]   {s:<5} ratio = inf (a class is missing)")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.barplot(x=counts.index, y=counts.values, ax=axes[0], palette="Set2", hue=counts.index, legend=False)
    axes[0].set(title=f"Overall class counts (ratio={imbalance_ratio:.2f})", xlabel="label", ylabel="count")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v, str(v), ha="center", va="bottom")
    sns.countplot(data=df, x="split", hue="label", order=SPLITS, hue_order=CLASSES, ax=axes[1], palette="Set2")
    axes[1].set(title="Per-split class counts", xlabel="split", ylabel="count")
    for c in axes[1].containers:
        axes[1].bar_label(c)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return imbalance_ratio


# ----------------------------------------------------------------------------- 4b. dimensions
def plot_dimensions(df: pd.DataFrame, out: Path) -> None:
    print("\n[dims] width/height summary:")
    print(df[["width", "height"]].describe().round(1).to_string())
    print("[dims] channels:", df["channels"].value_counts().to_dict(),
          "| formats:", df["format"].value_counts().to_dict(),
          "| modes:", df["mode"].value_counts().to_dict())

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.histplot(data=df, x="width", hue="label", bins=30, ax=axes[0], palette="Set2")
    sns.histplot(data=df, x="height", hue="label", bins=30, ax=axes[1], palette="Set2")
    sns.scatterplot(data=df, x="width", y="height", hue="label", style="split", ax=axes[2], palette="Set2")
    axes[0].set_title("Width distribution")
    axes[1].set_title("Height distribution")
    axes[2].set_title("Width vs height")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- 5. samples
def plot_samples(df: pd.DataFrame, out: Path, n: int = SAMPLES_PER_ROW, seed: int = SEED) -> None:
    fig, axes = plt.subplots(len(CLASSES), n, figsize=(2.2 * n, 2.6 * len(CLASSES)))
    for r, cls in enumerate(CLASSES):
        sub = df[df["label"] == cls]
        picks = sub.sample(n=min(n, len(sub)), random_state=seed)
        for c in range(n):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(picks):
                row = picks.iloc[c]
                with Image.open(_abs(row["path"])) as im:
                    ax.imshow(im.convert("RGB"))
                ax.set_title(f"{cls}\n{row['width']}x{row['height']} ({row['split']})", fontsize=8)
    fig.suptitle("Sample images: healthy (top) vs parkinson (bottom)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- 6. intensity + stats
def plot_intensity(df: pd.DataFrame, out: Path, n: int = INTENSITY_SAMPLES, seed: int = SEED) -> None:
    """Mean normalized histograms: grayscale (both classes) + per-channel RGB for each class."""
    bins = np.arange(257)
    hists: dict[str, dict[str, np.ndarray]] = {}
    for cls in CLASSES:
        sub = df[df["label"] == cls]
        picks = sub.sample(n=min(n, len(sub)), random_state=seed)
        acc = {k: np.zeros(256) for k in ("gray", "R", "G", "B")}
        for rel in picks["path"]:
            with Image.open(_abs(rel)) as im:
                rgb = np.asarray(im.convert("RGB"))
                gray = np.asarray(im.convert("L"))
            acc["gray"] += np.histogram(gray, bins=bins, density=True)[0]
            for i, ch in enumerate("RGB"):
                acc[ch] += np.histogram(rgb[..., i], bins=bins, density=True)[0]
        hists[cls] = {k: v / max(len(picks), 1) for k, v in acc.items()}

    x = np.arange(256)
    fig, axes = plt.subplots(1, 1 + len(CLASSES), figsize=(17, 4.5))
    for cls, color in zip(CLASSES, ("tab:green", "tab:red")):
        axes[0].plot(x, hists[cls]["gray"], label=cls, color=color)
    axes[0].set(title=f"Grayscale intensity (n≤{n}/class)", xlabel="pixel value", ylabel="density")
    axes[0].legend()
    for ax, cls in zip(axes[1:], CLASSES):
        for ch, color in zip("RGB", ("red", "green", "blue")):
            ax.plot(x, hists[cls][ch], color=color, label=ch, alpha=0.8)
        ax.set(title=f"RGB intensity — {cls}", xlabel="pixel value")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def compute_channel_stats(df: pd.DataFrame, split: str = "train") -> dict[str, list[float]]:
    """Exact pixel-weighted RGB mean/std in [0,1] over all images of `split` (native resolution)."""
    s = np.zeros(3, dtype=np.float64)
    ss = np.zeros(3, dtype=np.float64)
    n = 0
    for rel in df.loc[df["split"] == split, "path"]:
        with Image.open(_abs(rel)) as im:
            a = np.asarray(im.convert("RGB"), dtype=np.float64).reshape(-1, 3) / 255.0
        s += a.sum(0)
        ss += (a ** 2).sum(0)
        n += a.shape[0]
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 0.0))
    stats = {"split": split, "mean": mean.round(6).tolist(), "std": std.round(6).tolist(), "n_pixels": int(n)}
    print(f"\n[stats] {split} RGB mean = {stats['mean']}  std = {stats['std']}")
    return stats


# ----------------------------------------------------------------------------- 7b. hashing + leakage
def compute_hashes(df: pd.DataFrame) -> pd.DataFrame:
    """Add md5 (file bytes) and phash (64-bit hex) columns."""
    md5s, phashes = [], []
    for rel in df["path"]:
        p = _abs(rel)
        md5s.append(hashlib.md5(p.read_bytes()).hexdigest())
        with Image.open(p) as im:
            phashes.append(str(imagehash.phash(im.convert("RGB"))))
    out = df.copy()
    out["md5"] = md5s
    out["phash"] = phashes

    within = out[out.duplicated(["split", "md5"], keep=False)]
    if not within.empty:
        print(f"[hash] NOTE: {len(within)} files are exact duplicates *within* a split (kept; review):")
        print(within[["split", "label", "path"]].to_string(index=False))
    return out


def _phash_bits(hex_list: list[str]) -> np.ndarray:
    return np.stack([imagehash.hex_to_hash(h).hash.flatten() for h in hex_list]).astype(bool)


def remove_leakage(df: pd.DataFrame, threshold: int = PHASH_THRESHOLD) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop valid/test rows that exactly (md5) or nearly (phash ≤ threshold) match a higher-priority split.

    Reference set for `valid` = train; for `test` = train + surviving valid.
    Returns (clean_df, leakage_report_df).
    """
    keep = df[df["split"] == "train"].copy()
    report = []
    for split in ("valid", "test"):
        cand = df[df["split"] == split]
        if cand.empty or keep.empty:
            keep = pd.concat([keep, cand])
            continue
        ref_md5 = dict(zip(keep["md5"], keep["path"]))
        ref_bits = _phash_bits(keep["phash"].tolist())
        cand_bits = _phash_bits(cand["phash"].tolist())
        dist = (cand_bits[:, None, :] != ref_bits[None, :, :]).sum(-1)  # (n_cand, n_ref)

        drop = []
        for i, (idx, row) in enumerate(cand.iterrows()):
            j = int(dist[i].argmin())
            ref_row = keep.iloc[j]
            if row["md5"] in ref_md5:
                kind, match, d = "exact_md5", ref_md5[row["md5"]], 0
                match_label = keep.loc[keep["path"] == match, "label"].iloc[0]
            elif dist[i, j] <= threshold:
                kind, match, d, match_label = "near_phash", ref_row["path"], int(dist[i, j]), ref_row["label"]
            else:
                continue
            drop.append(idx)
            report.append({"dropped_path": row["path"], "dropped_split": split, "dropped_label": row["label"],
                           "matched_path": match, "matched_split": keep.loc[keep["path"] == match, "split"].iloc[0],
                           "matched_label": match_label, "kind": kind, "hamming": d,
                           "label_conflict": row["label"] != match_label})
        keep = pd.concat([keep, cand.drop(index=drop)])

    rep = pd.DataFrame(report, columns=["dropped_path", "dropped_split", "dropped_label", "matched_path",
                                        "matched_split", "matched_label", "kind", "hamming", "label_conflict"])
    print(f"\n[leakage] Removed {len(rep)} leaked file(s) (phash threshold={threshold}):")
    if not rep.empty:
        print(rep.groupby(["dropped_split", "kind"]).size().to_string())
        n_conf = int(rep["label_conflict"].sum())
        if n_conf:
            print(f"[leakage] WARNING: {n_conf} duplicate pair(s) carry DIFFERENT labels — check annotation quality")
    clean = keep.sort_values(["split", "label", "path"],
                             key=lambda s: s.map(SPLIT_PRIORITY) if s.name == "split" else s).reset_index(drop=True)
    return clean, rep


# ----------------------------------------------------------------------------- main
def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    root = download_dataset(DATA_DIR)
    df = scan_dataset(root)

    # Integrity first so every downstream step only touches decodable images.
    df, _ = verify_integrity(df)
    df = extract_metadata(df)

    imbalance_ratio = report_class_balance(df, ART_DIR / "eda_class_balance.png")
    plot_dimensions(df, ART_DIR / "eda_dimensions.png")
    plot_samples(df, ART_DIR / "eda_samples.png")
    plot_intensity(df, ART_DIR / "eda_intensity.png")

    df = compute_hashes(df)
    clean, leak = remove_leakage(df)
    leak.to_csv(ART_DIR / "leakage_report.csv", index=False)

    # Train stats after dedup (train is never modified by dedup, so identical either way).
    stats = compute_channel_stats(clean, "train")
    stats["imbalance_ratio"] = round(imbalance_ratio, 4)
    (ART_DIR / "channel_stats.json").write_text(json.dumps(stats, indent=2))

    cols = ["path", "split", "label", "width", "height", "channels", "format", "mode", "md5", "phash"]
    clean[cols].to_csv(ART_DIR / "clean_manifest.csv", index=False)

    print("\n[done] Clean split counts:")
    print(pd.crosstab(clean["split"], clean["label"], margins=True).to_string())
    print(f"[done] Manifest -> {ART_DIR / 'clean_manifest.csv'}  ({len(clean)} rows)")


if __name__ == "__main__":
    main()
