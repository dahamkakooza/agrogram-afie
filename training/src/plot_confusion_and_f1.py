"""
Generate confusion matrix and per-class F1 bar chart for the primary model.

Produces:
  - fig_4_3_confusion_matrix.png  (10x10 heatmap, raw counts)
  - fig_4_4_per_class_f1.png      (bar chart, F1 only)

Run: python training/src/plot_confusion_and_f1.py
"""
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import sys
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from src.agriyouthnet_context_plus import MultiHeadCrossAttention, MeanOverHeads
from src.dataset import PV_TO_INDEX, CROP_PER_CLASS, CROP_INDEX, CLASS_NAMES

# ── Config ──
DATA_ROOT = TRAINING_DIR / "data" / "plantvillage"
MODEL_PATH = PROJECT_ROOT / "training" / "models" / "context_plus_4h_noaug" / "best.keras"
OUT_DIR = PROJECT_ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
CONTEXT_DIM = 4
NUM_CLASSES = 10
SEED = 42
N_PER_CLASS = 500  # cap matching training

CUSTOM_OBJECTS = {
    "MultiHeadCrossAttention": MultiHeadCrossAttention,
    "MeanOverHeads": MeanOverHeads,
}

SHORT_LABELS = [
    "Maize NLLB", "Maize Rust", "Maize Health",
    "Tomato Early", "Tomato Late", "Tomato Mold", "Tomato Health",
    "Potato Early", "Potato Late", "Potato Health",
]


def load_val():
    """Load validation split matching training setup."""
    print("Loading PlantVillage validation split...")
    X_img, X_ctx, y = [], [], []

    for class_name, idx in PV_TO_INDEX.items():
        folder = DATA_ROOT / class_name
        if not folder.exists():
            print(f"  missing: {folder}")
            continue
        files = (list(folder.glob("*.JPG")) + list(folder.glob("*.jpg"))
                 + list(folder.glob("*.PNG")) + list(folder.glob("*.png")))
        files = files[:N_PER_CLASS]
        crop_idx = CROP_INDEX[CROP_PER_CLASS[idx]]
        for f in files:
            img = Image.open(f).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
            arr = np.array(img, dtype=np.float32) / 255.0
            X_img.append(arr)
            ctx = np.zeros(CONTEXT_DIM, dtype=np.float32)
            ctx[crop_idx] = 1.0
            X_ctx.append(ctx)
            y.append(idx)

    X_img = np.stack(X_img)
    X_ctx = np.stack(X_ctx)
    y = np.array(y, dtype=np.int32)

    idx = np.arange(len(y))
    _, va = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)

    print(f"  Validation set: {len(va)} images")
    return X_img[va], X_ctx[va], y[va]


def main():
    print("=" * 60)
    print("Generating confusion matrix + per-class F1")
    print("=" * 60)

    if not MODEL_PATH.exists():
        print(f"Model not found: {MODEL_PATH}")
        return

    # Load model
    print(f"\nLoading model: {MODEL_PATH.name}")
    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects=CUSTOM_OBJECTS,
        compile=False,
        safe_mode=False,
    )
    print(f"  Params: {model.count_params():,}")

    # Load data
    X_img, X_ctx, y_true = load_val()

    # Predict
    print("\nRunning inference...")
    probs = model.predict(
        {"leaf_image": X_img, "context_vector": X_ctx},
        batch_size=32, verbose=0,
    )
    if isinstance(probs, list):
        probs = probs[0]
    y_pred = np.argmax(probs, axis=1)

    # Metrics
    acc = float((y_pred == y_true).mean())
    print(f"  Overall accuracy: {acc*100:.2f}%")

    f1_pc = f1_score(y_true, y_pred, labels=range(NUM_CLASSES),
                     average=None, zero_division=0)
    prec_pc = precision_score(y_true, y_pred, labels=range(NUM_CLASSES),
                              average=None, zero_division=0)
    rec_pc = recall_score(y_true, y_pred, labels=range(NUM_CLASSES),
                          average=None, zero_division=0)

    print("\n  Per-class metrics:")
    print(f"    {'Class':<20} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print(f"    {'-'*20} {'-'*10} {'-'*10} {'-'*10}")
    for i in range(NUM_CLASSES):
        print(f"    {SHORT_LABELS[i]:<20} {prec_pc[i]:>10.3f} "
              f"{rec_pc[i]:>10.3f} {f1_pc[i]:>10.3f}")
    print(f"    {'Macro avg':<20} {prec_pc.mean():>10.3f} "
          f"{rec_pc.mean():>10.3f} {f1_pc.mean():>10.3f}")

    # ── Figure 1: Confusion matrix ──
    print("\nRendering confusion matrix...")
    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=SHORT_LABELS, yticklabels=SHORT_LABELS,
        cbar_kws={"label": "Number of predictions"},
        linewidths=0.5, linecolor="gray",
        ax=ax, annot_kws={"size": 10},
    )

    # Highlight diagonal (correct predictions) with green boxes
    for i in range(NUM_CLASSES):
        ax.add_patch(plt.Rectangle(
            (i, i), 1, 1, fill=False, edgecolor="green", lw=2, alpha=0.6
        ))

    ax.set_xlabel("Predicted class", fontsize=12)
    ax.set_ylabel("True class", fontsize=12)
    ax.set_title(
        f"Confusion Matrix — AgriYouthNet-Context+ (Validation {acc*100:.2f}%)",
        fontsize=13, fontweight="bold", pad=12,
    )
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    out1 = OUT_DIR / "fig_4_3_confusion_matrix.png"
    plt.savefig(out1, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out1}")

    # ── Figure 2: Per-class F1 bar chart ──
    print("\nRendering per-class F1 chart...")
    fig, ax = plt.subplots(figsize=(12, 5))

    colors = []
    for f in f1_pc:
        if f >= 0.95:
            colors.append("#1976d2")   # blue — mastery
        elif f >= 0.90:
            colors.append("#ff9800")   # orange — proficient
        else:
            colors.append("#d32f2f")   # red — below threshold

    ax.bar(range(NUM_CLASSES), f1_pc, color=colors,
           edgecolor="black", linewidth=0.8, width=0.7)

    for i, f1 in enumerate(f1_pc):
        ax.text(i, f1 + 0.004, f"{f1:.3f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.axhline(0.95, color="green", linestyle="--", linewidth=1.2,
               label="Mastery (F1 ≥ 0.95)", alpha=0.6)
    ax.axhline(0.90, color="orange", linestyle="--", linewidth=1.0,
               label="Proficient (F1 ≥ 0.90)", alpha=0.5)
    ax.axhline(f1_pc.mean(), color="red", linestyle=":",
               linewidth=1.2, alpha=0.7,
               label=f"Macro F1 = {f1_pc.mean():.3f}")

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_xticklabels(SHORT_LABELS, rotation=45, ha="right")
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_xlabel("Disease class", fontsize=12)
    ax.set_title(
        "Per-Class F1 Score — AgriYouthNet-Context+ (Validation)",
        fontsize=13, fontweight="bold", pad=12,
    )
    ax.set_ylim(0.85, 1.02)
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.3, linestyle=":")
    plt.tight_layout()

    out2 = OUT_DIR / "fig_4_4_per_class_f1.png"
    plt.savefig(out2, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out2}")

    print("\n" + "=" * 60)
    print("Done. Both figures saved to:", OUT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()