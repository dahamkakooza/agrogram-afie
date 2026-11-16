"""
Plot training convergence for all available ablation variants.

Produces: fig_4_2_ablation_convergence.png

Note: The primary model's (context_plus_4h_noaug) history CSV was overwritten
during subsequent ablation training runs and is not available. This script
uses the 5 available ablation CSVs as evidence that the training methodology
is sound and reproducible across architecture choices. The concat baseline
is the closest proxy for the primary model's convergence pattern, since
both were trained on the same dataset with identical hyperparameters.

Run: python training/src/plot_ablation_curves.py
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOG_DIR = PROJECT_ROOT / "training" / "logs"
OUT_DIR = PROJECT_ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARIANTS = [
    ("context_plus_8h_noaug",        "Attention-8h",        "#9c27b0"),
    ("context_plus_4h_narrow_noaug", "Attention-4h-Narrow", "#607d8b"),
    ("context_plus_1h_noaug",        "Attention-1h",        "#ff9800"),
    ("context_gating_noaug",         "Gating",              "#4caf50"),
    ("context_concat_noaug",         "Concat (baseline)",   "#1976d2"),
]


def load_history(csv_path: Path) -> dict:
    if not csv_path.exists():
        return None
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))

    # Keras CSVLogger sometimes writes a malformed first line — skip rows
    # where 'epoch' isn't a valid number.
    clean = []
    for r in rows:
        try:
            float(r.get("epoch", ""))
            clean.append(r)
        except (ValueError, TypeError):
            continue

    if not clean:
        return None

    data = {}
    for key in clean[0].keys():
        vals = []
        for r in clean:
            v = r.get(key, "").strip()
            try:
                vals.append(float(v))
            except (ValueError, TypeError):
                vals.append(float("nan"))
        data[key] = vals
    return data


def main():
    print("=" * 60)
    print("Generating ablation convergence figure")
    print("=" * 60)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    found = 0

    for folder, label, color in VARIANTS:
        csv_path = LOG_DIR / folder / "history.csv"
        print(f"\n[{label}]")
        print(f"  Looking for: {csv_path}")

        if not csv_path.exists():
            print(f"  NOT FOUND")
            continue

        data = load_history(csv_path)
        if not data:
            print(f"  Could not parse")
            continue

        epochs = data.get("epoch", [])
        if epochs and epochs[0] == 0:
            epochs = [e + 1 for e in epochs]

        train_acc = data.get("class_probs_accuracy") or data.get("accuracy")
        val_acc   = data.get("val_class_probs_accuracy") or data.get("val_accuracy")
        train_loss = data.get("loss")
        val_loss   = data.get("val_loss")

        if not (train_acc and val_acc):
            print(f"  Missing accuracy columns. Keys: {list(data.keys())}")
            continue

        axes[0].plot(epochs, [v * 100 for v in train_acc],
                     linestyle=":", color=color, alpha=0.4, linewidth=1.2)
        axes[0].plot(epochs, [v * 100 for v in val_acc],
                     linestyle="-", marker="o", color=color,
                     label=f"{label}", linewidth=2, markersize=4)

        if train_loss and val_loss:
            axes[1].plot(epochs, train_loss,
                         linestyle=":", color=color, alpha=0.4, linewidth=1.2)
            axes[1].plot(epochs, val_loss,
                         linestyle="-", marker="s", color=color,
                         label=f"{label}", linewidth=2, markersize=4)

        found += 1
        print(f"  Loaded {len(epochs)} epochs")

    # Accuracy panel
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Accuracy (%)", fontsize=12)
    axes[0].set_title("Validation Accuracy per Epoch (dotted = training)",
                      fontsize=12, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=9, framealpha=0.9)
    axes[0].grid(True, alpha=0.3, linestyle=":")
    axes[0].yaxis.set_major_formatter(mtick.PercentFormatter())

    # Loss panel
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Loss (log scale)", fontsize=12)
    axes[1].set_title("Validation Loss per Epoch (dotted = training)",
                      fontsize=12, fontweight="bold")
    axes[1].set_yscale("log")
    axes[1].legend(loc="upper right", fontsize=9, framealpha=0.9)
    axes[1].grid(True, alpha=0.3, linestyle=":")

    fig.suptitle("Training Convergence — All Ablation Variants",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    out = OUT_DIR / "fig_4_2_ablation_convergence.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\n{'=' * 60}")
    print(f"Saved: {out}")
    print(f"Variants plotted: {found}")
    print("=" * 60)


if __name__ == "__main__":
    main()