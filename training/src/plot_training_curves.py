"""
Generate training curves for both model versions.
Produces:
  - fig_4_2_training_curves_v10.png    (v1.0, 35 epochs)
  - fig_4_6_training_curves_v11b.png   (v1.1b, 8 epochs)

Run: python training/src/plot_training_curves.py
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOG_DIR = PROJECT_ROOT / "training" / "logs"
OUT_DIR = PROJECT_ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_history(csv_path: Path) -> dict:
    """Load a Keras CSVLogger history file into column dicts."""
    if not csv_path.exists():
        print(f"⚠️  Not found: {csv_path}")
        return None

    data = {}
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        print(f"⚠️  Empty file: {csv_path}")
        return None

    # First row may be malformed (Keras bug where epoch starts at 0 and gets written oddly)
    # Validate: if 'epoch' missing in keys, look for first column
    keys = rows[0].keys()
    print(f"  Columns in {csv_path.name}: {list(keys)}")

    # Build columns as float lists, skipping rows with missing values
    for key in keys:
        values = []
        for r in rows:
            v = r.get(key, "").strip()
            try:
                values.append(float(v))
            except (ValueError, TypeError):
                values.append(float("nan"))
        data[key] = values

    return data


def plot_version(data: dict, version_label: str, out_path: Path,
                 title: str, annotate_early_stop: bool = False):
    """Two-panel: accuracy + loss vs epoch."""
    epochs = data.get("epoch", list(range(1, len(next(iter(data.values()))) + 1)))

    # Handle Keras CSVLogger 1-indexed vs 0-indexed epoch
    # If first epoch is 0, shift to 1
    if epochs and epochs[0] == 0:
        epochs = [e + 1 for e in epochs]

    train_acc = data.get("class_probs_accuracy") or data.get("accuracy")
    val_acc = data.get("val_class_probs_accuracy") or data.get("val_accuracy")
    train_loss = data.get("loss")
    val_loss = data.get("val_loss")
    lr = data.get("learning_rate")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Left: Accuracy ──
    if train_acc and val_acc:
        axes[0].plot(epochs, [v * 100 for v in train_acc], "o-",
                     label="Training accuracy", color="#1976d2",
                     linewidth=2, markersize=4)
        axes[0].plot(epochs, [v * 100 for v in val_acc], "s-",
                     label="Validation accuracy", color="#d32f2f",
                     linewidth=2, markersize=5)

        # Annotate best epoch
        best_val = max(v for v in val_acc if v == v)  # skip NaN
        best_epoch = epochs[val_acc.index(best_val)]
        axes[0].scatter([best_epoch], [best_val * 100], s=200, marker="*",
                        color="gold", edgecolors="black", linewidths=1.2,
                        zorder=5, label=f"Best epoch {int(best_epoch)}")
        axes[0].annotate(f"{best_val*100:.2f}%",
                         (best_epoch, best_val * 100),
                         textcoords="offset points", xytext=(8, 8),
                         fontsize=10, fontweight="bold")

    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Accuracy (%)", fontsize=12)
    axes[0].set_title("Accuracy", fontsize=13, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=10, framealpha=0.9)
    axes[0].grid(True, alpha=0.3, linestyle=":")
    axes[0].yaxis.set_major_formatter(mtick.PercentFormatter())

    # ── Right: Loss ──
    if train_loss and val_loss:
        axes[1].plot(epochs, train_loss, "o-",
                     label="Training loss", color="#1976d2",
                     linewidth=2, markersize=4)
        axes[1].plot(epochs, val_loss, "s-",
                     label="Validation loss", color="#d32f2f",
                     linewidth=2, markersize=5)
        axes[1].set_yscale("log")

    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Loss (log scale)", fontsize=12)
    axes[1].set_title("Loss", fontsize=13, fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=10, framealpha=0.9)
    axes[1].grid(True, alpha=0.3, linestyle=":")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved: {out_path}")


def main():
    print("=" * 60)
    print("Generating training curves")
    print("=" * 60)

    # ── v1.0 training curves ──
    print("\n[v1.0] Loading history...")
    v10_data = load_history(LOG_DIR / "context_plus_4h_noaug" / "history.csv")
    if v10_data:
        plot_version(
            v10_data,
            version_label="v1.0",
            out_path=OUT_DIR / "fig_4_2_training_curves_v10.png",
            title="Figure 4.2: AgriYouthNet-Context+ v1.0 Training Curves (PlantVillage, 35 epochs)"
        )
    else:
        print("  Skipped — v1.0 history not available")

    # ── v1.1b training curves ──
    print("\n[v1.1b] Loading history...")
    v11b_data = load_history(LOG_DIR / "agriyouthnet_v11b" / "history.csv")
    if v11b_data:
        plot_version(
            v11b_data,
            version_label="v1.1b",
            out_path=OUT_DIR / "fig_4_6_training_curves_v11b.png",
            title="Figure 4.6: AgriYouthNet-Context+ v1.1b Fine-Tuning Curves (Merged dataset, 8 epochs)"
        )
    else:
        print("  Skipped — v1.1b history not available")

    print("\n" + "=" * 60)
    print("Done. Figures saved to:", OUT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()