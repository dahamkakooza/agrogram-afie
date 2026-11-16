"""
Plot v1.1b fine-tuning convergence.
Produces: fig_4_6_v11b_convergence.png

Run: python training/src/plot_v11b_curves.py
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CSV_PATH = PROJECT_ROOT / "training" / "logs" / "agriyouthnet_v11b" / "history.csv"
OUT_DIR = PROJECT_ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print(f"Loading: {CSV_PATH}")
    if not CSV_PATH.exists():
        print("File not found")
        return

    with open(CSV_PATH) as f:
        rows = [r for r in csv.DictReader(f) if r.get("epoch", "").strip()]

    if not rows:
        print("No usable rows")
        return

    print(f"  Columns: {list(rows[0].keys())}")
    print(f"  Rows: {len(rows)}")

    def col(name):
        vals = []
        for r in rows:
            try:
                vals.append(float(r.get(name, "")))
            except ValueError:
                vals.append(float("nan"))
        return vals

    epochs = col("epoch")
    if epochs and epochs[0] == 0:
        epochs = [e + 1 for e in epochs]

    train_acc = col("class_probs_accuracy") or col("accuracy")
    val_acc   = col("val_class_probs_accuracy") or col("val_accuracy")
    train_loss = col("loss")
    val_loss   = col("val_loss")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Accuracy panel
    axes[0].plot(epochs, [v * 100 for v in train_acc], "o-",
                 label="Training accuracy", color="#1976d2",
                 linewidth=2, markersize=6)
    axes[0].plot(epochs, [v * 100 for v in val_acc], "s-",
                 label="Validation accuracy", color="#d32f2f",
                 linewidth=2, markersize=7)

    best_val = max(v for v in val_acc if v == v)
    best_epoch = epochs[val_acc.index(best_val)]
    axes[0].scatter([best_epoch], [best_val * 100], s=250, marker="*",
                    color="gold", edgecolors="black", linewidths=1.3, zorder=5)
    axes[0].annotate(f"Best: {best_val*100:.2f}% @ epoch {int(best_epoch)}",
                     (best_epoch, best_val * 100),
                     textcoords="offset points", xytext=(-110, 12),
                     fontsize=10, fontweight="bold")

    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Accuracy (%)", fontsize=12)
    axes[0].set_title("Accuracy", fontsize=13, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=10)
    axes[0].grid(True, alpha=0.3, linestyle=":")
    axes[0].yaxis.set_major_formatter(mtick.PercentFormatter())

    # Loss panel
    axes[1].plot(epochs, train_loss, "o-", label="Training loss",
                 color="#1976d2", linewidth=2, markersize=6)
    axes[1].plot(epochs, val_loss, "s-", label="Validation loss",
                 color="#d32f2f", linewidth=2, markersize=7)
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Loss (log scale)", fontsize=12)
    axes[1].set_title("Loss", fontsize=13, fontweight="bold")
    axes[1].set_yscale("log")
    axes[1].legend(loc="upper right", fontsize=10)
    axes[1].grid(True, alpha=0.3, linestyle=":")

    fig.suptitle(
        "v1.1b Fine-Tuning Convergence (PlantVillage + PlantDoc, 8 epochs)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    out = OUT_DIR / "fig_4_6_v11b_convergence.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()