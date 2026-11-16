"""
Generate Figure 4.1: Model Size vs Accuracy scatter plot.
Run: python training/src/plot_size_accuracy.py
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent.parent / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "fig_4_1_size_vs_accuracy.png"

# Data: (name, params_M, size_MB, accuracy, is_proposed)
DATA = [
    ("ResNet-50",         23.50, 89.75, 0.9775, False),
    ("MobileNetV3-Small",  1.53,  5.83, 0.9672, False),
    ("EfficientNet-B0",    4.02, 15.34, 0.9848, False),
    ("AgriYouthNet",       0.15,  0.57, 0.9599, False),
    ("AgriYouthNet-\nContext", 0.15, 0.58, 0.9906, False),
    ("AgriYouthNet-\nContext+", 0.141, 0.177, 0.9875, True),
]

fig, ax = plt.subplots(figsize=(10, 6.5))

for name, params, size, acc, is_proposed in DATA:
    color = "#d32f2f" if is_proposed else "#1976d2"
    marker = "*" if is_proposed else "o"
    marker_size = 500 if is_proposed else 150
    ax.scatter(size, acc * 100, s=marker_size, c=color,
               marker=marker, edgecolors="black", linewidths=1.2,
               zorder=3 if is_proposed else 2)
    offset = (12, 10) if not is_proposed else (12, 12)
    ax.annotate(name, (size, acc * 100),
                textcoords="offset points", xytext=offset,
                fontsize=9, fontweight="bold" if is_proposed else "normal",
                color=color)

# Pareto frontier line (proposed model at the pareto-optimal corner)
ax.axvline(0.2, color="green", linestyle="--", alpha=0.4, linewidth=1,
           label="INT8 target < 200 KB")
ax.axhline(98.0, color="orange", linestyle="--", alpha=0.4, linewidth=1,
           label="Accuracy target > 98%")

ax.set_xlabel("Model Size (MB, F32 / INT8 for proposed)", fontsize=12)
ax.set_ylabel("Validation Accuracy (%)", fontsize=12)
ax.set_title("Model Size vs Accuracy — AgriYouthNet-Context+ vs Baselines",
             fontsize=13, fontweight="bold", pad=15)

# Log scale for size (models range from 0.17 to 89 MB)
ax.set_xscale("log")
ax.set_xlim(0.1, 150)
ax.set_ylim(95, 99.5)
ax.grid(True, alpha=0.3, which="both", linestyle=":")
ax.legend(loc="lower right", fontsize=10, framealpha=0.9)

plt.tight_layout()
plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
print(f"✓ Saved: {OUT_PATH}")