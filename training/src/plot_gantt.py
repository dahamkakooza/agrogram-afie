"""
Generate the 12-week capstone research timeline Gantt chart.

Produces: fig_1_1_gantt_chart.png

Run: python training/src/plot_gantt.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = PROJECT_ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Task schedule ──
# (label, start_week, end_week, phase_index)
# Weeks are 1-indexed. A task in week 1 only = (1, 1). Week 3–4 = (3, 4).
TASKS = [
    # Phase 1: Dataset & Baseline
    ("Dataset preparation & verification",         1,  1, 0),
    ("Baseline benchmarking (5 models)",           1,  2, 0),

    # Phase 2: Model Development
    ("AgriYouthNet-Context+ design",               3,  3, 1),
    ("Initial training & evaluation",              3,  4, 1),

    # Phase 3: Ablation & Quantization
    ("Systematic ablation studies",                5,  6, 2),
    ("INT8 post-training quantization",            5,  6, 2),

    # Phase 4: Deployment
    ("FastAPI backend integration",                7,  7, 3),
    ("Android application development",            7,  8, 3),
    ("End-to-end pipeline testing",                8,  8, 3),

    # Phase 5: Field Data & Verification
    ("Exploratory field data collection",          9, 10, 4),
    ("Field domain verification",                  9, 10, 4),

    # Phase 6: Documentation
    ("Acceptance testing protocol design",        11, 11, 5),
    ("Report writing & final submission",         11, 12, 5),
]

# ── Phase metadata ──
PHASES = [
    ("Dataset & Baseline",      "#1976d2"),
    ("Model Development",       "#388e3c"),
    ("Ablation & Quantization", "#f57c00"),
    ("Deployment",              "#7b1fa2"),
    ("Field Data",              "#00838f"),
    ("Documentation",           "#c62828"),
]

# Milestones: week, label, task_index (which row to place marker)
MILESTONES = [
    (4,  "v1.0\nmodel",    3),   # end of initial training
    (6,  "INT8\nready",    5),   # end of quantization
    (8,  "APK\ndeployed",  7),   # end of Android deployment
    (12, "Final\nsubmit", 12),   # end of documentation
]


def main():
    print("Generating Gantt chart...")

    n = len(TASKS)
    fig, ax = plt.subplots(figsize=(13, 7.5))

    # Plot horizontal bars
    for i, (label, start, end, phase_idx) in enumerate(TASKS):
        y = n - 1 - i  # top-down ordering
        width = end - start + 1
        color = PHASES[phase_idx][1]
        ax.barh(y, width, left=start - 0.5, height=0.65,
                color=color, edgecolor="black", linewidth=0.6,
                alpha=0.85, zorder=3)

    # Milestones (diamonds)
    for week, mlabel, task_idx in MILESTONES:
        y = n - 1 - task_idx
        ax.scatter(week + 0.5, y, marker="D", s=180,
                   color="gold", edgecolors="black", linewidths=1.2,
                   zorder=6, clip_on=False)
        ax.annotate(mlabel, (week + 0.5, y),
                    textcoords="offset points", xytext=(0, -22),
                    fontsize=8, ha="center", fontweight="bold",
                    color="#333")

    # Y-axis (task labels)
    ax.set_yticks(range(n))
    ax.set_yticklabels([t[0] for t in reversed(TASKS)], fontsize=10)
    ax.set_ylim(-0.7, n - 0.3)

    # X-axis (weeks)
    ax.set_xticks(range(1, 14))
    ax.set_xticklabels([f"W{i}" if i <= 12 else "" for i in range(1, 14)],
                       fontsize=10)
    ax.set_xlim(0.5, 12.5)
    ax.set_xlabel("Project week", fontsize=12, fontweight="bold")
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")

    # Grid lines between weeks
    for w in range(1, 13):
        ax.axvline(w + 0.5, color="gray", linestyle=":", linewidth=0.6,
                   alpha=0.4, zorder=0)

    # Phase legend
    legend_handles = [
        mpatches.Patch(color=color, label=name, alpha=0.85,
                       edgecolor="black", linewidth=0.6)
        for name, color in PHASES
    ]
    ax.legend(handles=legend_handles, loc="lower center",
              bbox_to_anchor=(0.5, -0.18), ncol=6, fontsize=9,
              frameon=False, columnspacing=1.5)

    # Title
    ax.set_title(
        "Figure 1.1: Capstone Research Timeline (12 weeks, September–November 2026)",
        fontsize=13, fontweight="bold", pad=40,
    )

    # Remove chart borders
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(left=False, bottom=False)

    plt.tight_layout()
    out = OUT_DIR / "fig_1_1_gantt_chart.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"  Saved: {out}")
    print(f"  Tasks plotted: {len(TASKS)}")
    print(f"  Phases: {len(PHASES)}")
    print(f"  Milestones: {len(MILESTONES)}")


if __name__ == "__main__":
    main()