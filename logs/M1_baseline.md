# M1 Baseline — v1.0 Field Accuracy Measurement

**Date:** 2026-10-24
**Test:** Merged dataset (PlantVillage cap=300/class + PlantDoc train) with 20/80 train/val split

## Results

| Metric | Value | Interpretation |
|---|---|---|
| Val accuracy (mixed: 80% lab, 20% field) | 80.19% | Expected given ~30% field accuracy |
| **Field-proxy accuracy (PlantDoc test, 71 images)** | **29.58%** | **True field accuracy** |

## The Domain Gap (M1 must close this)

| Dataset | Accuracy | Sample size |
|---|---|---|
| PlantVillage (lab) | ~98% (v1.0 training log) | 930 val images |
| PlantDoc (real field) | **29.58%** | 71 test images |
| **Gap** | **~68 pp** | — |

## Interpretation

The v1.0 model was trained on PlantVillage only. When exposed to real field images from PlantDoc (different backgrounds, lighting, camera, leaf orientation), accuracy collapses to ~30%.

**This is the fundamental problem M1 addresses.** No amount of model architecture improvement solves it — the model needs exposure to field-domain data.

## What v1.1 (fine-tuning) must achieve

- Field-proxy accuracy ≥ 65% (10x improvement on gap closure)
- Val accuracy (mixed) ≥ 88% (no collapse)
- No regression on PlantVillage (can't sacrifice lab accuracy for field)

## Baseline comparison table (for M1 final report)

| Model | Lab accuracy | Field accuracy | Field/Val gap |
|---|---|---|---|
| v1.0 | ~98% | **29.58%** | **68 pp** |
| v1.1 (target) | ≥95% | ≥65% | ≤30 pp |