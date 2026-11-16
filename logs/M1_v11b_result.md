# M1 v1.1b — Fine-tuning Result

**Date:** 2026-10-24
**Training time:** ~7 min (CPU)
**Strategy:** No augmentation, no frozen BN, lr=1e-5, 8 epochs

## Result

| Metric | Baseline (v1.0) | After v1.1b | Delta |
|---|---|---|---|
| Val accuracy (mixed) | 80.19% | 84.29% | +4.10 pp |
| **Field-proxy (PlantDoc test)** | **29.58%** | **45.07%** | **+15.49 pp** |
| Best epoch | — | 7/8 | — |

## Per-class field accuracy (epoch 7, best)

| Class | Accuracy | Assessment |
|---|---|---|
| Maize_Northern_Leaf_Blight | 8/12 (67%) | Good |
| Maize_Common_Rust | 6/10 (60%) | Good |
| Potato_Early_Blight | 5/8 (63%) | Good |
| Tomato_Late_Blight | 5/10 (50%) | Borderline |
| Tomato_Early_Blight | 3/9 (33%) | Weak |
| Tomato_Healthy | 2/8 (25%) | Very weak |
| Tomato_Leaf_Mold | 1/6 (17%) | Very weak |
| Potato_Late_Blight | 1/8 (13%) | Critical |
| Maize_Healthy | — | No test data |
| Potato_Healthy | — | No test data |

## Interpretation

Fine-tuning on 806 PlantDoc field images improved field accuracy by **52% relative**. This validates the strategy: **fine-tuning on field-domain data reduces the lab-to-field gap**.

However, 45% is not deployment-ready. The remaining 20 pp gap requires:
1. Field data collection (300+ Ugandan images, prioritize 5 weak classes)
2. DANN or background augmentation (optional experiment)
3. Retrain v1.3 with merged Ugandan field data

## Files

- `training/models/agriyouthnet_v11b/best.keras` — best checkpoint (epoch 7)
- `training/models/agriyouthnet_v11b/agriyouthnet_v11b_int8.tflite` — quantized for deployment
- `training/logs/agriyouthnet_v11b/history.csv` — full training history