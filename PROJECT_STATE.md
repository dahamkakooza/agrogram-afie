---BEGIN---
# Project State — AgriYouthNet-Context+

**Document version:** v1.0 (Capstone deliverable)  
**Date:** October 2026  
**Author:** Kakooza Mahad  
**Purpose:** Snapshot of the system as built. Establishes the baseline for M1 (field accuracy improvement).

---

## 1. Current Version: v1.0

**Status:** Capstone submitted (final product delivery)

**What v1.0 does:**
An ultra-lightweight plant disease classifier deployed as a native Android app with a FastAPI backend. Diagnoses 10 diseases across maize, tomato, and potato. Runs fully offline on entry-level Android devices. Syncs to PostgreSQL when online.

**What v1.0 doesn't do (yet):**
- Reliable field accuracy (struggles on real leaf photos)
- Weather context integration
- Pesticide recommendations
- Market price tracking

---

## 2. System Inventory (What's Built)

### 2.1 Machine Learning

| Component | Location | Status |
|---|---|---|
| Model architecture | `training/src/agriyouthnet_context_plus.py` | ✅ Complete |
| Training pipeline | `training/src/train_numpy.py` | ✅ Working |
| Ablation pipeline | `training/src/train_ablations.py` | ✅ 6 variants trained |
| Quantization | `training/src/quantize.py` | ✅ INT8 conversion verified |
| Per-class diagnostics | `training/src/per_class_eval.py` | ✅ Complete |
| TFLite multi-IO tests | `training/tests/test_tflite_multi_io.py` | ✅ Passing |

**Model artifacts:**
- `models/agriyouthnet_context_plus_int8.tflite` (176.82 KB)
- `models/agriyouthnet_context_plus_int8.json` (metadata)
- Trained weights (not in git): `training/models/context_plus_4h_noaug/best.keras`

### 2.2 Backend (AFIE Integration)

| Component | Location | Status |
|---|---|---|
| Diagnosis routes | `src/api/routes/diagnosis.py` | ✅ 9 endpoints, all 200 OK |
| Model loader | `src/ml/disease_model.py` | ✅ Loads at startup |
| Database models | `src/data/database/models_diagnosis.py` | ✅ 2 tables |
| Pydantic schemas | `src/api/schemas/diagnosis.py` | ✅ Complete |
| Settings | `src/config/settings.py` | ✅ `feature_disease_diagnosis` flag |

**Verified endpoints:**