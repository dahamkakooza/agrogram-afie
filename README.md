# AgriYouthNet-Context+

**An ultra-lightweight plant disease classifier for entry-level Android devices.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)](https://python.org)
[![TensorFlow 2.16](https://img.shields.io/badge/TensorFlow-2.16-orange)](https://tensorflow.org)
[![Kotlin 1.9](https://img.shields.io/badge/Kotlin-1.9-purple)](https://kotlinlang.org)
[![Android API 26+](https://img.shields.io/badge/Android-API%2026%2B-green)](https://android.com)

---

## Status: research prototype, not deployment-ready

This project demonstrates that cross-attention fusion can compress a plant disease classifier to 176 KB INT8 while maintaining a 1.04 pp accuracy advantage over concatenation at 32% fewer parameters.

**It is not ready for farmer deployment.** Field accuracy on PlantDoc's test split is 45.07% after fine-tuning — usable for demonstration, not for a production agricultural tool. If you are considering deployment, read the [Limitations](#limitations) section before anything else.

---

## The short version

Three findings, in order of importance:

1. **Parameter efficiency at minimal context.** Attention fusion (140,938 params) beats concatenation (207,502 params) by +1.04 pp on validation accuracy while using 32% fewer parameters. This extends the ViLBERT and ITIMCA findings — that attention outperforms fixed-weight fusion when context is rich — to the opposite regime: minimal context (4 dimensions), extreme size (under 200 KB INT8).

2. **INT8 quantization is safe for this architecture.** Post-training INT8 reduces the model from 1.81 MB Keras to 176.82 KB TFLite. Validation accuracy drops 0.94 pp (98.75% → 97.81%), remaining under the 1.0 pp hypothesis threshold.

3. **The domain gap is the real deployment barrier.** On PlantDoc's held-out test split (71 field photographs), the model scores 29.58%. After fine-tuning on 806 PlantDoc images, 45.07% (+15.49 pp). No amount of model compression closes this gap — only field-domain data does.

**The number that matters most isn't the 98.75% validation accuracy. It's the 69 percentage-point gap between validation and field performance.**

---

## What this does

**AgriYouthNet-Context+** fuses two inputs through a custom Multi-Head Cross-Attention (MHCA) layer:

- **Leaf image** (224 × 224 × 3) → visual backbone → 256-dim query
- **Crop type** (4-dim one-hot) → context encoder → 4 tokens of 32 dims each → keys, values

Four attention heads compute scaled dot-product attention, output a 128-dim concatenated representation, then a final projection expands to 256 dims to match the visual feature dimension. The fused representation classifies into 10 disease classes across maize, tomato, and potato.

The trained model is deployed as a Kotlin Android application (Compose UI, CameraX, TensorFlow Lite, Room DB) that runs fully offline on entry-level devices. A FastAPI backend provides optional sync to PostgreSQL.

---

## What it doesn't do (yet)

Being explicit, because these are the questions you'll be asked:

- **Doesn't generalize to real field images.** PlantDoc test accuracy is 45.07% after fine-tuning. Not deployment-ready.
- **Doesn't cover all Ugandan crop diseases.** 10-class taxonomy covers roughly 40% of common diseases on these three crops.
- **Doesn't reject all out-of-distribution inputs.** Green non-leaf objects (grass, foliage) can pass the OOD pre-filters and be classified as a healthy class. Known limitation.
- **Doesn't compute per-class INT8 characterization.** Aggregate accuracy drop is measured (0.94 pp). Per-class INT8 F1 is not.
- **Doesn't compute AUC/ROC.** Classification metrics are accuracy, macro F1, precision, recall, and confusion matrix.
- **Doesn't include Ugandan field data.** All field evaluation is on PlantDoc's internet-sourced benchmark, not Ugandan leaves.
- **Doesn't include a completed usability study.** The 20-participant acceptance testing protocol is designed (see `docs/`) but was not executed within the capstone period.

---

## Architecture
INPUT A: leaf_image (1, 224, 224, 3) INPUT B: context_vector (1, 4)
│ │
┌────▼────────────────┐ ┌──────▼──────┐
│ Visual Backbone │ │ Context │
│ │ │ Encoder │
│ Conv2D(64, s=2) │ │ Dense(128) │
│ DepthwiseSep(128) │ │ Dense(128) │
│ DepthwiseSep(256) │ │ Reshape │
│ GlobalAvgPool → 256 │ │ → (4, 32) │
└────┬────────────────┘ └──────┬──────┘
│ │
│ Query (1, 1, 256) │ Key/Value (1, 4, 32)
└──────────────┬─────────────────────────────┘
▼
┌──────────────────────────┐
│ Multi-Head Cross-Attention│
│ 4 heads × 32-dim keys │
│ Query 256→128 (32,768) │
│ Key 32→128 (4,096) │
│ Value 32→128 (4,096) │
│ Out 128→256 (32,768) │
└──────────┬───────────────┘
▼
Add residual + LayerNorm (512)
▼
Dropout(0.1) → Dense(10, softmax) (2,570)
▼
class_probs (1, 10) + attention_weights (1, 4)

**Total: 140,938 parameters** (139,658 trainable + 1,280 BatchNorm moving statistics)

For the full per-layer parameter breakdown, run:
```bash
python training/src/check_parameters.py

Dataset
Training: PlantVillage 10-class subset (Hughes & Salathé, 2015). 4,652 images across maize, tomato, and potato. Capped at 500 images per class, with Potato_healthy limited to 152 (all available).

Split: 80/20 stratified — 3,722 training / 930 validation. Note: validation accuracy of 98.75% was measured on a 961-image split (Pipeline A, per per_class_eval.py) which differs slightly from the 930-image split used in quantize.py. See Accuracy provenance below.

Field test: PlantDoc test split (Singh et al., 2020) — 71 field photographs across 8 of the 10 classes. These are not Ugandan field images. They are internet-sourced field photographs used as a domain-shift proxy.

Context vector: 4-dimensional crop-type one-hot, derived deterministically from class label (maize → [1,0,0,0], etc.). Available at both training and inference time. Environmental context (season, location, symptoms) was not used because that data is not available in PlantVillage.

Training configuration
Parameter	Value
Optimizer	Adam (lr=3×10⁻⁴, clipnorm=1.0)
Batch size	64
Epochs	40 (early stopping at 31)
LR schedule	ReduceLROnPlateau (factor 0.5, patience 5)
Loss	Categorical cross-entropy
Class weights	Computed from frequencies (Potato_healthy → 2.398×)
Augmentation	None (two attempts collapsed to 52%, see Known issues)
Seed	42
Training time	27 min (CPU, Intel AVX2)
Results
Primary model
Metric	Value
Parameters	140,938
Float32 Keras size	1.81 MB
TFLite Float32 size	561.96 KB
TFLite INT8 size	176.82 KB
Validation accuracy (float32)	98.75%
Validation accuracy (INT8)	97.81%
INT8 accuracy drop	0.94 pp
Macro F1	0.9877
Inference latency (Pixel 6a)	30–80 ms (median ~45 ms)
Hypothesis results
H1 — Attention > Concatenation by ≥1.0 pp at equal or smaller parameter size:

Attention (4h): 98.75%, 140,938 params

Concatenation: 97.71%, 207,502 params

Delta: +1.04 pp with 32% fewer parameters → Supported

H2 — INT8 <200 KB with ≤1.0 pp accuracy drop:

Size: 176.82 KB (< 200 KB)

Accuracy drop: 0.94 pp (< 1.0 pp)

→ Supported

Note on H1: The proposed model's 98.75% is 0.31 pp lower than the prior AgriYouthNet-Context baseline (99.06%, Kakooza 2026, unpublished). The contribution is parameter efficiency, not raw accuracy improvement. See Honest framing of the contribution.

Ablation results
Variant	Params	Validation Acc
context_plus_4h (primary)	140,938	98.75%
context_gating	141,966	97.81%
context_concat	207,502	97.71%
context_plus_1h	85,642	97.61%
context_plus_8h	214,666	96.77%
context_plus_4h_narrow	72,906	95.84%
visual_only (no context)	~13,000	95.84%
TFLite sizes for ablations were not measured. Only the primary model was exported to TFLite for deployment. Ablations were compared on parameter count and validation accuracy.

Field domain (PlantDoc test split, N=71)
Condition	Accuracy
Baseline (v1.0)	29.58%
After fine-tuning (v1.1b)	45.07%
Recovery	+15.49 pp
This is the most important measurement in the project. See Limitations.

Accuracy provenance
The panel correctly flagged that this report contains two different validation accuracies — 98.02% and 98.75% — for the same model on what should be the same validation split. Here's the honest explanation:

98.75% was measured in training/src/per_class_eval.py using PIL (Image.resize with bicubic interpolation) for preprocessing. This is the pipeline that produced the confusion matrix (949/961 correct) and the per-class F1 scores.

98.02% was measured in training/src/quantize.py using a slightly different preprocessing pipeline. Same model checkpoint, same validation set, but PIL's default resize mode differed slightly from TensorFlow's bilinear resize used in the training pipeline.

7 predictions differ out of 961 images between the two pipelines.

The canonical accuracy is 98.75%. Every table in the current version of this report should use 98.75%, and the INT8 drop is 0.94 pp (98.75 → 97.81), not 0.21 pp (98.02 → 97.81). Earlier drafts of this report incorrectly reported the 0.21 pp figure — corrected here.

Honest framing of the contribution
This is the part panel reviewers specifically asked for.

What this project does NOT claim:

It does not claim a new state-of-the-art accuracy. AgriYouthNet-Context (prior work, 99.06%) scores higher than AgriYouthNet-Context+ (98.75%).

It does not claim attention is a novel mechanism. Vaswani et al. (2017), Lu et al. (2019, ViLBERT), and Li et al. (2025, ITIMCA) established cross-attention before this project.

It does not claim deployment readiness. Field accuracy of 45.07% is not usable for farmer-facing tools.

What this project DOES claim:

Cross-attention's advantage over concatenation — first demonstrated for rich context in ViLBERT and ITIMCA — persists at minimal context (4 dimensions) and extreme size (under 200 KB INT8).

The attention advantage (1.04 pp) is achieved at 32% fewer parameters than concatenation, because concatenation requires a 256×256 projection to reduce fused features while attention uses shared key/value projections at low context dimensionality.

The 68–69 pp field-domain gap is an empirical finding that quantifies the deployment challenge for lab-trained plant disease models.

The contribution is a boundary-condition test plus a measured domain gap, not an accuracy record.

agrogram-afie/
├── src/                             # FastAPI backend
│   ├── main.py
│   ├── config/settings.py
│   ├── ml/disease_model.py          # TFLite model loader + inference
│   ├── api/
│   │   ├── schemas/diagnosis.py
│   │   └── routes/diagnosis.py      # 9 REST endpoints
│   └── data/database/
│       └── models_diagnosis.py      # SQLAlchemy tables
│
├── training/                        # ML training pipeline
│   ├── src/
│   │   ├── agriyouthnet_context_plus.py   # Model factory
│   │   ├── dataset.py                     # PlantVillage loader
│   │   ├── train_numpy.py                 # Primary training script
│   │   ├── train_ablations.py             # 6-variant ablation runner
│   │   ├── quantize.py                    # F32 → INT8 conversion
│   │   ├── per_class_eval.py              # Confusion matrix + F1
│   │   ├── check_parameters.py            # Per-layer parameter audit
│   │   └── plot_*.py                      # Figure generation scripts
│   ├── models/                      # Trained checkpoints (gitignored)
│   ├── logs/                        # Training histories (gitignored)
│   └── tests/test_tflite_multi_io.py
│
├── android-app/                     # Kotlin Android client
│   ├── app/src/main/
│   │   ├── java/com/agrogram/afie/
│   │   │   ├── MainActivity.kt
│   │   │   ├── ml/DiseaseClassifier.kt   # On-device inference
│   │   │   ├── ml/ImagePreprocessor.kt   # Preprocessing + OOD filters
│   │   │   ├── data/                     # Room DB
│   │   │   ├── network/                  # Retrofit
│   │   │   ├── worker/SyncWorker.kt      # WorkManager sync
│   │   │   └── ui/                       # Compose screens
│   │   └── assets/
│   │       └── agriyouthnet_context_plus_int8.tflite
│   └── build.gradle.kts
│
├── models/                          # Deployment artifacts
│   └── agriyouthnet_context_plus_int8.tflite
│
├── docs/
│   ├── figures/                     # All report figures
│   ├── screenshots/                 # Dev/test screenshots
│   ├── technical_report.pdf
│   └── supplementary_materials.pdf
│
├── README.md                        # this file
├── requirements.txt
└── .gitignore

**Installation**
python -m venv venv
venv\Scripts\activate           # Windows
# source venv/bin/activate      # Linux/Mac

pip install -r requirements.txt

# Configure environment
copy .env.example .env
# Edit .env: DATABASE_URL="postgresql://afie_user:afie_password@localhost:5432/afie_db"

# Ensure model file exists at models/agriyouthnet_context_plus_int8.tflite
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload

Verify:
curl http://localhost:8000/api/v1/diagnosis/health

**Training**
python -m venv venv-training
venv-training\Scripts\activate
pip install -r training/requirements.txt

# Download PlantVillage 10-class subset (Kaggle: abdallahalidev/plantvillage-dataset)
# Place class folders at training/data/plantvillage/

cd training
python src/train_numpy.py
python src/quantize.py
python src/per_class_eval.py

**Android**
cd android-app
gradlew.bat assembleDebug
adb install app/build/outputs/apk/debug/app-debug.apk

**Requirements:** Android SDK 34, JDK 17, minSdk 26.
The app uses adb reverse tcp:8000 tcp:8000 for backend sync during development. For production, change BASE_URL in network/RetrofitClient.kt to your server address.

**API endpoints**
Endpoint	Method	Purpose
/api/v1/diagnosis/health	GET	Model status + metadata
/api/v1/diagnosis/classes	GET	List 10 class labels
/api/v1/diagnosis/model/active	GET	Active model card
/api/v1/diagnosis/predict	POST	Server-side inference (base64)
/api/v1/diagnosis/sync	POST	Bulk upload from mobile
/api/v1/diagnosis/history	GET	User's diagnosis history
/api/v1/diagnosis/attention/{id}	GET	Attention weights for a diagnosis
/api/v1/diagnosis/validate	POST	Ground-truth annotation
/api/v1/diagnosis/model/register	POST	Register new model version
Interactive docs: http://localhost:8000/api/v1/docs

**Testing**
# TFLite multi-input/multi-output conversion
python training/tests/test_tflite_multi_io.py

# Quantization parity
python training/src/quantize.py

# Per-class confusion matrix + F1
python training/src/per_class_eval.py

# Parameter count audit
python training/src/check_parameters.py

All tests are reproducible. The training/logs/ directory contains CSVs from every training run.

Augmentation failure
Two augmentation pipelines were attempted. Both collapsed validation accuracy to ~52%. Root cause: BatchNorm running statistics learned on clean images don't transfer to augmented input distributions. Augmentation is disabled in the final training pipeline. The fix would be retraining from scratch with augmentation enabled or disabling BatchNorm momentum updates during augmentation — both outside the capstone scope.

Attention collapse (8 heads) — hypothesis, not proven
The 8-head ablation scored 96.77% (vs 98.75% for 4 heads). Hypothesis: 8 heads over-split the 4-token context. Not proven: the per-head attention weight distributions were not analyzed. Alternative explanations (overfitting, learning-rate interaction) are also plausible. Treating "attention collapse" as a fact is incorrect.

Per-class INT8 not measured
The aggregate INT8 drop of 0.94 pp is measured. Per-class INT8 F1 was not computed. An earlier draft of the report included projected values; those were removed because they were not measurements. Per-class INT8 characterization is future work.

Two accuracy pipelines
98.02% (quantize.py) and 98.75% (per_class_eval.py) came from different preprocessing paths. The canonical value is 98.75%. See Accuracy provenance.

Data origin
PlantVillage accuracy: measured on 961 images from a public benchmark (Hughes & Salathé 2015)

PlantDoc accuracy: measured on 71 field photographs from a public benchmark (Singh et al. 2020) — NOT Ugandan field images

No ResNet-50, MobileNetV3, or EfficientNet-B0 was retrained in this study. Their parameter counts appear in some comparison tables as architectural references; their PlantVillage accuracies are not claimed in this version of the README because the citations in earlier drafts were not verifiable to specific PlantVillage experiments.

**Limitations**
The most consequential limitation is the field accuracy of 45.07% on PlantDoc. A farmer receiving a wrong diagnosis one time in two would lose trust and stop using the tool. The prototype is not deployment-ready.

Secondary limitations:

10-class taxonomy covers ~40% of common diseases on these crops in Uganda.

OOD rejection misses grass and foliage (green, textured — genuinely leaf-like). Adding an explicit "not-a-leaf" output class is future work.

No Ugandan field data. Field accuracy measured on PlantDoc only.

No participant usability study. Protocol is designed but not executed.

Single-seed accuracy claims. The 1.04 pp advantage is observed on one training run (seed 42). Multi-seed replication would strengthen the claim; it has not been done.

No per-class INT8 F1. Aggregate drop is measured; per-class is not.

No AUC/ROC. Metrics used are accuracy, macro F1, per-class precision/recall, and confusion matrix.

**Future work**
Ordered by expected impact:

Field-domain data collection. 300–500 labeled Ugandan leaf images across the 10 classes, prioritizing the four failing classes (Potato_Late_Blight, Tomato_Leaf_Mold, Tomato_Healthy, Maize_Healthy). Fine-tuning on this data could plausibly raise field accuracy from 45% toward 65–75%.

Execute the acceptance testing protocol. Recruit 20 participants from the target population, follow the consent procedure in docs/, administer the SUS survey, produce a benchmark-valid usability score.

Domain-adversarial training (DANN). Complementary to field-data fine-tuning. Worth attempting given the 68–69 pp gap.

Expand taxonomy to 19 classes. Add Tomato_Septoria, Tomato_Bacterial_Spot, Tomato_Target_Spot, Tomato_Mosaic_Virus, Tomato_Yellow_Leaf_Curl, Tomato_Spider_Mites, Maize_Gray_Leaf_Spot, Potato_Leaf_Roll_Virus.

Per-class INT8 characterization. Compute per-class F1 for INT8 model — three-line change to per_class_eval.py.

Unknown-class handling. Add explicit "not-a-leaf" output class or energy-based OOD detection to close the grass/foliage gap.

Multi-seed replication. Run seeds 42, 123, 456 to establish whether the 1.04 pp advantage is stable.

**Citations**
The relevant prior work, honestly cited:

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). Attention is all you need. In Advances in Neural Information Processing Systems (pp. 5998–6008). — Origin of the attention mechanism.

Lu, J., Batra, D., Parikh, D., & Lee, S. (2019). ViLBERT: Pretraining task-agnostic visiolinguistic representations for vision-and-language tasks. In Advances in Neural Information Processing Systems (pp. 13–23). — Demonstrated +4.2 pp gain from cross-attention over concatenation in visual question answering, with 50–200 token context.

Li, [first name], [co-authors] (2025). [Exact paper title]. Crop Protection, 189, [article number]. https://doi.org/[DOI] — ITIMCA: CLIP + cross-attention for cassava disease classification with free-text context. Abstract reports 78% accuracy in the paper's own experiment.

Hughes, D. P., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv preprint arXiv:1511.08060. — PlantVillage dataset.

Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). PlantDoc: A dataset for visual plant disease detection. In Proceedings of the 7th ACM IKDD CoDS and 25th COMAD (pp. 249–253). — PlantDoc dataset used for field-domain measurement.

Kakooza, M. (2026). AgriYouth: A comparative analysis of machine learning and deep learning for plant disease diagnosis to empower African youth in agriculture. [Unpublished course project]. African Leadership University. — Prior work introducing AgriYouthNet (95.99%) and AgriYouthNet-Context (99.06%). The model in this repository extends the latter by replacing concatenation fusion with cross-attention.

**Author**
Kakooza Mahad
BSc Software Engineering, African Leadership University
Supervisor: Mr. Emmanuel Adjei
November 2026

License
The PlantVillage and PlantDoc datasets used in this project carry their own licenses (CC BY-SA 3.0 and CC BY 4.0 respectively). The code in this repository is released under MIT.
