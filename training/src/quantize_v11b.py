"""
Quantize v1.1b (fine-tuned on merged data) to INT8 TFLite.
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
from src.agriyouthnet_context_plus import MultiHeadCrossAttention, MeanOverHeads

V11B_CKPT = PROJECT_ROOT / "training" / "models" / "agriyouthnet_v11b" / "best.keras"
MERGED_DIR = PROJECT_ROOT / "training" / "data" / "merged"
OUT_DIR = PROJECT_ROOT / "training" / "models" / "agriyouthnet_v11b"
IMG_SIZE = 224
CONTEXT_DIM = 4
NUM_CLASSES = 10
CROP_INDEX = {"maize": 0, "tomato": 1, "potato": 2, "other": 3}
CLASS_NAMES = [
    "Maize_Northern_Leaf_Blight", "Maize_Common_Rust", "Maize_Healthy",
    "Tomato_Early_Blight", "Tomato_Late_Blight", "Tomato_Leaf_Mold", "Tomato_Healthy",
    "Potato_Early_Blight", "Potato_Late_Blight", "Potato_Healthy",
]
CROP_PER_CLASS = ["maize","maize","maize","tomato","tomato","tomato","tomato",
                  "potato","potato","potato"]

CUSTOM_OBJECTS = {
    "MultiHeadCrossAttention": MultiHeadCrossAttention,
    "MeanOverHeads": MeanOverHeads,
}

model = tf.keras.models.load_model(
    str(V11B_CKPT), custom_objects=CUSTOM_OBJECTS,
    compile=False, safe_mode=False)
print(f"Loaded v1.1b: {model.count_params():,} params")

# Representative dataset from PlantDoc test images (real field distribution)
rep_files = []
for cls_name in CLASS_NAMES:
    cls_dir = MERGED_DIR / cls_name
    if not cls_dir.exists(): continue
    cls_idx = CLASS_NAMES.index(cls_name)
    crop_idx = CROP_INDEX[CROP_PER_CLASS[cls_idx]]
    for f in sorted(cls_dir.glob("pd_test_*"))[:10]:
        rep_files.append((str(f), crop_idx))

print(f"Representative dataset: {len(rep_files)} images")

def rep_gen():
    for path, crop_idx in rep_files:
        raw = tf.io.read_file(path)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
        img = tf.cast(img, tf.float32) / 255.0
        yield [
            img[None, ...],
            tf.one_hot(crop_idx, CONTEXT_DIM)[None, ...].numpy(),
        ]

# F32
c = tf.lite.TFLiteConverter.from_keras_model(model)
f32 = c.convert()
(OUT_DIR / "agriyouthnet_v11b_f32.tflite").write_bytes(f32)
print(f"F32: {len(f32)/1024:.2f} KB")

# INT8
c = tf.lite.TFLiteConverter.from_keras_model(model)
c.optimizations = [tf.lite.Optimize.DEFAULT]
c.representative_dataset = rep_gen
c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
c.inference_input_type = tf.float32
c.inference_output_type = tf.float32
int8 = c.convert()
(OUT_DIR / "agriyouthnet_v11b_int8.tflite").write_bytes(int8)
print(f"INT8: {len(int8)/1024:.2f} KB")

# Metadata
import json
meta = {
    "version": "1.1b",
    "trained_on": "PlantVillage(cap300) + PlantDoc(train+test)",
    "baseline_field_accuracy": 0.2958,
    "field_accuracy": 0.4507,
    "delta_pp": 15.49,
    "class_names": CLASS_NAMES,
    "context_dim": CONTEXT_DIM,
    "input_size": IMG_SIZE,
    "int8_size_kb": round(len(int8)/1024, 2),
}
(OUT_DIR / "agriyouthnet_v11b_int8.json").write_text(json.dumps(meta, indent=2))
print(f"Metadata: agriyouthnet_v11b_int8.json")