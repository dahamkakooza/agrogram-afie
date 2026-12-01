"""
Print exact per-layer parameter counts from the trained model.
Confirms the total (should be 140,938) and produces the breakdown
for Table 3.3 replacement.

Run: python training/src/check_parameters.py
"""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import sys
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))

import tensorflow as tf
from src.agriyouthnet_context_plus import MultiHeadCrossAttention, MeanOverHeads

MODEL_PATH = PROJECT_ROOT / "training" / "models" / "context_plus_4h_noaug" / "best.keras"

CUSTOM_OBJECTS = {
    "MultiHeadCrossAttention": MultiHeadCrossAttention,
    "MeanOverHeads": MeanOverHeads,
}


def main():
    print("=" * 70)
    print("Parameter Count Verification")
    print("=" * 70)

    if not MODEL_PATH.exists():
        print(f"Model not found: {MODEL_PATH}")
        return

    print(f"\nLoading: {MODEL_PATH.name}")
    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects=CUSTOM_OBJECTS,
        compile=False,
        safe_mode=False,
    )

    total = model.count_params()
    print(f"\nTotal parameters: {total:,}")

    print("\n" + "-" * 70)
    print(f"{'Layer name':<45} {'Output shape':<20} {'Params':>10}")
    print("-" * 70)

    running_total = 0
    for layer in model.layers:
        p = layer.count_params()
        running_total += p

        # Get output shape (first output if multi)
        try:
            out_shape = layer.output.shape
            if isinstance(out_shape, list):
                out_shape = out_shape[0]
            shape_str = str(tuple(out_shape))
        except Exception:
            shape_str = "n/a"

        # Only print layers with parameters OR important ones
        if p > 0 or "input" in layer.name.lower():
            print(f"{layer.name:<45} {shape_str:<20} {p:>10,}")

    print("-" * 70)
    print(f"{'TOTAL (summed)':<45} {'':<20} {running_total:>10,}")
    print(f"{'TOTAL (model.count_params())':<45} {'':<20} {total:>10,}")
    print("-" * 70)

    if running_total == total:
        print("\nMatch: Per-layer sum equals total.")
    else:
        print(f"\nMISMATCH: Sum {running_total:,} vs total {total:,}")
        print(f"         Difference: {total - running_total:,}")

    # Also count trainable vs non-trainable
    print(f"\nTrainable params:     {sum(tf.keras.backend.count_params(w) for w in model.trainable_weights):,}")
    print(f"Non-trainable params: {sum(tf.keras.backend.count_params(w) for w in model.non_trainable_weights):,}")

    # Save a markdown table for pasting into the report
    print("\n" + "=" * 70)
    print("MARKDOWN TABLE (for Table 3.3 replacement)")
    print("=" * 70)
    print()
    print("| Layer | Output Shape | Params |")
    print("|---|---|---|")
    for layer in model.layers:
        p = layer.count_params()
        if p > 0 or "input" in layer.name.lower():
            try:
                out_shape = layer.output.shape
                if isinstance(out_shape, list):
                    out_shape = out_shape[0]
                shape_str = str(tuple(out_shape))
            except Exception:
                shape_str = "n/a"
            print(f"| {layer.name} | {shape_str} | {p:,} |")
    print(f"| **Total** | | **{total:,}** |")


if __name__ == "__main__":
    main()