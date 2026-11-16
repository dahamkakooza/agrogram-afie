"""
Merge PlantVillage + PlantDoc into a single merged dataset.

Output structure:
  training/data/merged/<TargetClassName>/
    pv_<original>            ← from PlantVillage
    pd_train_<original>      ← from PlantDoc train/
    pd_test_<original>       ← from PlantDoc test/

Filename prefixes let us:
  - Track data source for per-domain metrics
  - Cap PlantVillage contribution during training
  - Identify field-domain images for held-out evaluation
  - Avoid train/test filename collisions
"""
import shutil
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # D:\agrogram-afie
PLANTVILLAGE_SRC = PROJECT_ROOT / "training" / "data" / "plantvillage"
PLANTDOC_SRC = Path("D:/datasets/PlantDoc-Dataset")
OUTPUT_DIR = PROJECT_ROOT / "training" / "data" / "merged"

# ─── PlantVillage mapping ─────────────────────────────────────────
# FIXED: source folder name (in plantvillage/) → target class name
PLANTVILLAGE_MAPPING = {
    "Corn_(maize)___Northern_Leaf_Blight": "Maize_Northern_Leaf_Blight",
    "Corn_(maize)___Common_rust_":         "Maize_Common_Rust",
    "Corn_(maize)___healthy":              "Maize_Healthy",
    "Tomato___Early_blight":               "Tomato_Early_Blight",
    "Tomato___Late_blight":                "Tomato_Late_Blight",
    "Tomato___Leaf_Mold":                  "Tomato_Leaf_Mold",
    "Tomato___healthy":                    "Tomato_Healthy",
    "Potato___Early_blight":               "Potato_Early_Blight",
    "Potato___Late_blight":                "Potato_Late_Blight",
    "Potato___healthy":                    "Potato_Healthy",
}

# ─── PlantDoc mapping (same for train and test) ───────────────────
PLANTDOC_MAPPING = {
    "Corn leaf blight":           "Maize_Northern_Leaf_Blight",
    "Corn rust leaf":             "Maize_Common_Rust",
    "Potato leaf early blight":   "Potato_Early_Blight",
    "Potato leaf late blight":    "Potato_Late_Blight",
    "Tomato Early blight leaf":   "Tomato_Early_Blight",
    "Tomato leaf late blight":    "Tomato_Late_Blight",
    "Tomato mold leaf":           "Tomato_Leaf_Mold",
    "Tomato leaf":                "Tomato_Healthy",
}

ALL_CLASSES = [
    "Maize_Northern_Leaf_Blight", "Maize_Common_Rust", "Maize_Healthy",
    "Tomato_Early_Blight", "Tomato_Late_Blight", "Tomato_Leaf_Mold", "Tomato_Healthy",
    "Potato_Early_Blight", "Potato_Late_Blight", "Potato_Healthy",
]

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def count_imgs(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(1 for f in folder.rglob("*") if f.suffix in IMG_EXTENSIONS)


def copy_with_prefix(src: Path, dst: Path, prefix: str) -> int:
    """Copy images from src to dst with prefix. Returns count copied."""
    if not src.exists():
        print(f"      ⚠️  src not found: {src}")
        return 0
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for f in src.rglob("*"):
        if f.suffix in IMG_EXTENSIONS:
            safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in f.name)
            target = dst / f"{prefix}_{safe}"
            if not target.exists():
                shutil.copy2(f, target)
                copied += 1
    return copied


def main():
    print("=" * 65)
    print("Merging PlantVillage + PlantDoc")
    print("=" * 65)

    if not PLANTVILLAGE_SRC.exists():
        print(f"❌ PlantVillage not found: {PLANTVILLAGE_SRC}")
        return
    if not PLANTDOC_SRC.exists():
        print(f"❌ PlantDoc not found: {PLANTDOC_SRC}")
        return

    if OUTPUT_DIR.exists():
        print(f"\nRemoving old merged dataset: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    print(f"\nOutput: {OUTPUT_DIR}\n")

    # ─── 1. PlantVillage ─────────────────────────────────────────
    print("[1/3] Copying PlantVillage...")
    for src_folder, target_class in PLANTVILLAGE_MAPPING.items():
        src = PLANTVILLAGE_SRC / src_folder
        dst = OUTPUT_DIR / target_class
        n = copy_with_prefix(src, dst, prefix="pv")
        if n == 0:
            print(f"  ❌ {target_class:<28} pv: {n:>4}  (from '{src_folder}')")
        else:
            print(f"  ✓  {target_class:<28} pv: {n:>4}  (from '{src_folder}')")

    # ─── 2. PlantDoc ─────────────────────────────────────────────
    print("\n[2/3] Copying PlantDoc (train + test)...")
    for split in ("train", "test"):
        print(f"\n  --- {split}/ ---")
        for src_folder, target_class in PLANTDOC_MAPPING.items():
            src = PLANTDOC_SRC / split / src_folder
            dst = OUTPUT_DIR / target_class
            n = copy_with_prefix(src, dst, prefix=f"pd_{split}")
            if n == 0:
                print(f"    ⚠️  {target_class:<28} pd_{split}: {n:>4}  (from '{src_folder}')")
            else:
                print(f"    ✓  {target_class:<28} pd_{split}: {n:>4}  (from '{src_folder}')")

    # ─── 3. Summary ──────────────────────────────────────────────
    print("\n[3/3] Final merged dataset summary")
    print("=" * 65)
    print(f"{'Class':<32} {'pv':>6} {'pd_tr':>6} {'pd_te':>6} {'total':>7}")
    print("-" * 65)

    totals = {"pv": 0, "pd_train": 0, "pd_test": 0}
    for cls in ALL_CLASSES:
        d = OUTPUT_DIR / cls
        pv    = len(list(d.glob("pv_*")))       if d.exists() else 0
        ptr   = len(list(d.glob("pd_train_*"))) if d.exists() else 0
        pte   = len(list(d.glob("pd_test_*")))  if d.exists() else 0
        total = pv + ptr + pte
        totals["pv"]       += pv
        totals["pd_train"] += ptr
        totals["pd_test"]  += pte
        warn = " ⚠️" if (ptr + pte) == 0 else ""
        print(f"{cls:<32} {pv:>6} {ptr:>6} {pte:>6} {total:>7}{warn}")

    print("-" * 65)
    grand = totals["pv"] + totals["pd_train"] + totals["pd_test"]
    print(f"{'TOTAL':<32} {totals['pv']:>6} {totals['pd_train']:>6} "
          f"{totals['pd_test']:>6} {grand:>7}")

    # ─── Warnings ────────────────────────────────────────────────
    print("\n" + "=" * 65)
    missing_field = [c for c in ALL_CLASSES
                     if (not (OUTPUT_DIR / c).exists()) or
                        (len(list((OUTPUT_DIR / c).glob("pd_train_*"))) +
                         len(list((OUTPUT_DIR / c).glob("pd_test_*"))) == 0)]
    if missing_field:
        print("⚠️  Classes with ZERO field-domain (PlantDoc) images:")
        for c in missing_field:
            print(f"   - {c}")
        print("\n   These classes will only have lab-clean PlantVillage data.")
        print("   Prioritise these in your field collection.")

    print(f"\n✓ Merged dataset ready at: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()