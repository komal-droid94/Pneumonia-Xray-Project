"""Step 1: preprocess the raw Kaggle images once and cache them.

    python -m src.prepare_data

- Applies grayscale + CLAHE + resize (see src/data.py for why).
- Writes small PNGs to data/processed/ so training on CPU isn't bottlenecked by
  decoding 2000x2000 JPEGs every epoch.
- Builds data/processed/metadata.csv with label, patient ID and pneumonia subtype.
- Merges Kaggle's tiny 16-image 'val' folder into the training pool: 16 images is far
  too few to validate on, so we use stratified k-fold cross-validation instead.
  The Kaggle 'test' folder stays untouched as the final held-out test set.
- Saves a class-distribution chart to outputs/figures/class_distribution.png.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

from . import config
from .data import IMG_EXTS, find_raw_root, load_and_clean, parse_patient_and_subtype


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=config.RAW_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=config.PROCESSED_DIR)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    config.ensure_dirs()
    raw_root = find_raw_root(args.raw_dir)
    print(f"Raw data: {raw_root}")

    rows, skipped = [], 0
    for split in ("train", "val", "test"):
        for label_idx, label in enumerate(config.CLASSES):
            folder = raw_root / split / label
            if not folder.is_dir():
                continue
            files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
            for src in tqdm(files, desc=f"{split}/{label}", leave=False):
                pool = "test" if split == "test" else "cv"
                rel = Path(pool) / label / (src.stem + ".png")
                dst = args.out_dir / rel
                try:
                    if args.overwrite or not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(dst), load_and_clean(src))
                except Exception as e:  # corrupt file -> skip but report
                    skipped += 1
                    print(f"  ! skipped {src.name}: {e}")
                    continue
                patient, subtype = parse_patient_and_subtype(src.name, label)
                rows.append(dict(rel_path=rel.as_posix(), label=label, label_idx=label_idx,
                                 patient_id=patient, subtype=subtype, orig_split=split, split=pool))

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "metadata.csv", index=False)

    print(f"\nSaved {len(df)} images to {args.out_dir} (skipped {skipped})")
    summary = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    print(summary)
    print("\nPatients per split:", df.groupby("split")["patient_id"].nunique().to_dict())
    print("Pneumonia subtypes:", df[df.label == "PNEUMONIA"].groupby(["split", "subtype"]).size().to_dict())
    cv = df[df.split == "cv"]
    ratio = (cv.label_idx == 1).sum() / max(1, (cv.label_idx == 0).sum())
    print(f"Imbalance in training pool: {ratio:.2f} PNEUMONIA per NORMAL image")

    ax = summary.plot(kind="bar", figsize=(6, 4), color=["#4C78A8", "#E45756"], rot=0)
    ax.set_title("Class distribution (cv = train+val pool, test = held-out)")
    ax.set_ylabel("Images")
    for c in ax.containers:
        ax.bar_label(c)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "class_distribution.png", dpi=150)
    print(f"Chart: {config.FIGURES_DIR / 'class_distribution.png'}")


if __name__ == "__main__":
    main()
