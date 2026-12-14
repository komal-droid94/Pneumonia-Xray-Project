"""Download the Kaggle chest X-ray dataset into data/chest_xray (≈2.3 GB).

    python download_data.py

Skip this if you already have the data — just copy your existing chest_xray folder
into data/ so that data/chest_xray/train/NORMAL exists.
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "data" / "chest_xray"


def main():
    if (DEST / "train" / "NORMAL").is_dir():
        print(f"Dataset already present at {DEST}")
        return
    import kagglehub
    print("Downloading (~2.3 GB, this can take several minutes)...")
    src = Path(kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia"))
    # the archive contains chest_xray/ (and sometimes chest_xray/chest_xray/ + __MACOSX)
    candidates = [p.parent for p in src.rglob("train")
                  if (p / "NORMAL").is_dir() and "__MACOSX" not in p.parts]
    if not candidates:
        raise SystemExit(f"Could not find train/NORMAL inside {src}")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(candidates[0], DEST, ignore=shutil.ignore_patterns("__MACOSX", ".DS_Store"))
    for split in ("train", "val", "test"):
        counts = {c: len(list((DEST / split / c).glob("*.jpeg"))) for c in ("NORMAL", "PNEUMONIA")}
        print(f"{split:5s} {counts}")
    print(f"Done. Dataset copied to {DEST}")


if __name__ == "__main__":
    main()
