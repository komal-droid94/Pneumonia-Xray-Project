"""Data loading and medical-image preprocessing.

Preprocessing pipeline (same for training, evaluation and the Streamlit app):
  1. Load as single-channel grayscale (X-rays carry no color information).
  2. CLAHE (Contrast Limited Adaptive Histogram Equalization) to even out exposure
     differences between machines and make lung texture/opacities more visible.
  3. Resize (cached at 256 px shortest side, then to 224x224 for the network).
     We resize the whole image instead of center-cropping so the lateral lung edges
     (where consolidation often sits) are never cut off.
  4. Repeat the gray channel 3x and normalize with ImageNet mean/std, because the
     backbone was pretrained on ImageNet RGB images.

Augmentation (training only) is deliberately mild and anatomically plausible:
small rotations/shifts/zoom and brightness/contrast jitter. We do NOT flip
horizontally: the heart sits on the left, and a mirrored chest is not a real
patient (it would teach the model an impossible anatomy).
"""
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from . import config

IMG_EXTS = {".jpeg", ".jpg", ".png"}


# --------------------------------------------------------------------------- #
# Image-level preprocessing
# --------------------------------------------------------------------------- #
def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return clahe.apply(gray)


def resize_shortest(gray: np.ndarray, size: int = config.CACHE_SIZE) -> np.ndarray:
    h, w = gray.shape[:2]
    scale = size / min(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(gray, (new_w, new_h), interpolation=interp)


def load_and_clean(path_or_pil) -> np.ndarray:
    """Any image (path or PIL) -> CLAHE-enhanced uint8 grayscale, shortest side 256."""
    img = path_or_pil if isinstance(path_or_pil, Image.Image) else Image.open(path_or_pil)
    gray = np.array(img.convert("L"))
    gray = apply_clahe(gray)
    return resize_shortest(gray)


# --------------------------------------------------------------------------- #
# Tensor transforms
# --------------------------------------------------------------------------- #
def get_transforms(train: bool, img_size: int = config.IMG_SIZE):
    common_tail = [
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ]
    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            *common_tail,
        ])
    return transforms.Compose([transforms.Resize((img_size, img_size)), *common_tail])


def preprocess_for_inference(pil_img: Image.Image, img_size: int = config.IMG_SIZE):
    """Returns (input_tensor[1,3,H,W], rgb_float[H,W,3] in 0..1 for Grad-CAM overlay)."""
    return tensor_from_clean_gray(load_and_clean(pil_img), img_size)


def tensor_from_clean_gray(gray: np.ndarray, img_size: int = config.IMG_SIZE):
    """For images that are already CLAHE'd (e.g. the cached data/processed files)."""
    tensor = get_transforms(train=False, img_size=img_size)(Image.fromarray(gray)).unsqueeze(0)
    return tensor, to_display_rgb(gray, img_size)


def to_display_rgb(gray: np.ndarray, img_size: int = config.IMG_SIZE) -> np.ndarray:
    resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return np.repeat(resized[..., None], 3, axis=2).astype(np.float32) / 255.0


# --------------------------------------------------------------------------- #
# Metadata: patient IDs matter!
# --------------------------------------------------------------------------- #
def parse_patient_and_subtype(filename: str, label: str):
    """The Kaggle file names encode the patient, e.g.
        person1_bacteria_1.jpeg   -> patient 'person1', subtype 'bacteria'
        person12_virus_45.jpeg    -> patient 'person12', subtype 'virus'
        IM-0115-0001.jpeg         -> patient 'IM-0115'
        NORMAL2-IM-1427-0001.jpeg -> patient 'NORMAL2-IM-1427'
    Several images can belong to one patient; keeping a patient's images in the same
    fold prevents data leakage (the model 'recognizing' a patient it saw in training).
    """
    stem = Path(filename).stem
    m = re.match(r"(person\d+)_(bacteria|virus)", stem, flags=re.I)
    if m:
        return f"{label}:{m.group(1).lower()}", m.group(2).lower()
    m = re.match(r"((?:NORMAL2-)?IM-\d+)", stem, flags=re.I)
    if m:
        return f"{label}:{m.group(1).upper()}", "normal" if label == "NORMAL" else "unknown"
    return f"{label}:{stem}", "normal" if label == "NORMAL" else "unknown"


def find_raw_root(raw_dir: Path) -> Path:
    """Kaggle zips sometimes nest chest_xray/chest_xray; find the folder holding train/."""
    if (raw_dir / "train").is_dir():
        return raw_dir
    for cand in raw_dir.rglob("train"):
        if cand.is_dir() and "__MACOSX" not in cand.parts and (cand / "NORMAL").is_dir():
            return cand.parent
    raise FileNotFoundError(
        f"Could not find train/NORMAL under {raw_dir}. Expected data/chest_xray/train/NORMAL/..."
    )


def load_metadata(csv_path: Path = config.METADATA_CSV) -> pd.DataFrame:
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"{csv_path} not found. Run:  python -m src.prepare_data")
    df = pd.read_csv(csv_path)
    df["abs_path"] = df["rel_path"].map(lambda p: str(Path(csv_path).parent / p))
    return df


# --------------------------------------------------------------------------- #
# PyTorch dataset
# --------------------------------------------------------------------------- #
class XRayDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["abs_path"].tolist()
        self.labels = df["label_idx"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("L")   # already CLAHE'd + resized in cache
        return self.transform(img), torch.tensor(self.labels[i], dtype=torch.long)
