"""Central paths and constants so every script agrees on where things live."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = ROOT / "data" / "chest_xray"          # Kaggle download (train/val/test)
PROCESSED_DIR = ROOT / "data" / "processed"          # CLAHE + resized copies (fast to load on CPU)
METADATA_CSV = PROCESSED_DIR / "metadata.csv"

MODELS_DIR = ROOT / "models"                         # fold checkpoints + model_config.json
OUTPUTS_DIR = ROOT / "outputs"                       # metrics, CSVs
FIGURES_DIR = OUTPUTS_DIR / "figures"                # ROC, confusion matrices, Grad-CAM grids
MODEL_CONFIG = MODELS_DIR / "model_config.json"

CLASSES = ["NORMAL", "PNEUMONIA"]   # index 1 = positive class (disease)
POSITIVE_CLASS = 1

CACHE_SIZE = 256        # shortest side of cached images
IMG_SIZE = 224          # network input size

# ImageNet statistics — required because we fine-tune ImageNet-pretrained weights.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Clinical operating point: we pick the decision threshold that reaches at least
# this sensitivity on out-of-fold predictions (missing pneumonia is the costly error).
TARGET_SENSITIVITY = 0.95

SEED = 42

DISCLAIMER = (
    "FOR EDUCATIONAL PURPOSES ONLY. This tool is a student project and is NOT a medical "
    "device. It must not be used to diagnose, treat, or make any decision about a real patient. "
    "Always consult a qualified healthcare professional."
)


def ensure_dirs():
    for d in (PROCESSED_DIR, MODELS_DIR, OUTPUTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
