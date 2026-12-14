"""Step 4: Grad-CAM explanations.

    python -m src.gradcam                 # grid of TP / TN / FP / FN test examples
    python -m src.gradcam --per-group 6

Grad-CAM (Selvaraju et al., 2017) weights the last convolutional feature maps
(ResNet: model.layer4[-1]) by how strongly they push the score of the target class
up, producing a coarse heatmap of "where the model looked".

How to read the heatmaps critically:
- Good sign: heat over the lung fields, especially regions with opacity/consolidation.
- Red flag: heat on the image border, text/"R"/"L" markers, the shoulders, tubes or
  the heart outline -> the model may be using shortcuts instead of pathology.
  We quantify this with `border_attention`, the share of heat in the outer 12% frame.
- Grad-CAM is low-resolution (7x7 upsampled) and shows correlation, not causation.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from . import config
from .data import tensor_from_clean_gray
from .model import gradcam_target_layer, load_checkpoint


def explain(model, arch, input_tensor, rgb_img, target_class=config.POSITIVE_CLASS):
    """Returns (grayscale_cam [H,W] in 0..1, overlay uint8 [H,W,3])."""
    for p in model.parameters():          # frozen layers still need grads to flow for CAM
        p.requires_grad_(True)
    model.eval()
    target_layers = [gradcam_target_layer(model, arch)]
    with GradCAM(model=model, target_layers=target_layers) as cam:
        targets = None if target_class is None else [ClassifierOutputTarget(target_class)]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
    overlay = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
    return grayscale_cam, overlay


def border_attention(grayscale_cam, frac=0.12):
    """Share of total Grad-CAM energy in the outer frame of the image (0..1)."""
    total = float(grayscale_cam.sum())
    if total < 1e-6:   # empty heatmap: no evidence anywhere
        return 0.0
    h, w = grayscale_cam.shape
    bh, bw = int(h * frac), int(w * frac)
    inner = float(grayscale_cam[bh:h - bh, bw:w - bw].sum())
    return 1 - inner / total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-group", type=int, default=4, help="examples per TP/TN/FP/FN row")
    args = ap.parse_args()

    cfg = json.loads(config.MODEL_CONFIG.read_text())
    model, ckpt = load_checkpoint(config.MODELS_DIR / cfg["best_fold"])
    preds_path = config.OUTPUTS_DIR / "test_predictions.csv"
    if not preds_path.exists():
        raise FileNotFoundError("Run  python -m src.evaluate  first.")
    df = pd.read_csv(preds_path)
    y, p = df.label_idx, df.prob_pneumonia
    pred = (p >= cfg["threshold"]).astype(int)

    groups = {
        "True positive (pneumonia caught)": df[(y == 1) & (pred == 1)].sort_values("prob_pneumonia", ascending=False),
        "True negative (normal cleared)": df[(y == 0) & (pred == 0)].sort_values("prob_pneumonia"),
        "False positive (false alarm)": df[(y == 0) & (pred == 1)].sort_values("prob_pneumonia", ascending=False),
        "False negative (MISSED pneumonia)": df[(y == 1) & (pred == 0)].sort_values("prob_pneumonia"),
    }
    n = args.per_group
    fig, axes = plt.subplots(len(groups), n, figsize=(3 * n, 3.3 * len(groups)), squeeze=False)
    border_scores = []
    for r, (title, g) in enumerate(groups.items()):
        for c in range(n):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(g):
                ax.text(0.5, 0.5, "none", ha="center", va="center", color="gray")
                continue
            row = g.iloc[c]
            img_path = config.PROCESSED_DIR / row.rel_path
            gray = np.array(Image.open(img_path).convert("L"))      # cached file is already CLAHE'd
            x, rgb = tensor_from_clean_gray(gray, ckpt["img_size"])
            gcam, overlay = explain(model, ckpt["arch"], x, rgb)
            b = border_attention(gcam)
            border_scores.append(dict(group=title, file=row.rel_path, prob=row.prob_pneumonia, border=b))
            ax.imshow(overlay)
            ax.set_title(f"P(pneu)={row.prob_pneumonia:.2f}\nborder heat={b:.0%}", fontsize=8)
        axes[r, 0].text(-0.08, 0.5, title, transform=axes[r, 0].transAxes, rotation=90,
                        ha="right", va="center", fontsize=9, weight="bold")
    fig.suptitle(f"Grad-CAM ({ckpt['arch']} layer4[-1], target = PNEUMONIA) — "
                 f"threshold {cfg['threshold']:.3f}", fontsize=11)
    fig.tight_layout()
    out = config.FIGURES_DIR / "gradcam_grid.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)

    bs = pd.DataFrame(border_scores)
    bs.to_csv(config.OUTPUTS_DIR / "gradcam_border_attention.csv", index=False)
    print(bs.groupby("group")["border"].mean().round(3).to_string())
    print(f"\nSaved {out}")
    print("Tip: high border heat (>40%) suggests the model may be using non-lung shortcuts.")


if __name__ == "__main__":
    main()
