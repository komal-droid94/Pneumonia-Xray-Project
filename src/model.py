"""Model architectures: ImageNet-pretrained ResNet / DenseNet with a new 2-class head.

Why these architectures for medical imaging:
- ResNet's residual connections let a deep network train stably on a small dataset.
- DenseNet-121 is the backbone of CheXNet (Rajpurkar et al., 2017), the well-known
  radiologist-level pneumonia detector; feature reuse makes it parameter-efficient.
- Transfer learning: ~5k images is far too few to learn edge/texture filters from
  scratch, so we start from ImageNet weights and fine-tune.

CPU strategy: we freeze the earliest layers (generic edges/textures transfer well)
and fine-tune only the deeper, more task-specific blocks + the classifier head.
This cuts training time roughly in half with little loss in accuracy.
"""
import warnings

import torch
import torch.nn as nn
from torchvision import models

ARCHS = ("resnet18", "resnet50", "densenet121")


def build_model(arch: str = "resnet18", num_classes: int = 2, pretrained: bool = True,
                freeze_early: bool = True, dropout: float = 0.3) -> nn.Module:
    if arch not in ARCHS:
        raise ValueError(f"arch must be one of {ARCHS}")

    weights = None
    if pretrained:
        weights = {"resnet18": models.ResNet18_Weights.IMAGENET1K_V1,
                   "resnet50": models.ResNet50_Weights.IMAGENET1K_V2,
                   "densenet121": models.DenseNet121_Weights.IMAGENET1K_V1}[arch]
    try:
        model = getattr(models, arch)(weights=weights)
    except Exception as e:  # e.g. no internet to download weights
        warnings.warn(f"Could not load pretrained weights ({e}); training from scratch.")
        model = getattr(models, arch)(weights=None)

    if arch.startswith("resnet"):
        in_f = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
        if freeze_early:
            for name, p in model.named_parameters():
                if not name.startswith(("layer3", "layer4", "fc")):
                    p.requires_grad = False
    else:  # densenet121
        in_f = model.classifier.in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
        if freeze_early:
            for name, p in model.named_parameters():
                if not name.startswith(("features.denseblock4", "features.norm5", "classifier")):
                    p.requires_grad = False
    return model


def gradcam_target_layer(model: nn.Module, arch: str):
    """Last convolutional block: highest-level features that still keep spatial layout."""
    if arch.startswith("resnet"):
        return model.layer4[-1]
    return model.features.denseblock4  # DenseNet: last dense block


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], num_classes=len(ckpt["classes"]), pretrained=False,
                        freeze_early=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
