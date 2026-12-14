"""Healthcare evaluation metrics and plots.

Positive class = PNEUMONIA.
  Sensitivity (recall, TPR) = TP / (TP + FN)  — share of sick patients we catch.
  Specificity (TNR)         = TN / (TN + FP)  — share of healthy patients correctly cleared.
  PPV (precision)           = TP / (TP + FP)  — if the model says "pneumonia", how often it's right.
  NPV                       = TN / (TN + FN)  — if the model says "normal", how often it's right.
  AUC-ROC                   — threshold-independent ranking quality.

PPV and NPV depend on disease prevalence. The Kaggle data is ~63-74% pneumonia, far
above a real clinic, so we also report PPV/NPV re-computed at realistic prevalences
using Bayes' rule.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)

from . import config


def _div(a, b):
    return float(a) / float(b) if b else float("nan")


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens, spec = _div(tp, tp + fn), _div(tn, tn + fp)
    two_classes = len(np.unique(y_true)) == 2
    return dict(
        threshold=float(threshold),
        n=int(len(y_true)), tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
        sensitivity=sens, specificity=spec,
        ppv=_div(tp, tp + fp), npv=_div(tn, tn + fn),
        accuracy=_div(tp + tn, len(y_true)),
        balanced_accuracy=(sens + spec) / 2,
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        auc_roc=float(roc_auc_score(y_true, y_prob)) if two_classes else float("nan"),
        auc_pr=float(average_precision_score(y_true, y_prob)) if two_classes else float("nan"),
    )


def threshold_for_sensitivity(y_true, y_prob, target: float = config.TARGET_SENSITIVITY) -> float:
    """Highest threshold whose sensitivity is >= target (=> best specificity at that sensitivity)."""
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    ok = np.where(tpr >= target)[0]
    t = thr[ok[0]] if len(ok) else thr[-1]
    return float(min(max(t, 1e-6), 1.0))


def youden_threshold(y_true, y_prob) -> float:
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    return float(min(max(thr[np.argmax(tpr - fpr)], 1e-6), 1.0))


def ppv_npv_at_prevalence(sens: float, spec: float, prevalences=(0.05, 0.10, 0.20, 0.50)):
    out = []
    for p in prevalences:
        ppv = _div(sens * p, sens * p + (1 - spec) * (1 - p))
        npv = _div(spec * (1 - p), spec * (1 - p) + (1 - sens) * p)
        out.append(dict(prevalence=p, ppv=ppv, npv=npv))
    return out


def bootstrap_ci(y_true, y_prob, threshold, n_boot=1000, seed=config.SEED,
                 keys=("auc_roc", "sensitivity", "specificity", "ppv", "npv")):
    """95% percentile confidence intervals — tells us how much the numbers could move."""
    rng = np.random.default_rng(seed)
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = compute_metrics(y_true[idx], y_prob[idx], threshold)
        for k in keys:
            samples[k].append(m[k])
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
            for k, v in samples.items()}


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_confusion(m: dict, path, title="Confusion matrix"):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], [f"Pred {c}" for c in config.CLASSES])
    ax.set_yticks([0, 1], [f"True {c}" for c in config.CLASSES])
    ax.set_title(f"{title}\nthr={m['threshold']:.3f}  sens={m['sensitivity']:.3f}  spec={m['specificity']:.3f}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(curves, path, title="ROC curve", operating_point=None):
    """curves: list of (label, y_true, y_prob)."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for label, yt, yp in curves:
        fpr, tpr, _ = roc_curve(yt, yp)
        ax.plot(fpr, tpr, lw=1.5, label=f"{label} (AUC={roc_auc_score(yt, yp):.3f})")
    if operating_point is not None:
        ax.scatter([1 - operating_point["specificity"]], [operating_point["sensitivity"]],
                   c="red", zorder=5, label="Chosen operating point")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Chance")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_threshold_tradeoff(y_true, y_prob, path, chosen=None):
    ts = np.linspace(0.01, 0.99, 99)
    sens, spec = [], []
    for t in ts:
        m = compute_metrics(y_true, y_prob, t)
        sens.append(m["sensitivity"]); spec.append(m["specificity"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ts, sens, label="Sensitivity")
    ax.plot(ts, spec, label="Specificity")
    if chosen is not None:
        ax.axvline(chosen, color="red", ls="--", label=f"Chosen threshold {chosen:.3f}")
    ax.set_xlabel("Decision threshold on P(pneumonia)")
    ax.set_ylabel("Rate")
    ax.set_title("Sensitivity / specificity trade-off")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
