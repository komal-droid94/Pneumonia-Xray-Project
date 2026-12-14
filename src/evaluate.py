"""Step 3: evaluate the k-fold ensemble on the held-out Kaggle test set.

    python -m src.evaluate

The 5 fold models are averaged (ensemble), which is usually more accurate and better
calibrated than any single fold. The test set was never used for training, model
selection or threshold choice, so these are the honest numbers to report.

Outputs (outputs/):
  test_metrics.json, test_predictions.csv, results_summary.md
  figures/test_roc.png, test_confusion_matrix.png, test_threshold_tradeoff.png
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import config
from .data import XRayDataset, get_transforms, load_metadata
from .metrics import (bootstrap_ci, compute_metrics, plot_confusion, plot_roc,
                      plot_threshold_tradeoff, ppv_npv_at_prevalence, save_json)
from .model import load_checkpoint


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_ensemble(models_dir=config.MODELS_DIR, device=DEVICE):
    cfg = json.loads((models_dir / "model_config.json").read_text())
    models = [load_checkpoint(models_dir / f, device)[0].to(device) for f in cfg["folds"]]
    return models, cfg


@torch.no_grad()
def ensemble_predict(models, loader, device=DEVICE):
    per_model, ys = [[] for _ in models], []
    for x, y in loader:
        ys.append(y.numpy())
        x = x.to(device)
        for i, m in enumerate(models):
            per_model[i].append(torch.softmax(m(x).float(), 1)[:, config.POSITIVE_CLASS].cpu().numpy())
    per_model = np.stack([np.concatenate(p) for p in per_model])  # [n_models, n_images]
    return np.concatenate(ys), per_model.mean(0), per_model


def fmt(m, ci=None):
    def cell(k):
        s = f"{m[k]:.3f}"
        if ci and k in ci:
            s += f" ({ci[k][0]:.3f}–{ci[k][1]:.3f})"
        return s
    return cell


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="main")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    is_main = args.name == "main"
    models_dir = config.MODELS_DIR if is_main else config.MODELS_DIR / "experiments" / args.name
    out_dir = config.OUTPUTS_DIR if is_main else config.OUTPUTS_DIR / "experiments" / args.name
    fig_dir = config.FIGURES_DIR if is_main else out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    models, cfg = load_ensemble(models_dir)
    test_df = load_metadata().query("split == 'test'").reset_index(drop=True)
    loader = DataLoader(XRayDataset(test_df, get_transforms(False, cfg["img_size"])),
                        batch_size=args.batch_size, num_workers=args.num_workers)
    print(f"Device: {DEVICE}")
    print(f"Evaluating {len(models)}-model ensemble on {len(test_df)} test images...")
    y, prob, per_model = ensemble_predict(models, loader)

    thr = cfg["threshold"]
    results = {
        "threshold_0_5": compute_metrics(y, prob, 0.5),
        "clinical_threshold": compute_metrics(y, prob, thr),
        "youden_threshold": compute_metrics(y, prob, cfg["youden_threshold"]),
    }
    ci = bootstrap_ci(y, prob, thr)
    results["clinical_threshold_95ci"] = ci
    results["per_fold_test_auc"] = [compute_metrics(y, p, 0.5)["auc_roc"] for p in per_model]
    op = results["clinical_threshold"]
    results["ppv_npv_at_realistic_prevalence"] = ppv_npv_at_prevalence(op["sensitivity"], op["specificity"])

    # Hidden-stratification check: does the model catch viral pneumonia as well as bacterial?
    pred = (prob >= thr).astype(int)
    sub = []
    for s in ("bacteria", "virus"):
        mask = (test_df.subtype == s).values
        if mask.any():
            sub.append(dict(subtype=s, n=int(mask.sum()), sensitivity=float(pred[mask].mean())))
    results["sensitivity_by_pneumonia_subtype"] = sub

    save_json(results, out_dir / "test_metrics.json")
    test_df.assign(prob_pneumonia=prob, pred=pred,
                   correct=(pred == y)).drop(columns="abs_path").to_csv(out_dir / "test_predictions.csv", index=False)

    curves = [(f"Fold {i + 1}", y, p) for i, p in enumerate(per_model)] + [("Ensemble", y, prob)]
    plot_roc(curves, fig_dir / "test_roc.png", "Held-out test ROC", operating_point=op)
    plot_confusion(op, fig_dir / "test_confusion_matrix.png", "Test confusion matrix (clinical threshold)")
    plot_confusion(results["threshold_0_5"], fig_dir / "test_confusion_matrix_05.png", "Test confusion matrix (0.5)")
    plot_threshold_tradeoff(y, prob, fig_dir / "test_threshold_tradeoff.png", chosen=thr)

    # ---------- console + markdown summary ----------
    rows = [("AUC-ROC", "auc_roc"), ("Sensitivity (recall)", "sensitivity"), ("Specificity", "specificity"),
            ("PPV (precision)", "ppv"), ("NPV", "npv"), ("F1", "f1"), ("Accuracy", "accuracy"),
            ("Balanced accuracy", "balanced_accuracy")]
    c_op, c_05 = fmt(op, ci), fmt(results["threshold_0_5"])
    lines = ["# Test-set results (held-out Kaggle test set)", "",
             f"Model: {len(models)}-fold {cfg['arch']} ensemble, imbalance handling = `{cfg['imbalance']}`, "
             f"{len(test_df)} test images.", "",
             f"| Metric | Clinical threshold ({thr:.3f}) [95% CI] | Threshold 0.5 |", "|---|---|---|"]
    lines += [f"| {name} | {c_op(k)} | {c_05(k)} |" for name, k in rows]
    lines += ["", f"Confusion matrix at clinical threshold: TP={op['tp']}, FN={op['fn']}, "
                  f"TN={op['tn']}, FP={op['fp']}", "",
              "## PPV / NPV at realistic prevalence", "", "| Prevalence | PPV | NPV |", "|---|---|---|"]
    lines += [f"| {r['prevalence']:.0%} | {r['ppv']:.3f} | {r['npv']:.3f} |"
              for r in results["ppv_npv_at_realistic_prevalence"]]
    lines += ["", "## Sensitivity by pneumonia subtype", "", "| Subtype | n | Sensitivity |", "|---|---|---|"]
    lines += [f"| {r['subtype']} | {r['n']} | {r['sensitivity']:.3f} |" for r in sub]
    cv = cfg["cv_summary"]
    lines += ["", "## Cross-validation (per fold, threshold 0.5)", "", "| Metric | Mean ± SD |", "|---|---|"]
    lines += [f"| {k} | {v['mean']:.3f} ± {v['std']:.3f} |" for k, v in cv.items()]
    md = "\n".join(lines)
    (out_dir / "results_summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
