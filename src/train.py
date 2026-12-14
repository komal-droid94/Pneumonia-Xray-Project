"""Step 2: train with stratified, patient-grouped k-fold cross-validation.

    python -m src.train                       # full run (ResNet18, 5 folds, weighted loss)
    python -m src.train --quick               # 3-5 minute smoke test on a small subset
    python -m src.train --arch densenet121    # CheXNet-style backbone (slower on CPU)
    python -m src.train --imbalance none --name baseline --folds 3 --epochs 3
                                              # imbalance experiment, saved separately

Validation design
- StratifiedGroupKFold: every fold keeps the NORMAL/PNEUMONIA ratio (stratified) AND
  keeps all images of one patient in the same fold (grouped). Without grouping, the
  same child's X-rays could sit in train and validation, inflating scores.
- Each fold's best epoch is chosen by validation AUC; early stopping avoids overfitting.
- Out-of-fold (OOF) predictions cover every training image exactly once and are used
  to pick the clinical decision threshold (>= 95% sensitivity) without touching the
  test set.
"""
import argparse
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from . import config
from .data import XRayDataset, get_transforms, load_metadata
from .losses import compute_class_weights, make_criterion
from .metrics import (compute_metrics, plot_confusion, plot_roc, plot_threshold_tradeoff,
                      save_json, threshold_for_sensitivity, youden_threshold)
from .model import build_model, count_params


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def make_loader(df, train, args, labels=None):
    ds = XRayDataset(df, get_transforms(train=train, img_size=args.img_size))
    sampler = None
    if train and args.imbalance == "oversample":
        w_class = compute_class_weights(labels).numpy()
        sample_w = w_class[np.asarray(labels, dtype=int)]
        sampler = WeightedRandomSampler(torch.as_tensor(sample_w, dtype=torch.double),
                                        num_samples=len(sample_w), replacement=True)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=(train and sampler is None),
                      sampler=sampler, num_workers=args.num_workers,
                      pin_memory=torch.cuda.is_available(),
                      persistent_workers=args.num_workers > 0)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        p = torch.softmax(logits.float(), dim=1)[:, config.POSITIVE_CLASS]
        probs.append(p.cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


def train_one_epoch(model, loader, criterion, optimizer, device, desc, scaler=None):
    model.train()
    total, n = 0.0, 0
    use_amp = scaler is not None
    for x, y in tqdm(loader, desc=desc, leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        # Mixed precision on GPU: ~2x faster, less memory, same accuracy
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = criterion(model(x), y)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total += loss.item() * len(y); n += len(y)
    return total / max(n, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet50", "densenet121"])
    ap.add_argument("--imbalance", default="weighted", choices=["weighted", "focal", "oversample", "none"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=2, help="early stopping on val AUC")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img-size", type=int, default=config.IMG_SIZE)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-freeze", action="store_true", help="fine-tune all layers (slower)")
    ap.add_argument("--cpu", action="store_true", help="force CPU even if a GPU is available")
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision on GPU")
    ap.add_argument("--quick", action="store_true", help="small subset, 3 folds, 2 epochs, 160px")
    ap.add_argument("--name", default="main", help="'main' feeds the app; anything else is an experiment")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    if args.quick:
        args.folds, args.epochs, args.img_size = min(args.folds, 3), min(args.epochs, 2), 160

    set_seed(args.seed)
    if args.cpu:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        print("WARNING: no CUDA GPU found — training on CPU (slow). Run  python check_gpu.py  to diagnose.")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    else:
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")

    config.ensure_dirs()
    is_main = args.name == "main"
    models_dir = config.MODELS_DIR if is_main else config.MODELS_DIR / "experiments" / args.name
    out_dir = config.OUTPUTS_DIR if is_main else config.OUTPUTS_DIR / "experiments" / args.name
    fig_dir = config.FIGURES_DIR if is_main else out_dir / "figures"
    for d in (models_dir, out_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    df = load_metadata()
    cv_df = df[df.split == "cv"].reset_index(drop=True)
    if args.quick:  # keep whole patients, stratified-ish subsample
        pats = cv_df.groupby("patient_id")["label_idx"].first()
        keep = pd.concat([pats[pats == c].sample(min(150, (pats == c).sum()), random_state=args.seed)
                          for c in (0, 1)]).index
        cv_df = cv_df[cv_df.patient_id.isin(keep)].reset_index(drop=True)

    y_all, groups = cv_df.label_idx.values, cv_df.patient_id.values
    print(f"Device: {device} | arch={args.arch} | imbalance={args.imbalance} | "
          f"{args.folds} folds x {args.epochs} epochs | img {args.img_size}px")
    print(f"Images: {len(cv_df)} ({np.bincount(y_all).tolist()} NORMAL/PNEUMONIA), "
          f"patients: {cv_df.patient_id.nunique()}")
    print(f"Class weights: {compute_class_weights(y_all).numpy().round(3).tolist()}")

    skf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.full(len(cv_df), np.nan)
    oof_fold = np.full(len(cv_df), -1)
    fold_rows, histories = [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(cv_df, y_all, groups)):
        t0 = time.time()
        tr, va = cv_df.iloc[tr_idx], cv_df.iloc[va_idx]
        assert not set(tr.patient_id) & set(va.patient_id), "patient leakage!"
        print(f"\n=== Fold {fold + 1}/{args.folds}: train {len(tr)} | val {len(va)} "
              f"(val pneumonia share {va.label_idx.mean():.2f}) ===")

        train_loader = make_loader(tr, True, args, labels=tr.label_idx.values)
        val_loader = make_loader(va, False, args)

        model = build_model(args.arch, pretrained=not args.no_pretrained,
                            freeze_early=not args.no_freeze).to(device)
        if fold == 0:
            total, trainable = count_params(model)
            print(f"Parameters: {total / 1e6:.1f}M total, {trainable / 1e6:.1f}M trainable")
        criterion = make_criterion(args.imbalance, tr.label_idx.values).to(device)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and not args.no_amp) else None

        best_auc, best_state, best_epoch, bad = -1.0, None, -1, 0
        for epoch in range(args.epochs):
            e0 = time.time()
            loss = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                   f"fold {fold + 1} epoch {epoch + 1}", scaler)
            scheduler.step()
            yv, pv = predict(model, val_loader, device)
            m = compute_metrics(yv, pv, 0.5)
            histories.append(dict(fold=fold + 1, epoch=epoch + 1, train_loss=loss, **{
                k: m[k] for k in ("auc_roc", "sensitivity", "specificity", "balanced_accuracy")}))
            print(f"  epoch {epoch + 1}: loss {loss:.4f} | val AUC {m['auc_roc']:.4f} "
                  f"sens {m['sensitivity']:.3f} spec {m['specificity']:.3f} | {time.time() - e0:.0f}s")
            if m["auc_roc"] > best_auc:
                best_auc, best_epoch, bad = m["auc_roc"], epoch + 1, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    print("  early stopping")
                    break

        model.load_state_dict(best_state)
        yv, pv = predict(model, val_loader, device)
        oof[va_idx], oof_fold[va_idx] = pv, fold + 1
        m = compute_metrics(yv, pv, 0.5)
        fold_rows.append(dict(fold=fold + 1, best_epoch=best_epoch, **m))
        torch.save(dict(state_dict=best_state, arch=args.arch, classes=config.CLASSES,
                        img_size=args.img_size, fold=fold + 1, val_auc=m["auc_roc"],
                        imbalance=args.imbalance), models_dir / f"fold{fold + 1}.pt")
        print(f"  fold {fold + 1} best epoch {best_epoch}: AUC {m['auc_roc']:.4f} "
              f"| {(time.time() - t0) / 60:.1f} min")

    # ---------------- cross-validation summary ----------------
    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(out_dir / "cv_fold_metrics.csv", index=False)
    pd.DataFrame(histories).to_csv(out_dir / "training_history.csv", index=False)

    keys = ["auc_roc", "sensitivity", "specificity", "ppv", "npv", "f1", "balanced_accuracy"]
    summary = {k: dict(mean=float(folds_df[k].mean()), std=float(folds_df[k].std(ddof=0))) for k in keys}

    thr_sens = threshold_for_sensitivity(y_all, oof, config.TARGET_SENSITIVITY)
    thr_youden = youden_threshold(y_all, oof)
    oof_at_05 = compute_metrics(y_all, oof, 0.5)
    oof_at_op = compute_metrics(y_all, oof, thr_sens)

    print("\n=== Cross-validation (per-fold mean ± std, threshold 0.5) ===")
    for k in keys:
        print(f"  {k:18s} {summary[k]['mean']:.4f} ± {summary[k]['std']:.4f}")
    print(f"\nClinical threshold (OOF sensitivity >= {config.TARGET_SENSITIVITY:.0%}): {thr_sens:.4f}")
    print(f"  -> sensitivity {oof_at_op['sensitivity']:.3f}, specificity {oof_at_op['specificity']:.3f}")
    print(f"Youden-J threshold (balanced): {thr_youden:.4f}")

    cv_df.assign(oof_prob=oof, fold=oof_fold).to_csv(out_dir / "oof_predictions.csv", index=False)
    save_json(dict(args=vars(args), per_fold_summary=summary, oof_threshold_0_5=oof_at_05,
                   oof_clinical_threshold=oof_at_op, clinical_threshold=thr_sens,
                   youden_threshold=thr_youden), out_dir / "cv_summary.json")

    # Figures
    curves = [(f"Fold {int(f)}", y_all[oof_fold == f], oof[oof_fold == f]) for f in folds_df.fold]
    curves.append(("All folds (OOF)", y_all, oof))
    plot_roc(curves, fig_dir / "cv_roc_curves.png", "Cross-validation ROC", operating_point=oof_at_op)
    plot_confusion(oof_at_op, fig_dir / "cv_confusion_matrix.png", "CV out-of-fold confusion matrix")
    plot_threshold_tradeoff(y_all, oof, fig_dir / "cv_threshold_tradeoff.png", chosen=thr_sens)
    plot_history(pd.DataFrame(histories), fig_dir / "training_curves.png")

    best_fold = int(folds_df.loc[folds_df.auc_roc.idxmax(), "fold"])
    model_cfg = dict(arch=args.arch, img_size=args.img_size, classes=config.CLASSES,
                     imbalance=args.imbalance, folds=[f"fold{int(f)}.pt" for f in folds_df.fold],
                     best_fold=f"fold{best_fold}.pt", threshold=thr_sens,
                     youden_threshold=thr_youden, target_sensitivity=config.TARGET_SENSITIVITY,
                     cv_summary=summary, cv_at_threshold=oof_at_op, quick=args.quick)
    save_json(model_cfg, models_dir / "model_config.json")
    print(f"\nSaved models to {models_dir} and results to {out_dir}")


def plot_history(hist: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for f, g in hist.groupby("fold"):
        axes[0].plot(g.epoch, g.train_loss, marker="o", label=f"Fold {f}")
        axes[1].plot(g.epoch, g.auc_roc, marker="o", label=f"Fold {f}")
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Validation AUC-ROC", xlabel="Epoch", ylabel="AUC")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
