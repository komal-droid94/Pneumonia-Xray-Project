# 🫁 Medical Image Classification — Chest X-ray Pneumonia

> **⚠️ FOR EDUCATIONAL PURPOSES ONLY — not a medical device, not for clinical use.**

ResNet-18 classifier for pediatric chest X-rays (NORMAL vs PNEUMONIA) with class-imbalance
handling, stratified patient-grouped 5-fold cross-validation, healthcare metrics, Grad-CAM
explanations and a Streamlit app. Runs on an **NVIDIA GPU** (fast) or a CPU (slow).

## Project structure

```
medical-cnn-project/
├── app/app.py              Streamlit interface (disclaimer, prediction, Grad-CAM, metrics, ethics)
├── src/
│   ├── config.py           paths, classes, target sensitivity, disclaimer text
│   ├── data.py             preprocessing (grayscale, CLAHE, resize, normalize), dataset, patient IDs
│   ├── prepare_data.py     STEP 1 – cache preprocessed images + metadata.csv
│   ├── model.py            ResNet18/50, DenseNet121 with new head; Grad-CAM target layer
│   ├── losses.py           class weights, weighted CE, focal loss
│   ├── train.py            STEP 2 – stratified group k-fold training, threshold selection
│   ├── metrics.py          sensitivity, specificity, PPV, NPV, AUC, bootstrap CIs, plots
│   ├── evaluate.py         STEP 3 – ensemble on held-out test set, subgroup & prevalence analysis
│   ├── gradcam.py          STEP 4 – Grad-CAM grids for TP / TN / FP / FN
│   └── compare.py          compare imbalance strategies
├── data/chest_xray/        Kaggle dataset (train / val / test)
├── data/processed/         created by step 1
├── models/                 fold1.pt … fold5.pt + model_config.json
├── outputs/                metrics JSON/CSV, results_summary.md, figures/
├── check_gpu.py            checks PyTorch can see your GPU
├── download_data.py        downloads the Kaggle dataset into data/chest_xray
├── ETHICS.md               limitations, bias, ethical considerations
└── requirements.txt
```

## Setup on a GPU laptop (VS Code, Windows)

Needs an **NVIDIA** GPU (GeForce RTX/GTX). AMD and Intel GPUs won't work with this setup.

1. Unzip this folder somewhere simple, e.g. `C:\Users\<you>\Documents\pneumonia-project`.
2. In VS Code: **File → Open Folder…** → pick that folder. Open a terminal: **Terminal → New Terminal**.
3. Create the environment and install PyTorch **with GPU support first**, then the rest:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   pip install -r requirements.txt
   ```
   If PowerShell blocks activation: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, type `Y`, retry.
   Then `Ctrl+Shift+P` → **Python: Select Interpreter** → choose `.venv`.
   (Plain `pip install torch` on Windows gives the CPU-only version — that's why the special link comes first.)
4. Check the GPU: `python check_gpu.py` → should print `GPU found: ...`. If not, follow what it prints.
5. Get the data: `python download_data.py` (≈2.3 GB), **or** copy your existing `chest_xray` folder into `data\`.
   Check: `Test-Path data\chest_xray\train\NORMAL` → `True`.

Keep the laptop **plugged in** — on battery, laptop GPUs slow down a lot.

## Run order

| Step | Command | GPU time | CPU time | Produces |
|---|---|---|---|---|
| 1 | `python -m src.prepare_data` | 3–8 min | 3–8 min | `data/processed/`, class distribution chart |
| 2a | `python -m src.train --quick` | 1–2 min | 5–10 min | smoke test — confirms everything works |
| 2b | `python -m src.train --epochs 10 --no-freeze` | 20–45 min | — | 5 fold models, CV metrics & plots (GPU) |
| 2b | `python -m src.train` | — | 2–4 h | same, CPU-friendly settings |
| 3 | `python -m src.evaluate` | <1 min | 2–4 min | test metrics, ROC, confusion matrix, `results_summary.md` |
| 4 | `python -m src.gradcam` | <1 min | 1 min | `outputs/figures/gradcam_grid.png` |
| 5 | `streamlit run app/app.py` | — | — | opens the app in your browser |

On a GPU, training uses mixed precision automatically (faster, same accuracy), and `--no-freeze`
fine-tunes every layer, which usually gives slightly better results. The first line printed should be
`GPU: <your GPU name>`; if it says `WARNING: no CUDA GPU found`, run `python check_gpu.py`.

Troubleshooting:
- `CUDA out of memory` → add `--batch-size 16`.
- DataLoader / "spawn" errors on Windows → add `--num-workers 0`.
- Want to try the CheXNet backbone? `python -m src.train --arch densenet121 --epochs 10 --no-freeze` (GPU only, ~1 h).

### Optional: class-imbalance experiment (strengthens the report)

```
python -m src.train --name none     --imbalance none       --folds 3 --epochs 3
python -m src.train --name focal    --imbalance focal      --folds 3 --epochs 3
python -m src.train --name oversamp --imbalance oversample --folds 3 --epochs 3
python -m src.compare
```

Experiments are saved under `models/experiments/` and `outputs/experiments/` and never overwrite the
main model the app uses.

## Design decisions (how each rubric item is covered)

**Data preprocessing (15).** Grayscale load → **CLAHE** contrast equalization (evens out exposure
differences, sharpens lung texture) → resize the *whole* image to 224×224 (center-cropping would cut
off lateral lung edges) → 3-channel ImageNet normalization for the pretrained backbone. Augmentation is
anatomically plausible: ±10° rotation, small shifts/zoom, brightness/contrast jitter, **no horizontal
flip** (the heart is on the left). Kaggle's 16-image `val` folder is merged into the training pool —
far too small to validate on — and replaced by k-fold CV.

**Model architecture (20).** ImageNet-pretrained **ResNet-18** with dropout + a new 2-class head.
Residual connections train stably on small data; transfer learning is essential with ~5k images.
On a GPU every layer is fine-tuned (`--no-freeze`); on a CPU the early layers (generic
edges/textures) are frozen and only `layer3`/`layer4`/head are fine-tuned to keep training practical. `--arch densenet121` gives the CheXNet backbone.

**Class imbalance (20).** ~2.9 pneumonia images per normal image. Default: **class-weighted
cross-entropy**, weights = N / (K·n_class). Also implemented: **focal loss** (γ=2) and **oversampling**
with `WeightedRandomSampler`; compare them with `src.compare`.

**Healthcare metrics (25).** Sensitivity, specificity, PPV, NPV, AUC-ROC, AUC-PR, F1, balanced accuracy and
confusion matrices, reported per fold (mean ± SD) and on the held-out test set with **bootstrap 95%
confidence intervals**. The decision threshold is chosen on out-of-fold predictions for **≥95%
sensitivity** (missing pneumonia is the worst error) and compared with 0.5 and the Youden threshold.
PPV/NPV are re-computed at realistic prevalences (5–50%), and sensitivity is split by **bacterial vs viral**
pneumonia.

**Explainability (25).** Grad-CAM on `model.layer4[-1]` (via `pytorch-grad-cam`), shown in the app for
any image and as a TP/TN/FP/FN grid. A **border-attention score** flags heatmaps that focus outside the
lungs (possible shortcut learning).

**Validation.** `StratifiedGroupKFold` (5 folds): preserves the class ratio *and* keeps every
patient's images in a single fold — patient IDs are parsed from file names — so there is no leakage.

**Streamlit app (20).** Red disclaimer banner + sidebar warning + footer; acknowledgement checkbox
before use; upload or pick a test example; ensemble probability with an **uncertain** state;
input sanity checks (color / resolution); adjustable threshold with an explanation of the trade-off;
Grad-CAM with transparency control and reading guide; performance and ethics tabs.

**Ethics & documentation (15).** See [ETHICS.md](ETHICS.md) (also shown in the app).

## Results

Full test-set results: [`outputs/results_summary.md`](outputs/results_summary.md)
(created by `python -m src.evaluate`).

| ROC curve (held-out test set) | Confusion matrix | Grad-CAM examples |
|---|---|---|
| ![ROC](outputs/figures/test_roc.png) | ![Confusion matrix](outputs/figures/test_confusion_matrix.png) | ![Grad-CAM](outputs/figures/gradcam_grid.png) |

> Images appear here once you have run training, evaluation and Grad-CAM and committed the
> `outputs/figures` folder. The dataset and model weights are not stored in this repository
> (see `.gitignore`); recreate them with `python download_data.py` and `python -m src.train`.

## Dataset & references

Kermany D. et al. (2018), *Cell* — Kaggle: *Chest X-Ray Images (Pneumonia)*, paultimothymooney.
Note: the assignment's "NIH Chest X-ray" link refers to ChestX-ray14 (112k images, 45 GB); this smaller
pediatric pneumonia set matches the listed classes and size and is practical on a CPU.
