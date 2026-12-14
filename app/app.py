"""Streamlit app — chest X-ray pneumonia classifier with Grad-CAM.

Run from the project root:
    streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from pytorch_grad_cam.utils.image import show_cam_on_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data import preprocess_for_inference, tensor_from_clean_gray  # noqa: E402
from src.gradcam import border_attention, explain  # noqa: E402
from src.model import load_checkpoint  # noqa: E402

st.set_page_config(page_title="Chest X-ray Pneumonia Classifier (Educational)", page_icon="🫁",
                   layout="wide")

st.markdown("""
<style>
.disclaimer {background:#7f1d1d;color:#fff;padding:14px 18px;border-radius:8px;
             font-weight:600;border-left:8px solid #fca5a5;margin-bottom:6px}
.result {padding:18px 20px;border-radius:10px;margin:6px 0 10px 0}
.result h3 {margin:0 0 6px 0}
.pos {background:#fee2e2;border-left:8px solid #dc2626;color:#450a0a}
.neg {background:#dcfce7;border-left:8px solid #16a34a;color:#052e16}
.unc {background:#fef3c7;border-left:8px solid #d97706;color:#451a03}
.small {font-size:0.85rem;opacity:0.85}
</style>""", unsafe_allow_html=True)

st.markdown(f'<div class="disclaimer">⚠️ {config.DISCLAIMER}</div>', unsafe_allow_html=True)
st.title("🫁 Chest X-ray Pneumonia Classifier")
st.caption("ResNet ensemble · stratified 5-fold cross-validation · Grad-CAM explanations · "
           "trained on a public pediatric dataset (Kermany et al., 2018)")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading models...")
def load_models():
    if not config.MODEL_CONFIG.exists():
        return None, None, None
    cfg = json.loads(config.MODEL_CONFIG.read_text())
    ensemble = [load_checkpoint(config.MODELS_DIR / f)[0] for f in cfg["folds"]]
    cam_model, _ = load_checkpoint(config.MODELS_DIR / cfg["best_fold"])  # separate copy for Grad-CAM
    return cfg, ensemble, cam_model


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


cfg, ensemble, cam_model = load_models()
test_metrics = read_json(config.OUTPUTS_DIR / "test_metrics.json")

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.error("For educational purposes only — not for clinical use.", icon="⚠️")
    if cfg:
        st.header("Model")
        st.write(f"**{len(ensemble)} × {cfg['arch']}** ensemble  \n"
                 f"Imbalance handling: `{cfg['imbalance']}`  \nInput: {cfg['img_size']}px")
        cv = cfg["cv_summary"]
        st.write(f"CV AUC-ROC: **{cv['auc_roc']['mean']:.3f} ± {cv['auc_roc']['std']:.3f}**")
        if test_metrics:
            op = test_metrics["clinical_threshold"]
            c1, c2 = st.columns(2)
            c1.metric("Test sensitivity", f"{op['sensitivity']:.1%}")
            c2.metric("Test specificity", f"{op['specificity']:.1%}")
            c1.metric("Test AUC", f"{op['auc_roc']:.3f}")
            c2.metric("Test NPV", f"{op['npv']:.1%}")
        if cfg.get("quick"):
            st.warning("These models came from a --quick smoke-test run. Retrain fully before demoing.")

        st.header("Settings")
        threshold = st.slider(
            "Decision threshold on P(pneumonia)", 0.01, 0.99, float(round(cfg["threshold"], 2)), 0.01,
            help=f"Default = threshold reaching ≥{cfg['target_sensitivity']:.0%} sensitivity in "
                 "cross-validation. Lower → fewer missed cases (higher sensitivity) but more false alarms.")
        st.caption("⬅ lower = catch more pneumonia, more false alarms  ·  higher = fewer false alarms, "
                   "more missed cases")
        cam_target = st.radio("Grad-CAM explains…", ["Predicted class", "PNEUMONIA", "NORMAL"])
        image_weight = st.slider("Heatmap transparency", 0.2, 0.9, 0.55, 0.05)


def show_image(container, img, caption, width=None):
    """st.image: fixed width if given, otherwise full column width (works across Streamlit versions)."""
    if width:
        container.image(img, caption=caption, width=width)
        return
    try:
        container.image(img, caption=caption, width="stretch")
    except Exception:
        container.image(img, caption=caption, use_container_width=True)


def render_analysis(cfg, ensemble, cam_model, threshold, cam_target, image_weight):
    st.caption(f"Model: {len(ensemble)} × `{cfg['arch']}` ensemble (5-fold CV). Images are converted to "
               f"grayscale, CLAHE-enhanced and resized to {cfg['img_size']}x{cfg['img_size']} before prediction.")
    src_choice = st.radio("Image source", ["Upload a chest X-ray", "Pick a test-set example"],
                          horizontal=True, label_visibility="collapsed")
    pil_img, clean_gray, true_label = None, None, None
    if src_choice == "Upload a chest X-ray":
        up = st.file_uploader("Upload a JPG or PNG chest X-ray (frontal view)", type=["jpg", "jpeg", "png"])
        st.caption("🔒 Images are processed in memory and never saved. Do not upload images that "
                   "contain patient names or other identifiers.")
        if up:
            pil_img = Image.open(up)
    else:
        preds_path = config.OUTPUTS_DIR / "test_predictions.csv"
        if not preds_path.exists():
            st.info("Run `python -m src.evaluate` to enable test-set examples.")
        else:
            tp = pd.read_csv(preds_path)
            choice = st.selectbox("Example", tp.rel_path.tolist()[:: max(1, len(tp) // 60)])
            row = tp[tp.rel_path == choice].iloc[0]
            true_label = row.label
            clean_gray = np.array(Image.open(config.PROCESSED_DIR / choice).convert("L"))
            pil_img = Image.fromarray(clean_gray)

    if pil_img is None:
        return

    # --- input sanity checks ---
    arr = np.asarray(pil_img.convert("RGB")).astype(float)
    colorfulness = np.abs(arr[..., 0] - arr[..., 1]).mean() + np.abs(arr[..., 1] - arr[..., 2]).mean()
    if colorfulness > 8:
        st.warning("This image has strong color content and may not be a chest X-ray. "
                   "The model was only trained on grayscale chest radiographs, so its output "
                   "here is meaningless.")
    if min(pil_img.size) < 200:
        st.warning("Very low resolution image — results are unreliable.")

    if clean_gray is not None:
        x, rgb = tensor_from_clean_gray(clean_gray, cfg["img_size"])
    else:
        x, rgb = preprocess_for_inference(pil_img, cfg["img_size"])

    with torch.no_grad():
        probs = np.array([torch.softmax(m(x), 1)[0, config.POSITIVE_CLASS].item() for m in ensemble])
    p, spread = float(probs.mean()), float(probs.std())
    pred_idx = int(p >= threshold)
    pred_name = config.CLASSES[pred_idx]

    # Grad-CAM explains the predicted class by default (like the example), or the class chosen in the sidebar
    if cam_target == "Predicted class":
        target = pred_idx
    else:
        target = config.POSITIVE_CLASS if cam_target == "PNEUMONIA" else 0
    with st.spinner("Computing Grad-CAM..."):
        gcam, _ = explain(cam_model, cfg["arch"], x, rgb, target_class=target)
        overlay = show_cam_on_image(rgb, gcam, use_rgb=True, image_weight=image_weight)
    border = border_attention(gcam)

    # --- 1) images side by side ---
    c1, c2 = st.columns(2)
    show_image(c1, pil_img.convert("L"),
               "Your upload" if true_label is None else f"Test image (true label: {true_label})", width=320)
    show_image(c2, overlay, f"Grad-CAM for '{config.CLASSES[target]}'", width=320)

    # --- 2) prediction ---
    m1, m2 = st.columns([1, 2])
    m1.metric("Prediction", pred_name, delta=f"P(pneumonia) = {p:.1%}",
              delta_color="inverse" if pred_idx == 1 else "off")
    m1.caption(f"Called PNEUMONIA when P(pneumonia) ≥ {threshold:.0%}. The threshold is set low on purpose "
               "so that fewer pneumonia cases are missed.")
    uncertain = abs(p - threshold) < 0.10 or spread > 0.15
    if uncertain:
        cls, head = "unc", "⚠️ Uncertain — would require expert radiologist review"
    elif pred_idx == 1:
        cls, head = "pos", "🔴 Pattern consistent with PNEUMONIA"
    else:
        cls, head = "neg", "🟢 No pneumonia pattern detected"
    m2.markdown(
        f'<div class="result {cls}"><h3>{head}</h3>'
        f'P(pneumonia) = <b>{p:.1%}</b> · decision threshold {threshold:.0%} · '
        f'disagreement between the {len(ensemble)} fold models ±{spread:.1%}'
        f'<div class="small">For educational purposes only. This is a statistical pattern match, '
        f'not a diagnosis — {"it cannot rule pneumonia out." if pred_idx == 0 else "it cannot confirm pneumonia."}'
        f'</div></div>', unsafe_allow_html=True)

    # --- 3) class probability bar chart ---
    st.markdown("**Class probabilities** (average of the fold models)")
    st.bar_chart(pd.DataFrame({"NORMAL": [1 - p, 0.0], "PNEUMONIA": [0.0, p]}, index=config.CLASSES),
                 color=["#16a34a", "#dc2626"], y_label="Probability", height=260)

    # --- 4) details ---
    with st.expander("How to read the Grad-CAM heatmap", expanded=True):
        st.markdown(
            f"Red/yellow areas most increased the model's score for **{config.CLASSES[target]}** "
            f"(Grad-CAM on `{cfg['arch']}` last convolutional block). **Plausible** focus: inside the lung "
            "fields, over hazy/white opacities. **Suspicious** focus: image corners, text markers, "
            "shoulders, tubes or wires — that suggests a shortcut rather than real pathology.")
        if border > 0.40:
            st.warning(f"{border:.0%} of the heatmap lies in the outer border of the image — the "
                       "model may be relying on non-anatomical cues for this image.")
        else:
            st.write(f"Share of attention on the image border: {border:.0%} (lower is better).")
    with st.expander("Preprocessed image the model actually sees"):
        show_image(st, rgb, "Grayscale + CLAHE + resize", width=320)
    with st.expander("Per-fold probabilities (model agreement)"):
        st.bar_chart(pd.DataFrame({"P(pneumonia)": probs},
                                  index=[f"fold {i + 1}" for i in range(len(probs))]))


tab_analyze, tab_perf, tab_how, tab_ethics = st.tabs(
    ["🔍 Analyze an X-ray", "📊 Model performance", "🧠 How it works", "⚖️ Limitations & ethics"])

# --------------------------------------------------------------------------- #
# Analyze
# --------------------------------------------------------------------------- #
with tab_analyze:
    if cfg is None:
        st.info("No trained model found in `models/`. Run these from the project root, then reload:\n\n"
                "```\npython -m src.prepare_data\npython -m src.train\npython -m src.evaluate\n```")
    else:
        agree = st.checkbox("I understand this tool is for **educational purposes only** and its output "
                            "is not a diagnosis.")

        if not agree:
            st.info("Tick the box above to enable analysis.")
        else:
            render_analysis(cfg, ensemble, cam_model, threshold, cam_target, image_weight)

# --------------------------------------------------------------------------- #
# Performance
# --------------------------------------------------------------------------- #
with tab_perf:
    summary_md = config.OUTPUTS_DIR / "results_summary.md"
    if summary_md.exists():
        st.markdown(summary_md.read_text(encoding="utf-8"))
    else:
        st.info("Run `python -m src.evaluate` to populate this page.")
    st.markdown("**Why these metrics?** Sensitivity is the share of pneumonia cases caught — a missed case "
                "(false negative) can delay treatment, so we tuned the threshold for ≥95% sensitivity. "
                "Specificity is the share of healthy patients correctly cleared. PPV/NPV tell a clinician "
                "how much to trust a positive/negative result, and they change with disease prevalence.")
    figs = [("class_distribution.png", "Class distribution"),
            ("training_curves.png", "Training curves per fold"),
            ("cv_roc_curves.png", "Cross-validation ROC"),
            ("cv_threshold_tradeoff.png", "Threshold trade-off (CV)"),
            ("test_roc.png", "Held-out test ROC"),
            ("test_confusion_matrix.png", "Test confusion matrix (clinical threshold)"),
            ("test_confusion_matrix_05.png", "Test confusion matrix (threshold 0.5)"),
            ("gradcam_grid.png", "Grad-CAM: TP / TN / FP / FN examples")]
    existing = [(f, c) for f, c in figs if (config.FIGURES_DIR / f).exists()]
    for i in range(0, len(existing), 2):
        cols = st.columns(2)
        for col, (f, cap) in zip(cols, existing[i:i + 2]):
            show_image(col, str(config.FIGURES_DIR / f), cap)

# --------------------------------------------------------------------------- #
# How it works
# --------------------------------------------------------------------------- #
with tab_how:
    st.markdown("""
### Pipeline
1. **Preprocessing** — grayscale → CLAHE contrast enhancement → resize to 224×224 → ImageNet normalization.
   No horizontal flips during augmentation (a mirrored chest puts the heart on the wrong side).
2. **Model** — ImageNet-pretrained **ResNet-18** with a new 2-class head. Early layers frozen, `layer3`, `layer4`
   and the head fine-tuned (transfer learning works well with ~5k images and a CPU).
3. **Class imbalance** — the training pool has ~3 pneumonia images per normal image. We use **class-weighted
   cross-entropy** (weights ∝ 1/class frequency); focal loss and oversampling are also implemented.
4. **Validation** — **stratified, patient-grouped 5-fold cross-validation**: every fold keeps the class ratio and
   no patient appears in both train and validation.
5. **Decision threshold** — chosen on out-of-fold predictions to reach **≥95% sensitivity**, because missing
   pneumonia is worse than a false alarm. The held-out test set was never used for any choice.
6. **Prediction** — the 5 fold models are averaged; their disagreement is shown as an uncertainty signal.
7. **Explainability** — **Grad-CAM** on the last convolutional block (`layer4[-1]`) highlights the regions that
   drove the prediction.
""")

# --------------------------------------------------------------------------- #
# Ethics
# --------------------------------------------------------------------------- #
with tab_ethics:
    ethics = ROOT / "ETHICS.md"
    st.markdown(ethics.read_text(encoding="utf-8") if ethics.exists() else "ETHICS.md not found.")

st.divider()
st.caption(f"⚠️ {config.DISCLAIMER}")
