# Limitations, Bias & Ethical Considerations

> **⚠️ For educational purposes only.** This classifier is a student project. It is not a medical
> device, has not been clinically validated or cleared by any regulator (e.g. FDA, CE), and must
> never be used to diagnose, triage, or treat a real patient.

## 1. Intended use (and what it is *not* for)

| Intended | Not intended |
|---|---|
| Learning how medical image classifiers are built, evaluated and explained | Diagnosing or screening real patients |
| Demonstrating sensitivity/specificity trade-offs and Grad-CAM | Adults, lateral views, CT scans, or any non-chest image |
| Discussing failure modes and bias in healthcare AI | Distinguishing pneumonia types, COVID-19, TB, or other diseases |

## 2. The cost of errors is not symmetric

- **False negative (missed pneumonia):** a sick child may be sent home without antibiotics. This is
  the most dangerous error, so the decision threshold was chosen on cross-validation predictions to
  reach **≥ 95% sensitivity**, accepting more false positives in exchange.
- **False positive (false alarm):** leads to unnecessary antibiotics (contributing to antimicrobial
  resistance), extra imaging, cost and parental anxiety. Not harmless — only less harmful.
- The app shows an **"uncertain"** state when the probability is close to the threshold or the five
  fold models disagree, rather than forcing a confident-looking yes/no.

## 3. Dataset limitations and sources of bias

The data is the Guangzhou Women and Children's Medical Center pediatric dataset
(Kermany et al., *Cell* 2018; Kaggle "Chest X-Ray Images (Pneumonia)").

- **Age bias — children only (1–5 years).** Pediatric chests differ from adult chests (thymus, size,
  proportions, typical pneumonia patterns). Performance on adults or the elderly — the population
  with the highest pneumonia mortality — is unknown and likely worse.
- **Single hospital, single country.** One institution's X-ray machines, exposure settings, patient
  positioning and population. Models often lose substantial accuracy on data from other hospitals
  (domain shift). Performance across ethnicities and other geographies cannot be assumed.
- **No demographic metadata.** The dataset has no sex, ethnicity, or socioeconomic information, so
  **we cannot audit fairness across demographic groups.** This is itself a finding: a model that
  cannot be audited for subgroup performance should not be deployed. As a partial substitute we
  report sensitivity separately for **bacterial vs. viral** pneumonia (*hidden stratification* —
  a good overall score can hide a weak subgroup).
- **Unrealistic class balance.** About 74% of the training images and 63% of the test images show
  pneumonia — far more than a real clinic. PPV and NPV depend on prevalence, so we also report them at
  5–50% prevalence. At low prevalence, even a good model produces many false positives per true one.
- **Label quality.** Labels came from physician grading of the images, not from confirmed diagnoses
  (e.g. lab tests or clinical follow-up). Some images are likely mislabeled, and the original test set
  was curated differently from the training set.
- **Multiple images per patient.** File names reveal the patient; we grouped folds by patient so the
  model is never validated on a child it saw in training. Without this, scores would be inflated.
- **Possible shortcut learning.** Models trained on hospital X-rays can learn *non-medical* cues: text
  markers, image borders, positioning, portable vs. fixed machines (sicker patients are imaged
  differently). Grad-CAM and the "border attention" score are used to look for this; high attention
  outside the lungs is a red flag.

## 4. Limits of the explanations (Grad-CAM)

- Grad-CAM is coarse (a 7×7 grid upsampled to the image) and shows **where** evidence was found,
  not **what** feature was recognized or **why**.
- A heatmap over the lungs does not prove the model reasons like a radiologist; a plausible-looking
  map can still accompany a wrong prediction.
- Explanations can create **false confidence** ("it looked at the right place, so it must be right").
  They should prompt scrutiny, not replace it.

## 5. Risks in real-world use

- **Automation bias:** clinicians may over-trust a confident AI output and overlook their own
  findings. Any real tool must be designed as decision *support*, with a human accountable for the
  decision.
- **Accountability:** if a model error harms a patient, responsibility is unclear (developer,
  hospital, clinician). Regulated medical software requires a quality management system, clinical
  validation and post-market monitoring — none of which exist here.
- **Privacy:** medical images are sensitive health data (HIPAA in the US, GDPR in Europe). This app
  processes uploads in memory and does not store them, but users should never upload identifiable
  patient images to a demo tool.
- **Equity:** deploying a model trained on one population to another can widen existing health
  disparities if it fails more often for under-represented groups.

## 6. What would be needed before any clinical use

1. External validation on multi-site, multi-country, adult and pediatric data.
2. Subgroup performance analysis by age, sex, ethnicity, device and acquisition type.
3. Prospective study comparing clinicians with and without the tool.
4. Calibration checks so that "80% probability" means ~80% in practice.
5. Monitoring for data drift after deployment, and a clear process for reporting failures.
6. Regulatory clearance as Software as a Medical Device (SaMD).

## 7. References

- Kermany D. et al. (2018). *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning.* Cell 172(5).
- Rajpurkar P. et al. (2017). *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning.* arXiv:1711.05225.
- Selvaraju R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.
- Zech J. et al. (2018). *Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs.* PLOS Medicine.
- Oakden-Rayner L. et al. (2020). *Hidden stratification causes clinically meaningful failures in machine learning for medical imaging.* ACM CHIL.
- Lin T.-Y. et al. (2017). *Focal Loss for Dense Object Detection.* ICCV.
