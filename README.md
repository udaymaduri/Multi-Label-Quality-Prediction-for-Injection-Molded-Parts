# Multi-Label Quality Prediction for Injection-Molded Parts

**Industrial AI · Manufacturing Quality · Multimodal Sensor Data · Machine Learning & Deep Learning**

An academic project exploring how manufacturing-process measurements can predict **multiple defects in the same injection-molding cycle**. The project compares conventional machine-learning baselines with a multimodal deep-learning model, following the **CRISP-DM** methodology.

> **Project scope:** This is a quality *prediction* project based on sensor measurements and **vision-derived / thermal-camera features**, not a raw-image object detection or segmentation system. The work was completed as an academic team project; my primary contribution was the **modeling phase** (Random Forest, XGBoost, and hybrid TCN).

## Problem statement

Injection-molded parts can suffer from several defects at once: sink marks, underfilling, sprue-circle defects, surface streaks, and material contamination. Treating every part as simply OK/not OK hides which defects may be present. The aim was to predict defect-specific risks from a mix of process measurements, so quality engineers could identify cycles requiring closer inspection.

**Research question:** How do tree-based models compare with a deep temporal model for multi-label defect prediction when the data contains both static process features and high-frequency sensor sequences?

## Dataset and inputs

The project used an injection-molding dataset combining multiple sensor modalities:

| Source | Example information | Use |
| --- | --- | --- |
| Process curves (`DXP_`) | 200 Hz pressure, position, and related sequences | Time-series inputs or aggregated statistics |
| Thermal camera (`IR_`) | Temperature-derived scalar measurements | Tabular process features |
| Vision camera (`CV_`) | Image-derived geometric measurements | Tabular process features |
| Machine-cycle (`E77_`) | Cycle-level measurements | Tabular process features |
| Other process sensors | Drying and dosing measurements | Additional tabular features |

The target was a **multi-label** prediction of seven specified defects: sink marks, underfilling, sprue-circle marks, three levels of streaking, and old granulate. A single cycle could have more than one positive label.

**Data availability:** The underlying manufacturing dataset is not included here. Do not upload source data unless sharing is authorized.

## Methodology

The work followed **CRISP-DM**: business understanding, data understanding, preparation, modeling, evaluation, and deployment recommendations.

### 1. Data preparation

- Audited missing values and label frequencies, including rare defects with very few positive examples.
- Used **experimental-period grouping** for the train/test split to reduce leakage from neighboring production cycles.
- Built tabular features from static sensor measurements and summary statistics extracted from process curves (e.g., mean, standard deviation, quantiles, energy, slope, and area under the curve).
- Prepared a separate sequence representation by aligning process curves to **200 time steps** for the temporal model.
- Fitted imputers and scalers on training data only.

### 2. Models compared

| Model | Approach | Handling of rare labels |
| --- | --- | --- |
| **Random Forest** | Multi-output classifier using engineered tabular features | `balanced_subsample` class weights |
| **XGBoost** | Binary relevance: one classifier per defect label | Per-label `scale_pos_weight` |
| **Hybrid Temporal Convolutional Network (TCN)** | PyTorch model combining dilated temporal convolutions over process curves with a dense branch for scalar features | Weighted `BCEWithLogitsLoss` |

The hybrid model fuses learned temporal and static representations before producing seven defect scores.

### 3. Evaluation

Models were compared using **macro precision, recall, F1-score, ROC-AUC, and PR-AUC**, along with per-label confusion matrices, curves, and feature importance for tree models.

#### Reported test-set results (default decision threshold: 0.5)

| Model | Macro precision | Macro recall | Macro F1 | Macro ROC-AUC | Macro PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.037 | **0.125** | 0.057 | **0.848** | **0.362** |
| XGBoost | **0.125** | 0.032 | 0.050 | 0.823 | **0.362** |
| Hybrid TCN | 0.120 | 0.046 | **0.066** | 0.609 | 0.297 |

**Interpretation:** The hybrid TCN had the highest macro F1 at the default threshold, whereas Random Forest had the highest macro recall and ROC-AUC. Overall F1 and recall values were low, so **none of these models should be considered ready for autonomous production quality decisions**.

The project also examined **per-label threshold tuning** to explore precision/recall trade-offs. These analyses are exploratory; threshold selection should be performed using a separate validation set before claiming an unbiased deployment improvement.

## Key observations

- **Class imbalance matters:** Several defects were extremely rare, making reliable detection difficult.
- **The model families behaved differently:** Tree-based and temporal architectures traded off precision and recall in different ways.
- **Injection-stage measurements were informative:** Feature-importance analysis highlighted injection position, pressure, cycle time, and thermal measurements.
- **Complexity is not always an advantage:** The temporal neural model was limited by the small number of observed production cycles.

## My contribution

My main responsibility in this academic team project was **model development (CRISP-DM Phase 4)**:

- Implemented and compared **Random Forest** and **XGBoost** approaches for multi-label defect prediction.
- Developed the **hybrid multimodal TCN** architecture in **PyTorch**, combining 200 Hz sensor sequences with tabular production features.
- Incorporated class-imbalance strategies in the model configurations and training setup.

Other project phases—including data exploration, preprocessing, and the shared evaluation report—were completed collaboratively.

## Technologies

`Python` · `PyTorch` · `scikit-learn` · `XGBoost` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `CRISP-DM`

## Limitations and future work

- **Small dataset and severe class imbalance:** Some labels had fewer than ten positive cycles.
- **Single held-out test period:** Performance may differ across machines, materials, and production conditions.
- **No cross-validation:** Variability across splits was not assessed.
- **Limited explainability:** Tree-model feature importance was included, but not SHAP or neural saliency analysis.
- **Future work:** Collect more examples of rare defects; use grouped cross-validation; tune thresholds on a validation split; test calibration and interpretability; evaluate robustness on additional production periods.

## Project context

Completed as part of the **Applied Industrial AI for Manufacturing** course in the M.Sc. Industrial Artificial Intelligence program at Hochschule Albstadt-Sigmaringen (June 2026).

**Source:** *Multi-Label Quality Prediction for Injection-Molded Parts*, academic project report (June 2026).

---

*Note: This README documents the methodology and findings from the report. Add installation, reproducibility, and command-line instructions only when the corresponding code and shareable data or sample data have been published in the repository.*
