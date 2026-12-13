# NSCLC-Radiogenomics End-to-End Google Drive & Local Statistical Audit Report

**Date:** December 13, 2026  
**Audited Sources (Google Drive + Local):**
- `colab_data_package.zip` (`508.9 MB`): All **148 patients'** 3D `128 × 128 × 128` CT (`float32`), Tumor Mask (`uint8`), and 5 mm Peritumoral Ring (`uint8`) `.npy` volumes (**444 3D arrays total; 0 empty masks**), plus `preprocessed_clinical_data_nlp.csv` (`148 × 63`).
- `LungCancer_Project_Backup.zip` (`235.4 MB`): Saved checkpoint `best_colab_model.pth`, `model_config.py`, `results_report.txt`, and `survival_curves.png`.
- **Colab 3D Deep Learning Notebooks:** `21_Deep_Learning_3D_Model_COLAB.ipynb` (Kinetics-400 `r3d_18`), `22_Deep_Learning_DenseNet.ipynb` (MONAI 3D `DenseNet121`), `24_Deep_Learning_Swin.ipynb` (MONAI 3D `ViT`, `96³`), `25_Deep_Learning_Fusion.ipynb` (`r3d_18` + Clinical/TF-IDF MLP).
- **Segmentation Folders on Drive:** `nnUNet_raw/Dataset001_LungCancer` (`87` labeled scans: `71` train, `16` test; `2d`, `3d_lowres`, `3d_fullres` plans), `segfull` (`87` scans), and `output` (`172` BAMF Health / nnU-Net patient folders).
- **Full Raw Clinical/Genomic Archive:** `NSCLCR01Radiogenomic_DATA_LABELS_2018-05-22_1500-shifted.csv` ($N = 211$).

---

## 1. Cohort Attrition & Informative Missingness ($N = 211 \rightarrow 148$)

| Cohort Slice | Patients ($n$) | Deaths ($\%$) | Recurrences ($\%$) | Median OS Follow-Up (IQR) | Path. T/N/M Missingness |
|---|---:|---:|---:|---:|---:|
| **Full TCIA Archive** | 211 | 63 (29.9%) | 54 / 210 (25.7%) | — | 23.2% |
| **Colab 3D Modeling Cohort** (`colab_data_package.zip`) | 148 | 44 (29.7%) | 43 (29.1%) | — | — |
| **AIM + Clinical Complete Cohort** (`integrated_clinical_aim`) | 148 | 52 (35.1%) | 42 (28.4%) | 1,391 d (698–1,984) | 0.0% |
| **Excluded Cohort** ($211 - 148$) | 63 | 11 (17.5%) | 12 / 62 (19.4%) | 879 d (599–1,164) | 77.8% |

- **Statistically Informative Missingness:** Excluded patients ($n = 63$) exhibit half the mortality rate of included complete cases (**17.5% vs. 35.1%**, Fisher's exact **$p = 0.0132$**), shorter follow-up (**879 vs. 1,391 median days**, Mann–Whitney **$p < 0.0001$**), and **77.8% vs. 0.0%** pathological TNM missingness (`EGFR`/`KRAS`/`ALK` missing in **18.5%–25.6%** across all 211 patients). Exactly **62 of the 63 excluded patients** retain DICOM CT scans and valid survival outcomes.

---

## 2. Live CUDA GPU Audit of All Four 3D Deep Learning Models ($n = 148$, 80/20 Split: $n_{\text{train}}=118, n_{\text{val}}=30$, 9 Val Deaths)

We loaded `best_colab_model.pth` directly onto CUDA (`NVIDIA GeForce GTX 1650`) and ran exact inference across all 148 `128 × 128 × 128` Tumor and 5 mm Peritumoral Ring volumes (`1,000`-resample bootstrap 95% CIs):

| 3D Architecture & Input (`colab_data_package.zip`) | Pretraining | Val C-Index [95% CI] | Key Forensic Finding |
|---|---|---:|---|
| **Dual-Stream 3D ResNet-18** (`128³` Tumor + 5 mm Ring) | **Kinetics-400 (`r3d_18`)** | **0.8111 [0.667–0.938]** | Reproduced exact Colab checkpoint (`0.856` mean dynamic AUC, `0.168` IBS, log-rank $p = 0.0159$). Zero target-column leakage; wide CI reflects $n_{\text{val}} = 30$ single-split selection. |
| ↳ *Ablation: Tumor Stream Only (Ring zeroed)* | Kinetics-400 | **0.7889 [0.617–0.925]** | 5 mm peritumoral ring adds **+0.0222 C-Index** over tumor core alone. |
| ↳ *Ablation: 5 mm Ring Stream Only (Tumor zeroed)* | Kinetics-400 | **0.5750 [0.370–0.774]** | Boundary shell alone carries weak standalone signal without tumor core. |
| ↳ *Re-scored on Exact True OS Days* (`Death/Alive - CT Date`) | Kinetics-400 | **0.7791 [0.608–0.913]** | Fixes Notebook 21's pairing of Death event with RFS time; confirms genuine prognostic 3D CT signal (**0.7628 [0.625–0.878]** on composite DFS; **0.7374** on recurrence). |
| **Multimodal 3D ResNet-18 + Clinical/TF-IDF MLP** (`Nb 25`) | Kinetics-400 + MLP | **0.7444** (Epoch 38 peak) | Naive early concatenation degraded below image-only 3D ResNet-18 (`0.8111`) and dropped to `0.6000` by Epoch 41. |
| **MONAI Dual-Stream 3D DenseNet-121** (`128³`, `Nb 22`) | From scratch | **0.6833** (Epoch 6 peak) | Ended at `0.6556` (Epoch 50); underperformed pretrained `r3d_18`. |
| **MONAI Dual-Stream 3D Vision Transformer (`ViT`)** (`96³`, `Nb 24`) | From scratch | **0.6750** (Epoch 32 peak) | Ended at `0.5750` (Epoch 50); from-scratch 3D ViT overfits small oncology cohorts without domain pretraining. |

---

## 3. Full $N = 148$ Strict Fold-Isolated 5-Fold Cross-Validation (`128³` 3D Volumetric Radiomics + Pre-Op Clinical & Genomic)

We extracted **60 3D volumetric shape, intensity, 3D Sobel gradient, and multi-scale 3D LoG ($\sigma = 1, 2\text{ mm}$) features** directly from all 148 patients' `128³` Tumor and 5 mm Peritumoral Ring volumes, and benchmarked them against strictly pre-operative clinical and genomic features under **fold-isolated 5-fold stratified CV** (`SimpleImputer`, `StandardScaler`, in-fold L1 selection, `OneHotEncoder`, and `TfidfVectorizer` fit exclusively on each training fold; `1,000`-resample bootstrap 95% CIs):

### A. Disease-Free Survival / Composite RFS ($N = 148$, 64 events)

| Modality & Encoding (Strict 5-Fold Stratified CV) | L2-CoxPH C-Index [95% CI] | Hybrid Ensemble C-Index [95% CI] | ROC-AUC [95% CI] | Brier |
|---|---:|---:|---:|---:|
| 3D CT Tumor-Only Radiomics (`128³`) | **0.644 [0.574–0.712]** | 0.637 [0.567–0.707] | 0.681 [0.596–0.765] | 0.223 |
| 3D CT 5 mm Ring-Only Radiomics (`128³`) | 0.630 [0.556–0.703] | 0.603 [0.533–0.681] | 0.605 [0.519–0.695] | 0.240 |
| 3D CT Tumor + 5 mm Ring Radiomics (`128³`) | 0.619 [0.542–0.686] | 0.608 [0.536–0.684] | 0.616 [0.530–0.700] | 0.241 |
| Clinical + Genomic Only (One-Hot) | 0.605 [0.529–0.683] | 0.597 [0.529–0.674] | 0.673 [0.591–0.760] | 0.224 |
| Clinical + Genomic Only (Fold-Isolated TF-IDF) | 0.574 [0.490–0.661] | 0.640 [0.570–0.712] | **0.718 [0.634–0.797]** | **0.214** |
| Multimodal: 3D Radiomics + Clin+Gen (One-Hot) | 0.637 [0.564–0.705] | 0.616 [0.549–0.689] | 0.673 [0.586–0.756] | 0.224 |
| **Multimodal: 3D Radiomics + Clin+Gen (Fold-Isolated TF-IDF)** | 0.630 [0.561–0.699] | **0.653 [0.588–0.726]** | 0.706 [0.624–0.790] | 0.215 |

### B. True Overall Survival ($N = 148$, 44 deaths)

| Modality & Encoding (Strict 5-Fold Stratified CV) | L2-CoxPH C-Index [95% CI] | Hybrid Ensemble C-Index [95% CI] | ROC-AUC [95% CI] | Brier |
|---|---:|---:|---:|---:|
| 3D CT Tumor-Only Radiomics (`128³`) | 0.584 [0.500–0.666] | 0.616 [0.536–0.693] | 0.652 [0.567–0.739] | 0.209 |
| 3D CT Tumor + 5 mm Ring Radiomics (`128³`) | 0.573 [0.488–0.656] | 0.592 [0.506–0.675] | 0.627 [0.537–0.720] | 0.218 |
| **Clinical + Genomic Only (One-Hot)** | **0.585 [0.491–0.685]** | **0.634 [0.545–0.724]** | **0.747 [0.664–0.826]** | **0.186** |
| Clinical + Genomic Only (Fold-Isolated TF-IDF) | 0.546 [0.446–0.642] | 0.629 [0.538–0.715] | 0.725 [0.633–0.804] | 0.194 |
| Multimodal: 3D Radiomics + Clin+Gen (One-Hot) | 0.576 [0.487–0.660] | 0.626 [0.544–0.710] | 0.719 [0.633–0.803] | 0.194 |
| Multimodal: 3D Radiomics + Clin+Gen (Fold-Isolated TF-IDF) | 0.548 [0.461–0.635] | 0.633 [0.548–0.713] | 0.734 [0.647–0.817] | 0.191 |

### C. True Recurrence-Only ($N = 148$, 43 recurrences)
- **3D CT Tumor-Only Radiomics (`128³`):** L2-CoxPH **`0.635 [0.548–0.716]`**
- **Clinical + Genomic Only:** One-Hot **`0.606 [0.524–0.694]`** vs. Fold-Isolated TF-IDF **`0.656 [0.564–0.736]`**
- **Multimodal 3D Radiomics + Clin+Gen (TF-IDF):** **`0.631 [0.538–0.719]`**

---

## 4. Direct Target Leakage Root-Cause Verification (`preprocessed_clinical_data_nlp.csv`)

Inspecting `preprocessed_clinical_data_nlp.csv` (`148 × 63`) directly from `colab_data_package.zip` confirmed why the original tabular ensemble reported `0.877` vs. `0.682`:
1. `Recurrence Location_distant`, `Recurrence Location_local`, and `Recurrence Location_regional` were retained in the feature matrix and are **100.0% collinear with `Recurrence == 1.0`** (`43/43` recurrence cases positive vs. `0/105` non-recurrence cases).
2. All 15 `tfidf_*` columns and numeric covariates were pre-fit and globally Z-scored across all 148 patients before cross-validation.
3. Once stripped and evaluated strictly in-fold across all 148 patients, multimodal C-Index lands at **`0.653 [0.588–0.726]`** (DFS), **`0.633 [0.548–0.713]`** (OS on the 148 3D cohort; **`0.658 [0.580–0.734]`** on the 148 AIM+clinical cohort), and **`0.631–0.656`** (recurrence)—with overlapping confidence intervals between TF-IDF and One-Hot.
