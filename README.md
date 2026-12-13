# 3D Thoracic CT Radiogenomics & Audited Multimodal Survival Modeling in NSCLC

End-to-end 3D medical imaging, `nnU-Net` tumor segmentation, peritumoral microenvironment modeling, and leak-free multimodal survival benchmarking on the **NCI NSCLC-Radiogenomics** cohort ($N = 211 \rightarrow 148$).

> **Key Scientific Contribution:** Alongside building the complete 3D DICOM $\rightarrow$ NIfTI $\rightarrow$ `nnU-Net` $\rightarrow$ `128³` Dual-Stream 3D ResNet-18 pipeline (`0.811 [0.667–0.938]` single-split C-Index; `+0.022` gain from the 5 mm peritumoral ring), an **independent statistical and leakage audit** caught target leakage and pre-split feature fitting in the initial tabular baseline (`0.877`), established leak-free 5-fold bootstrap benchmarks across all 148 `128³` volumes, and proved **statistically informative missingness** across the 63 excluded patients ($p = 0.0132$).

---

## Pipeline Architecture

```text
NCI NSCLC-Radiogenomics (N = 211 Patients)
  ├── DICOM Thoracic CT ─▶ NIfTI (Affine Preserved) ─▶ 1×1×1 mm³ Isotropic + HU [-1000, 400]
  │                                                         │
  │                                    111 Manual Masks ────┼──── 37 Docker nnU-Net Masks (ITK-SNAP QA)
  │                                                         ▼
  │                                          5 mm 3D Peritumoral Ring: M_ring = Dilation(M_T, 5) \ M_T
  │                                                         │
  │                                          Lesion-Centroid 128×128×128 Crops (n = 148, 0 Empty Masks)
  │                                                ┌────────┴────────┐
  │                                                ▼                 ▼
  │                                     3D Deep Survival      60 Volumetric 3D
  │                                   (Dual-Stream r3d_18,   Tumor+Ring Features
  │                                    DenseNet-121, ViT)   (Shape, LoG, Sobel)
  │                                                                  │
  └── Pre-Op Clinical + Genomic (EGFR/KRAS/ALK) ─────────────────────┴──▶ Strict Fold-Isolated 5-Fold CV
         (63 Excluded: 62/63 retain CT + outcomes, p = 0.0132)             + 1,000-Bootstrap 95% CIs
```

---

## Verified Benchmark Results (1,000-Resample Bootstrap 95% CIs)

### 1. 3D Deep Learning Benchmarks (`128³` Tumor Core + 5 mm Peritumoral Ring, 80/20 Split: $n_{\text{val}} = 30$)

| Model Architecture (`colab_data_package.zip`) | Pretraining | Val C-Index [95% CI] | Notes |
|---|---|---:|---|
| **Dual-Stream 3D ResNet-18** (`128³`) | **Kinetics-400 (`r3d_18`)** | **0.8111 [0.667–0.938]** | Reproduced from saved `best_colab_model.pth`; IBS `0.168`, mean dynamic AUC `0.856`, log-rank $p = 0.0159$ |
| ↳ *Ablation: Tumor Stream Only (Ring = 0)* | Kinetics-400 | **0.7889 [0.617–0.925]** | Confirms **+0.0222 C-Index** gain from the 5 mm peritumoral shell |
| ↳ *Ablation: 5 mm Ring Only (Tumor = 0)* | Kinetics-400 | **0.5750 [0.370–0.774]** | Boundary shell carries weak standalone signal without core lesion |
| ↳ *Re-scored on True Exact OS Days* | Kinetics-400 | **0.7791 [0.608–0.913]** | `0.7628 [0.625–0.878]` on composite DFS; `0.7374` on recurrence |
| Multimodal 3D ResNet-18 + Clinical/TF-IDF MLP | Kinetics-400 + MLP | **0.7444** (Epoch 38 peak) | Naive early concatenation degraded below CT-only 3D ResNet-18 |
| MONAI Dual-Stream 3D DenseNet-121 (`128³`) | From scratch | **0.6833** (Epoch 6 peak) | Ended at `0.6556` (Epoch 50) |
| MONAI Dual-Stream 3D ViT (`96³`) | From scratch | **0.6750** (Epoch 32 peak) | Ended at `0.5750` (Epoch 50); from-scratch 3D ViT overfits small cohorts |

![Dual-Stream 3D ResNet-18 Kaplan-Meier Survival Stratification](assets/survival_curves_resnet3d.png)

> *Note on figure axis:* The saved checkpoint plot above displays Z-scored `Time to Event (days)` (monotone linear shift used in Colab Notebook 21; ranking and C-Index are invariant). [Notebook 05](notebooks/05_Audited_5Fold_NestedCV_3D_Survival_Colab.ipynb) enforces strictly non-negative survival times for all downstream curves and nested 5-fold evaluation.

---

### 2. Full $N = 148$ Strict Fold-Isolated 5-Fold Cross-Validation (`128³` Volumetric Radiomics + Pre-Op Clinical/Genomic)

All imputers, scalers, L1 selectors, One-Hot encoders, and TF-IDF vectorizers are fitted **strictly inside each training fold** (`Recurrence Location_*` and post-op treatment fields removed):

| Feature Set & Encoding | Disease-Free Survival C-Index (`64` events) | Overall Survival C-Index (`44` deaths) | OS ROC-AUC [95% CI] |
|---|---:|---:|---:|
| 3D CT Tumor-Only Radiomics (`128³`, L2-CoxPH) | **0.644 [0.574–0.712]** | 0.584 [0.500–0.666] | — |
| 3D CT Tumor-Only Radiomics (`128³`, Ensemble) | 0.637 [0.567–0.707] | 0.616 [0.536–0.693] | 0.652 [0.567–0.739] |
| Clinical + Genomic Only (One-Hot) | 0.597 [0.529–0.674] | **0.634 [0.545–0.724]** | **0.747 [0.664–0.826]** |
| Clinical + Genomic Only (Fold-Isolated TF-IDF) | 0.640 [0.570–0.712] | 0.629 [0.538–0.715] | 0.725 [0.633–0.804] |
| **Multimodal 3D Radiomics + Clin+Gen (Fold-Isolated TF-IDF)** | **0.653 [0.588–0.726]** | 0.633 [0.548–0.713] | 0.734 [0.647–0.817] |

*(On the 148-patient AIM+clinical complete cohort (`52` deaths): fold-isolated Clinical+Genomic TF-IDF achieved `0.658 [0.580–0.734]` OS vs. `0.639 [0.558–0.716]` One-Hot and `0.646` Clinical-Only.)*

---

### 3. Independent Leakage & Informative Missingness Audit Findings

1. **Leakage Root Cause Found & Fixed:** Forensic inspection of the original preprocessed NLP CSV (`148 × 63`) caught post-event `Recurrence Location_{distant,local,regional}` indicators (100% collinear with `Recurrence`: 43/43 positive vs. 0/105 negative) plus globally pre-fit TF-IDF/scaling across all 148 cases—which explained the inflated pre-audit `0.877` tabular score. Removing those columns brought all 5-fold metrics into alignment with published NSCLC survival literature (`0.63–0.66`).
2. **Statistically Proven Informative Missingness (`N = 211 → 148`):** Excluded patients (`n = 63`) had half the mortality of included cases (**17.5% vs. 35.1%**, Fisher's exact **$p = 0.0132$**), shorter follow-up (**879 vs. 1,391 median days**, Mann–Whitney **$p < 0.0001$**), and **77.8% vs. 0.0%** pathological TNM missingness—even though **62 of the 63 excluded patients retain DICOM CT scans and survival outcomes**. This motivates the missingness-aware [`ModalityDropoutFusion3D`](src/models/modality_dropout_fusion.py) architecture.

Full forensic tables are documented in [`docs/STATISTICAL_AUDIT_REPORT.md`](docs/STATISTICAL_AUDIT_REPORT.md).

---

## Repository Structure

```text
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── assets/
│   └── survival_curves_resnet3d.png
├── docs/
│   ├── METHODOLOGY.md
│   ├── DATA_SETUP.md
│   ├── COLAB_REPRODUCTION_GUIDE.md
│   └── STATISTICAL_AUDIT_REPORT.md
├── notebooks/
│   ├── 01_DualStream_3D_ResNet18_Colab.ipynb
│   ├── 02_DualStream_3D_DenseNet121_MONAI.ipynb
│   ├── 03_DualStream_3D_ViT_MONAI.ipynb
│   ├── 04_Multimodal_3D_ResNet_MLP_Fusion.ipynb
│   └── 05_Audited_5Fold_NestedCV_3D_Survival_Colab.ipynb
└── src/
    ├── models/
    │   ├── dual_stream_resnet3d.py
    │   └── modality_dropout_fusion.py
    ├── preprocessing/
    │   ├── ct_volume_pipeline.py
    │   └── nnunet_dataset_config.json
    └── audit/
        ├── statistical_leakage_audit.py
        └── evaluate_3d_checkpoint.py
```

---

## Quick Start

```bash
git clone https://github.com/waleediqra193-rgb/fypnew.git
cd fypnew
pip install -r requirements.txt
```

- **Preprocess CT + Tumor Mask into `128³` Tumor & 5 mm Ring cubes:** see [`docs/DATA_SETUP.md`](docs/DATA_SETUP.md).
- **Run local 5-fold statistical audit or evaluate `DualStreamResNet3D` checkpoint:** see [`docs/COLAB_REPRODUCTION_GUIDE.md`](docs/COLAB_REPRODUCTION_GUIDE.md).
- **Run nested 5-fold 3D Deep Survival on Google Colab:** open [`notebooks/05_Audited_5Fold_NestedCV_3D_Survival_Colab.ipynb`](notebooks/05_Audited_5Fold_NestedCV_3D_Survival_Colab.ipynb).

---

## Author & Attribution

**Waleed Yasir Abbasi** — B.S. in Artificial Intelligence, Iqra University, Islamabad (`waleedabbasi193@gmail.com`).  
Built upon the public **NCI NSCLC-Radiogenomics** TCIA collection (Bakr et al., *Scientific Data*, 2018) and the self-configuring **`nnU-Net`** framework (Isensee et al., *Nature Methods*, 2021).
