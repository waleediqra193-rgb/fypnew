# Methodology & Pipeline Architecture

This document details the volumetric medical imaging, tumor segmentation, peritumoral ring engineering, 3D deep survival architectures, and leak-free multimodal evaluation protocols used in this study on the **NCI NSCLC-Radiogenomics** collection.

---

## 1. Cohort Standardization & Missingness Structure ($N = 211 \rightarrow 148$)

1. **Raw Collection:** 211 non-small cell lung cancer (NSCLC) patients with preoperative thoracic CT scans, genomic mutation status (`EGFR`, `KRAS`, `ALK`), clinical staging (`T`, `N`, `M`, histopathological grade, lymphovascular/pleural invasion), and follow-up survival/recurrence endpoints.
2. **Complete-Case Filtering (`n = 148`):** Filtering patients with severe clinical/genomic missingness (>50% missing staging covariates) and unavailable or unaligned 3D segmentations reduced the 3D deep learning cohort (`colab_data_package.zip`) to **148 patients** (`44` deaths / `43` recurrences / `64` composite disease-free survival events).
3. **Informative Missingness Analysis (`n = 63` Excluded):** Comparing excluded vs. included cases demonstrated that complete-case filtering is **not Missing Completely at Random (MCAR)**:
   - Mortality rate: **17.5%** (11/63 excluded) vs. **35.1%** (52/148 AIM+clinical complete), Fisher's exact **$p = 0.0132$**.
   - Median OS follow-up: **879 days** vs. **1,391 days**, Mann–Whitney **$p < 0.0001$**.
   - Pathological T/N/M staging missingness: **77.8%** (excluded) vs. **0.0%** (included).
   - **62 of the 63** excluded patients still retain valid DICOM CT volumes and survival outcomes.

---

## 2. 3D Volumetric Preprocessing & `nnU-Net` Segmentation

Implemented in [`src/preprocessing/ct_volume_pipeline.py`](../src/preprocessing/ct_volume_pipeline.py):

1. **DICOM-to-NIfTI with Affine Preservation:** Raw CT slice series are stacked via `SimpleITK.ImageSeriesReader` into single 3D NIfTI volumes while preserving the scanner coordinate direction, spacing, and origin (`LPS`/`RAS` anatomical orientation).
2. **Isotropic Spatial Resampling (`1.0 × 1.0 × 1.0 mm³`):** Heterogeneous clinical slice thicknesses (`1.0–3.0 mm`) are standardized via **BSpline interpolation** for continuous CT intensities and **Nearest-Neighbor interpolation** for discrete binary tumor masks.
3. **Mask Curation (`111` Manual + `37` Automated `nnU-Net`) & ITK-SNAP QA:**
   - Existing radiologist segmentations (`111` R01/AIM cases) were paired with automated masks generated via a Docker-containerized pretrained **`nnU-Net`** (`BAMF Health` oncological lesion weights) for unannotated cases (`37` cases), plus a custom **`nnU-Net v2` `Dataset001_LungCancer`** configuration (`87` labeled thorax CTs: `71` train, `16` test; `2d`, `3d_lowres`, `3d_fullres` plans — see [`nnunet_dataset_config.json`](../src/preprocessing/nnunet_dataset_config.json)).
   - Every image-mask pair was inspected in **ITK-SNAP** for exact matrix dimension parity and anatomical alignment (**0 empty masks across all 148 `128³` volumes**).
4. **Hounsfield Unit (HU) Lung Windowing:** Intensity clipping to `[-1000, +400]` HU and min-max scaling to `[0.0, 1.0]` (`float32`).
5. **5 mm 3D Peritumoral Microenvironment Shell:**
   $$M_{\text{ring}} = \text{Dilation}(M_T, k = 5\text{ voxels}) \setminus M_T$$
   At `1 × 1 × 1 mm³` isotropic resolution, a 5-voxel 6-connected morphological dilation captures the **5 mm invasive tumor-parenchyma interface**.
6. **Lesion-Centroid `128 × 128 × 128` 3D Cubes:** Both the Tumor Core (`ct * (M_T > 0)`) and Peritumoral Ring (`ct * (M_ring > 0)`) are cropped around the 3D lesion centroid into paired `128³` arrays (`data/processed_dl/{images,masks,rings}`).

---

## 3. 3D Deep Survival & Multimodal Fusion Architectures

| Model / Module | Source | Input Shape | Initialization | Loss Objective |
|---|---|---|---|---|
| **Dual-Stream 3D ResNet-18** | [`src/models/dual_stream_resnet3d.py`](../src/models/dual_stream_resnet3d.py) | `128³` Tumor + `128³` Ring | Kinetics-400 `r3d_18` (RGB stem averaged to 1 ch) | Breslow CoxPH (`cox_ph_loss`) |
| **Dual-Stream 3D DenseNet-121** | [`notebooks/02_DualStream_3D_DenseNet121_MONAI.ipynb`](../notebooks/02_DualStream_3D_DenseNet121_MONAI.ipynb) | `128³` Tumor + `128³` Ring | From scratch (`MONAI DenseNet121`) | Breslow CoxPH |
| **Dual-Stream 3D ViT** | [`notebooks/03_DualStream_3D_ViT_MONAI.ipynb`](../notebooks/03_DualStream_3D_ViT_MONAI.ipynb) | `96³` Tumor + `96³` Ring | From scratch (`MONAI ViT`, mean-pooled 768-D tokens) | Breslow CoxPH |
| **Modality-Dropout Gated Fusion 3D** | [`src/models/modality_dropout_fusion.py`](../src/models/modality_dropout_fusion.py) | `128³` Tumor + Ring + Pre-Op Tabular | Kinetics-400 `r3d_18` + `LayerNorm` MLP + learnable `missing_token` + Sigmoid gate | Breslow CoxPH |

---

## 4. Leak-Free Validation & Radiomics Extraction Hygiene

Implemented in [`src/audit/statistical_leakage_audit.py`](../src/audit/statistical_leakage_audit.py) and [`notebooks/05_Audited_5Fold_NestedCV_3D_Survival_Colab.ipynb`](../notebooks/05_Audited_5Fold_NestedCV_3D_Survival_Colab.ipynb):

- **Strict Pre-Treatment Features Only:** Post-event indicators (`Recurrence Location_*`) and post-operative treatment columns (`Adjuvant`, `Radiation`) are excluded prior to modeling.
- **In-Fold Preprocessing Isolation:** `SimpleImputer`, `StandardScaler`, L1 `SelectFromModel`, `OneHotEncoder`, and `TfidfVectorizer` are fitted **exclusively** inside each training fold.
- **Uncertainty Quantification:** All Harrell's C-Index and ROC-AUC metrics report **1,000-resample Out-of-Fold bootstrap 95% confidence intervals**.
- **60 Volumetric 3D Tumor+Ring Features:** Extracted directly on each patient's `128³` CT, Tumor Mask, and 5 mm Ring arrays (`vol`, `log_vol`, surface area, sphericity, 3D bounding-box spans, intensity percentiles/skew/kurtosis/entropy, 3D Sobel gradients, multi-scale Laplacian-of-Gaussian $\sigma \in \{1, 2\}\text{ mm}$, and Tumor-vs.-Ring contrast deltas).
