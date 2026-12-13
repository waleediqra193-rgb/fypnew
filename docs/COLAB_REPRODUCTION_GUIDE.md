# Reproducing Experiments Locally & on Google Colab

This guide covers reproducing both (A) the **local fold-isolated statistical & 3D checkpoint audit** and (B) **nested 5-fold 3D Deep Learning training on Google Colab**.

---

## A. Local Reproduction (Statistical Audit & 3D Checkpoint Verification)

### 1. Run the Leak-Free 5-Fold Statistical & Missingness Audit ($N = 211 \rightarrow 148$)

Requires the TCIA clinical CSV (`NSCLCR01Radiogenomic_DATA_LABELS_2018-05-22_1500-shifted.csv`) and your preprocessed `128³` `colab_data_package.zip`:

```bash
python -m src.audit.statistical_leakage_audit \
  --raw-csv data/raw_clinical/NSCLCR01Radiogenomic_DATA_LABELS_2018-05-22_1500-shifted.csv \
  --data-zip data/colab_data_package.zip \
  --out-json data/nsclc_audit_results.json
```

Outputs fold-isolated **5-fold stratified CV C-Index, ROC-AUC, Integrated/Binary Brier Score**, and **1,000-resample bootstrap 95% CIs** across:
- `3D CT Tumor-Only Radiomics`
- `3D CT Tumor + 5 mm Ring Radiomics`
- `Clinical + Genomic (One-Hot vs. Fold-Isolated TF-IDF)`
- `Multimodal 3D Radiomics + Clinical + Genomic`

for **Overall Survival**, **Disease-Free Survival**, and **Recurrence-Only** endpoints.

### 2. Reproduce Dual-Stream 3D ResNet-18 Checkpoint & Stream Ablations

```bash
python -m src.audit.evaluate_3d_checkpoint \
  --checkpoint checkpoints/best_colab_model.pth \
  --data-zip data/colab_data_package.zip \
  --raw-csv data/raw_clinical/NSCLCR01Radiogenomic_DATA_LABELS_2018-05-22_1500-shifted.csv
```

Verifies:
- **Both Streams (`128³` Tumor + 5 mm Ring):** `0.8111 [95% CI: 0.667–0.938]`
- **Tumor-Only Ablation (Ring zeroed):** `0.7889 [95% CI: 0.617–0.925]`
- **5 mm Ring-Only Ablation (Tumor zeroed):** `0.5750 [95% CI: 0.370–0.774]`
- **True Overall Survival Days (`Death/Alive - CT Date`):** `0.7791 [95% CI: 0.608–0.913]`

---

## B. Google Colab Reproduction (Nested 5-Fold 3D Training)

| Notebook | Purpose | Compute |
|---|---|---|
| [`notebooks/01_DualStream_3D_ResNet18_Colab.ipynb`](../notebooks/01_DualStream_3D_ResNet18_Colab.ipynb) | Original 80/20 Dual-Stream `r3d_18` (`128³`) baseline | T4 / L4 GPU |
| [`notebooks/02_DualStream_3D_DenseNet121_MONAI.ipynb`](../notebooks/02_DualStream_3D_DenseNet121_MONAI.ipynb) | MONAI Dual-Stream 3D `DenseNet121` (`128³`) comparison | T4 / L4 GPU |
| [`notebooks/03_DualStream_3D_ViT_MONAI.ipynb`](../notebooks/03_DualStream_3D_ViT_MONAI.ipynb) | MONAI Dual-Stream 3D `ViT` (`96³`) comparison | T4 / L4 GPU |
| [`notebooks/04_Multimodal_3D_ResNet_MLP_Fusion.ipynb`](../notebooks/04_Multimodal_3D_ResNet_MLP_Fusion.ipynb) | Early-fusion `r3d_18` + MLP baseline | T4 / L4 GPU |
| **[`notebooks/05_Audited_5Fold_NestedCV_3D_Survival_Colab.ipynb`](../notebooks/05_Audited_5Fold_NestedCV_3D_Survival_Colab.ipynb)** | **Leak-free 5-fold nested CV (`DualStreamResNet3D` & `ModalityDropoutFusion3D`) + 1,000-bootstrap 95% CIs** | T4 / L4 GPU (~30 min) |

### Running Notebook 05 on Google Colab
1. Upload `colab_data_package.zip` to Google Drive at `/MyDrive/colab_data_package.zip`.
2. Open [`notebooks/05_Audited_5Fold_NestedCV_3D_Survival_Colab.ipynb`](../notebooks/05_Audited_5Fold_NestedCV_3D_Survival_Colab.ipynb) in Google Colab (**Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU**).
3. Click **Runtime $\rightarrow$ Run all**. The notebook automatically strips leaking post-event/pre-fit columns, runs strict inner-val checkpoint selection inside each outer test fold, and computes pooled Out-of-Fold C-Index + 1,000-bootstrap 95% CIs.
