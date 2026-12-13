# Data Download, Preprocessing & Verification Guide

Because patient CT scans, `.npy` volumes, and clinical CSV tables belong to the third-party **National Cancer Institute (NCI) NSCLC-Radiogenomics** collection (and exceed GitHub file-size limits), **no patient imaging or CSV data is stored in this repository**. Follow the steps below to obtain the dataset from TCIA and regenerate the exact directory layout.

---

## 1. Download the Public NCI NSCLC-Radiogenomics Dataset

1. Download the official collection from **The Cancer Imaging Archive (TCIA)**:
   - Citation / DOI: `https://doi.org/10.7937/K9/TCIA.2017.7HS46ERV` (Bakr et al., *Scientific Data*, 2018).
2. Download the accompanying clinical & genomic spreadsheet:
   - `NSCLCR01Radiogenomic_DATA_LABELS_2018-05-22_1500-shifted.csv` ($N = 211$ patients).
3. Organize your raw data outside the tracked git tree (or inside `data/`, which is ignored by `.gitignore`):
   ```text
   data/
   ├── raw_clinical/
   │   └── NSCLCR01Radiogenomic_DATA_LABELS_2018-05-22_1500-shifted.csv
   ├── raw_nifti/
   │   ├── images/    # e.g., R01-001.nii.gz
   │   └── masks/     # Manual AIM/SEG masks + Docker nnU-Net generated masks
   └── processed_dl/
       ├── images/    # <CaseID>_CT.npy    (128x128x128 float32, [0, 1])
       ├── masks/     # <CaseID>_Mask.npy  (128x128x128 uint8, {0, 1})
       └── rings/     # <CaseID>_Ring.npy  (128x128x128 uint8, {0, 1})
   ```

---

## 2. Generate Automated Masks (`nnU-Net`) & Verify in ITK-SNAP

- For patients lacking radiologist segmentations, run Dockerized pretrained **`nnU-Net`** (`BAMF Health` weights) or train custom **`nnU-Net v2`** (`Dataset001_LungCancer`, 71 train / 16 test scans) using the config template in [`src/preprocessing/nnunet_dataset_config.json`](../src/preprocessing/nnunet_dataset_config.json).
- Inspect every CT/mask pair in **ITK-SNAP** to confirm identical voxel dimensions `(z, y, x)` and origin alignment before cropping.

---

## 3. Convert NIfTI CT + Mask into `128³` Tumor & 5 mm Ring Cubes

Install dependencies first:
```bash
pip install -r requirements.txt
```

Then run [`src/preprocessing/ct_volume_pipeline.py`](../src/preprocessing/ct_volume_pipeline.py) on any patient pair:

```bash
python -m src.preprocessing.ct_volume_pipeline \
  --ct data/raw_nifti/images/R01-001.nii.gz \
  --mask data/raw_nifti/masks/R01-001.nii.gz \
  --out-dir data/processed_dl \
  --case-id R01-001 \
  --cube-size 128 \
  --ring-mm 5
```

This performs:
1. `1.0 × 1.0 × 1.0 mm³` isotropic resampling (BSpline for CT, Nearest-Neighbor for mask)
2. Lung HU windowing (`[-1000, +400]` $\rightarrow$ `[0.0, 1.0]`)
3. 5 mm 3D morphological peritumoral ring extraction ($M_{\text{ring}} = \text{Dilation}(M_T, 5) \setminus M_T$)
4. Lesion-centroid cropping to `128 × 128 × 128` `.npy` volumes in `data/processed_dl/{images,masks,rings}`.
