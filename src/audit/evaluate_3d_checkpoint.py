"""
Evaluate a trained DualStreamResNet3D checkpoint on 128^3 Tumor + 5 mm Ring cubes,
running full stream ablations (Tumor-Only vs. Ring-Only) and bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import io
import os
import zipfile

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from src.audit.statistical_leakage_audit import bootstrap_ci_cindex
from src.models.dual_stream_resnet3d import DualStreamResNet3D


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DualStreamResNet3D checkpoint with stream ablations.")
    parser.add_argument("--checkpoint", required=True, help="Path to best_colab_model.pth")
    parser.add_argument("--data-zip", required=True, help="Path to colab_data_package.zip")
    parser.add_argument("--raw-csv", required=True, help="Path to raw TCIA NSCLC clinical CSV (N=211)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualStreamResNet3D(pretrained=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    with zipfile.ZipFile(args.data_zip) as dz:
        nlp_df = pd.read_csv(io.BytesIO(dz.read("preprocessed_clinical_data_nlp.csv")))
        nlp_df.columns = nlp_df.columns.str.strip()
        nlp_df = nlp_df.set_index("Case ID")
        avail_ids = [os.path.basename(n).replace("_CT.npy", "") for n in dz.namelist() if n.endswith("_CT.npy")]
        common_ids = nlp_df.index.intersection(avail_ids)
        nlp_df = nlp_df.loc[common_ids]

        all_pids = list(nlp_df.index)
        _, val_ids = train_test_split(all_pids, test_size=0.2, stratify=nlp_df["Survival Status"].astype(int), random_state=42)

        raw_df = pd.read_csv(args.raw_csv).set_index("Case ID").loc[val_ids]
        ct_dt = pd.to_datetime(raw_df["CT Date"], errors="coerce")
        death_dt = pd.to_datetime(raw_df["Date of Death"], errors="coerce")
        alive_dt = pd.to_datetime(raw_df["Date of Last Known Alive"], errors="coerce")
        rec_dt = pd.to_datetime(raw_df["Date of Recurrence"], errors="coerce")

        os_ev = (raw_df["Survival Status"].astype(str).str.strip().str.lower() == "dead").astype(int).values
        os_t = (death_dt.fillna(alive_dt) - ct_dt).dt.days.fillna(pd.to_numeric(raw_df["Time to Death (days)"], errors="coerce")).clip(lower=0).values
        rec_ev = (raw_df["Recurrence"].astype(str).str.strip().str.lower() == "yes").astype(int).values
        rfs_t = (rec_dt.fillna(death_dt).fillna(alive_dt) - ct_dt).dt.days.clip(lower=0).values
        dfs_ev = ((rec_ev == 1) | (os_ev == 1)).astype(int)

        r_both, r_tum, r_rng = [], [], []
        with torch.no_grad():
            for pid in val_ids:
                ct = np.load(io.BytesIO(dz.read(f"data/processed_dl/images/{pid}_CT.npy"))).astype(np.float32)
                mk = np.load(io.BytesIO(dz.read(f"data/processed_dl/masks/{pid}_Mask.npy"))) > 0
                rg = np.load(io.BytesIO(dz.read(f"data/processed_dl/rings/{pid}_Ring.npy"))) > 0
                t_in = torch.from_numpy((ct * mk)[None, None, ...]).to(device)
                g_in = torch.from_numpy((ct * rg)[None, None, ...]).to(device)
                z_in = torch.zeros_like(t_in)
                r_both.append(model(t_in, g_in).item())
                r_tum.append(model(t_in, z_in).item())
                r_rng.append(model(z_in, g_in).item())

    colab_t = nlp_df.loc[val_ids, "Time to Event (days)"].astype(float).values
    colab_e = nlp_df.loc[val_ids, "Survival Status"].astype(int).values

    for name, times, evs, preds in [
        ("Exact Colab Target (Both Streams)", colab_t, colab_e, r_both),
        ("Stream Ablation: Tumor-Only", colab_t, colab_e, r_tum),
        ("Stream Ablation: 5mm Ring-Only", colab_t, colab_e, r_rng),
        ("True Overall Survival Days", os_t, os_ev, r_both),
        ("True Composite DFS Days", rfs_t, dfs_ev, r_both),
        ("True Recurrence-Only Days", rfs_t, rec_ev, r_both),
    ]:
        pt, lo, hi = bootstrap_ci_cindex(times, evs, np.array(preds))
        print(f"  {name:35s}: C-Index = {pt:.4f} [95% CI: {lo:.3f}-{hi:.3f}]")


if __name__ == "__main__":
    main()
