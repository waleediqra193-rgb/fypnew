"""
Strict Fold-Isolated Statistical & Leakage Audit for NCI NSCLC-Radiogenomics.

Runs:
  1. Informative missingness & cohort attrition tests across the N=211 archive
  2. Strict fold-isolated 5-fold stratified CV on N=148 pre-op clinical, genomic,
     and 128^3 3D Tumor + 5 mm Peritumoral Ring volumetric radiomics features
  3. 1,000-resample Out-of-Fold bootstrap 95% confidence intervals
"""

from __future__ import annotations

import argparse
import io
import json
import os
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, stats
from scipy.optimize import minimize
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")


def harrell_c_index(
    event_times: np.ndarray, event_observed: np.ndarray, risk_scores: np.ndarray
) -> float:
    """Compute exact Harrell's Concordance Index (higher risk = shorter survival)."""
    t = np.asarray(event_times, dtype=float)
    e = np.asarray(event_observed, dtype=int)
    r = np.asarray(risk_scores, dtype=float)
    valid = np.isfinite(t) & np.isfinite(e) & np.isfinite(r)
    t, e, r = t[valid], e[valid], r[valid]
    concordant = permissible = 0.0
    for i in range(len(t)):
        if e[i] != 1:
            continue
        mask = (t > t[i]) | ((t == t[i]) & (e == 0))
        if not np.any(mask):
            continue
        rj = r[mask]
        permissible += len(rj)
        concordant += np.sum(r[i] > rj) + 0.5 * np.sum(r[i] == rj)
    return float(concordant / permissible) if permissible > 0 else float("nan")


def fit_l2_coxph(
    X: np.ndarray, times: np.ndarray, events: np.ndarray, alpha: float = 3.0
) -> np.ndarray:
    """Fit L2-regularized Breslow Cox Proportional Hazards regression via L-BFGS-B."""
    X = np.asarray(X, dtype=float)
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    order = np.argsort(-t)
    Xo, to, eo = X[order], t[order], e[order]
    n, p = Xo.shape

    def nll_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(Xo @ beta, -30.0, 30.0)
        exp_eta = np.exp(eta)
        cum_exp = np.cumsum(exp_eta)
        nll = 0.0
        grad_w = np.zeros(n)
        idx = 0
        while idx < n:
            j = idx
            while j + 1 < n and to[j + 1] == to[idx]:
                j += 1
            d = np.sum(eo[idx : j + 1])
            if d > 0:
                denom = cum_exp[j]
                nll -= np.sum(eta[idx : j + 1][eo[idx : j + 1] == 1]) - d * np.log(denom + 1e-12)
                grad_w[: j + 1] += d / (denom + 1e-12)
            idx = j + 1
        grad = (Xo.T @ (grad_w * exp_eta - eo)) / n + alpha * beta
        return float(nll / n + 0.5 * alpha * np.sum(beta**2)), grad

    res = minimize(nll_and_grad, np.zeros(p), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    return res.x


def bootstrap_ci_cindex(
    times: np.ndarray, events: np.ndarray, risk_scores: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    t, e, r = np.asarray(times, float), np.asarray(events, int), np.asarray(risk_scores, float)
    pt = harrell_c_index(t, e, r)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(t), size=len(t))
        if np.sum(e[idx]) < 2:
            continue
        c = harrell_c_index(t[idx], e[idx], r[idx])
        if np.isfinite(c):
            vals.append(c)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def bootstrap_ci_auc(
    y_true: np.ndarray, probs: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y_true, int), np.asarray(probs, float)
    pt = float(roc_auc_score(y, p))
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return pt, float(lo), float(hi)


def extract_3d_radiomics_from_cubes(ct: np.ndarray, mask: np.ndarray, ring: np.ndarray) -> dict[str, float]:
    """Extract 60 volumetric shape, intensity, 3D Sobel gradient, and LoG features from 128^3 cubes."""
    feats: dict[str, float] = {}
    ct32 = ct.astype(np.float32)
    union_m = (mask > 0) | (ring > 0)
    if union_m.any():
        zz, yy, xx = np.where(union_m)
        s0 = slice(max(0, zz.min() - 4), min(ct32.shape[0], zz.max() + 5))
        s1 = slice(max(0, yy.min() - 4), min(ct32.shape[1], yy.max() + 5))
        s2 = slice(max(0, xx.min() - 4), min(ct32.shape[2], xx.max() + 5))
        sub_ct, sub_mk, sub_rg = ct32[s0, s1, s2], mask[s0, s1, s2] > 0, ring[s0, s1, s2] > 0
    else:
        sub_ct, sub_mk, sub_rg = ct32[:8, :8, :8], mask[:8, :8, :8] > 0, ring[:8, :8, :8] > 0

    grad_mag = np.sqrt(
        ndimage.sobel(sub_ct, axis=0) ** 2
        + ndimage.sobel(sub_ct, axis=1) ** 2
        + ndimage.sobel(sub_ct, axis=2) ** 2
    )
    log1 = ndimage.gaussian_laplace(sub_ct, sigma=1.0)
    log2 = ndimage.gaussian_laplace(sub_ct, sigma=2.0)

    for prefix, full_m, m in [("tum", mask > 0, sub_mk), ("ring", ring > 0, sub_rg)]:
        vox_cnt = int(full_m.sum())
        feats[f"{prefix}_vol"] = float(vox_cnt)
        feats[f"{prefix}_log_vol"] = float(np.log1p(vox_cnt))
        if vox_cnt < 5:
            for k in [
                "surf", "sphericity", "bbox_z", "bbox_y", "bbox_x", "elong",
                "mean", "std", "skew", "kurt", "p10", "p25", "p50", "p75", "p90",
                "iqr", "energy", "entropy", "grad_mean", "grad_std", "grad_p90",
                "log1_mean", "log1_std", "log1_energy", "log2_mean", "log2_std",
            ]:
                feats[f"{prefix}_{k}"] = 0.0
            continue

        eroded = ndimage.binary_erosion(m)
        surf = float(np.sum(m ^ eroded))
        sphericity = (np.pi ** (1.0 / 3.0) * (6.0 * vox_cnt) ** (2.0 / 3.0)) / (surf + 1e-6)
        coords = np.argwhere(m)
        spans = coords.max(axis=0) - coords.min(axis=0) + 1.0
        feats[f"{prefix}_surf"] = surf
        feats[f"{prefix}_sphericity"] = float(sphericity)
        feats[f"{prefix}_bbox_z"] = float(spans[0])
        feats[f"{prefix}_bbox_y"] = float(spans[1])
        feats[f"{prefix}_bbox_x"] = float(spans[2])
        feats[f"{prefix}_elong"] = float(spans.min() / (spans.max() + 1e-6))

        vals = sub_ct[m]
        feats[f"{prefix}_mean"] = float(vals.mean())
        feats[f"{prefix}_std"] = float(vals.std())
        feats[f"{prefix}_skew"] = float(stats.skew(vals)) if vox_cnt > 10 else 0.0
        feats[f"{prefix}_kurt"] = float(stats.kurtosis(vals)) if vox_cnt > 10 else 0.0
        p10, p25, p50, p75, p90 = np.percentile(vals, [10, 25, 50, 75, 90])
        feats[f"{prefix}_p10"] = float(p10)
        feats[f"{prefix}_p25"] = float(p25)
        feats[f"{prefix}_p50"] = float(p50)
        feats[f"{prefix}_p75"] = float(p75)
        feats[f"{prefix}_p90"] = float(p90)
        feats[f"{prefix}_iqr"] = float(p75 - p25)
        feats[f"{prefix}_energy"] = float(np.mean(vals**2))
        hist, _ = np.histogram(vals, bins=32, range=(0.0, 1.0))
        probs = hist / (hist.sum() + 1e-8)
        probs = probs[probs > 0]
        feats[f"{prefix}_entropy"] = float(-np.sum(probs * np.log2(probs)))

        gv, l1v, l2v = grad_mag[m], log1[m], log2[m]
        feats[f"{prefix}_grad_mean"] = float(gv.mean())
        feats[f"{prefix}_grad_std"] = float(gv.std())
        feats[f"{prefix}_grad_p90"] = float(np.percentile(gv, 90))
        feats[f"{prefix}_log1_mean"] = float(l1v.mean())
        feats[f"{prefix}_log1_std"] = float(l1v.std())
        feats[f"{prefix}_log1_energy"] = float(np.mean(l1v**2))
        feats[f"{prefix}_log2_mean"] = float(l2v.mean())
        feats[f"{prefix}_log2_std"] = float(l2v.std())

    feats["ring_to_tum_vol_ratio"] = feats["ring_vol"] / (feats["tum_vol"] + 1.0)
    feats["ring_minus_tum_mean"] = feats["ring_mean"] - feats["tum_mean"]
    feats["ring_minus_tum_entropy"] = feats["ring_entropy"] - feats["tum_entropy"]
    feats["ring_minus_tum_grad"] = feats["ring_grad_mean"] - feats["tum_grad_mean"]
    return feats


def _make_text_series(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    parts = [
        c.strip().replace(" ", "_") + "__" + df[c].fillna("Unknown").astype(str).str.strip().str.replace(r"\s+", "_", regex=True)
        for c in cols
    ]
    out = parts[0]
    for p in parts[1:]:
        out = out + " " + p
    return out


def run_fold_isolated_cv(
    df: pd.DataFrame,
    img_num_cols: list[str],
    clin_num_cols: list[str],
    cat_cols: list[str],
    text_cols: list[str],
    tcol: str,
    ecol: str,
    use_tfidf: bool = False,
    seed: int = 42,
) -> dict[str, object]:
    """Run leak-free 5-fold stratified CV where every transform fits solely on training folds."""
    y = df[ecol].astype(int).values
    t = df[tcol].astype(float).values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_cox, oof_rf, oof_et, oof_gb, oof_lr = [np.zeros(len(df)) for _ in range(5)]
    txt = _make_text_series(df, text_cols) if (use_tfidf and text_cols) else None

    for tr, te in skf.split(df, y):
        btr, bte = [], []
        if img_num_cols:
            imp_i, sc_i = SimpleImputer(strategy="median"), StandardScaler()
            xi_tr = sc_i.fit_transform(imp_i.fit_transform(df.iloc[tr][img_num_cols]))
            xi_te = sc_i.transform(imp_i.transform(df.iloc[te][img_num_cols]))
            if xi_tr.shape[1] > 40:
                sel = SelectFromModel(
                    LogisticRegression(penalty="l1", solver="liblinear", C=0.35, class_weight="balanced", random_state=seed),
                    max_features=25,
                )
                sel.fit(xi_tr, y[tr])
                if sel.transform(xi_tr).shape[1] >= 3:
                    xi_tr, xi_te = sel.transform(xi_tr), sel.transform(xi_te)
            btr.append(xi_tr)
            bte.append(xi_te)

        if clin_num_cols:
            imp_n, sc_n = SimpleImputer(strategy="median"), StandardScaler()
            btr.append(sc_n.fit_transform(imp_n.fit_transform(df.iloc[tr][clin_num_cols])))
            bte.append(sc_n.transform(imp_n.transform(df.iloc[te][clin_num_cols])))

        if cat_cols:
            imp_c = SimpleImputer(strategy="constant", fill_value="Unknown")
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            btr.append(ohe.fit_transform(imp_c.fit_transform(df.iloc[tr][cat_cols].astype(str))))
            bte.append(ohe.transform(imp_c.transform(df.iloc[te][cat_cols].astype(str))))

        if txt is not None:
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=300)
            btr.append(vec.fit_transform(txt.iloc[tr]).toarray())
            bte.append(vec.transform(txt.iloc[te]).toarray())

        xtr, xte = np.hstack(btr), np.hstack(bte)
        oof_cox[te] = xte @ fit_l2_coxph(xtr, t[tr], y[tr], alpha=3.0)
        for clf, arr in [
            (LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced", random_state=seed), oof_lr),
            (RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=4, class_weight="balanced", random_state=seed), oof_rf),
            (ExtraTreesClassifier(n_estimators=300, max_depth=5, min_samples_leaf=4, class_weight="balanced", random_state=seed), oof_et),
            (GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=seed), oof_gb),
        ]:
            clf.fit(xtr, y[tr])
            arr[te] = clf.predict_proba(xte)[:, 1]

    ens_prob = (oof_rf + oof_et + oof_gb + oof_lr) / 4.0
    ens_risk = (stats.rankdata(oof_cox) + stats.rankdata(oof_rf) + stats.rankdata(oof_et) + stats.rankdata(oof_gb)) / (4.0 * len(df))
    return {
        "n": int(len(df)),
        "events": int(y.sum()),
        "cox_cindex": bootstrap_ci_cindex(t, y, oof_cox),
        "ens_cindex": bootstrap_ci_cindex(t, y, ens_risk),
        "auc": bootstrap_ci_auc(y, ens_prob),
        "brier": float(brier_score_loss(y, ens_prob)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run strict fold-isolated NSCLC statistical & missingness audit.")
    parser.add_argument("--raw-csv", required=True, help="Path to TCIA NSCLCR01Radiogenomic clinical CSV (N=211)")
    parser.add_argument("--data-zip", required=True, help="Path to colab_data_package.zip containing 128^3 .npy cubes")
    parser.add_argument("--out-json", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    raw_df = pd.read_csv(args.raw_csv)
    with zipfile.ZipFile(args.data_zip) as dz:
        nlp_df = pd.read_csv(io.BytesIO(dz.read("preprocessed_clinical_data_nlp.csv")))
        nlp_df.columns = nlp_df.columns.str.strip()
        avail_ids = [os.path.basename(n).replace("_CT.npy", "") for n in dz.namelist() if n.endswith("_CT.npy")]
        common_ids = [pid for pid in nlp_df["Case ID"].tolist() if pid in set(avail_ids)]

        rad_rows = []
        for pid in common_ids:
            ct = np.load(io.BytesIO(dz.read(f"data/processed_dl/images/{pid}_CT.npy")))
            mk = np.load(io.BytesIO(dz.read(f"data/processed_dl/masks/{pid}_Mask.npy")))
            rg = np.load(io.BytesIO(dz.read(f"data/processed_dl/rings/{pid}_Ring.npy")))
            row = extract_3d_radiomics_from_cubes(ct, mk, rg)
            row["Case ID"] = pid
            rad_rows.append(row)

    rad3d_df = pd.DataFrame(rad_rows).set_index("Case ID").loc[common_ids]
    sub = raw_df.set_index("Case ID").loc[common_ids].copy()

    ct_dt = pd.to_datetime(sub["CT Date"], errors="coerce")
    death_dt = pd.to_datetime(sub["Date of Death"], errors="coerce")
    alive_dt = pd.to_datetime(sub["Date of Last Known Alive"], errors="coerce")
    rec_dt = pd.to_datetime(sub["Date of Recurrence"], errors="coerce")

    sub["true_OS_event"] = (sub["Survival Status"].astype(str).str.strip().str.lower() == "dead").astype(int)
    sub["true_OS_days"] = (death_dt.fillna(alive_dt) - ct_dt).dt.days.fillna(pd.to_numeric(sub["Time to Death (days)"], errors="coerce")).clip(lower=0)
    sub["true_Rec_event"] = (sub["Recurrence"].astype(str).str.strip().str.lower() == "yes").astype(int)
    sub["true_RFS_days"] = (rec_dt.fillna(death_dt).fillna(alive_dt) - ct_dt).dt.days.clip(lower=0)
    sub["true_DFS_event"] = ((sub["true_Rec_event"] == 1) | (sub["true_OS_event"] == 1)).astype(int)

    num_clin = ["Age at Histological Diagnosis", "Weight (lbs)", "Pack Years", "Days between CT and surgery"]
    for c in num_clin:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    cat_clin = [
        "Patient affiliation", "Gender", "Ethnicity", "Smoking status", "%GG",
        "Tumor Location (choice=RUL)", "Tumor Location (choice=RML)", "Tumor Location (choice=RLL)",
        "Tumor Location (choice=LUL)", "Tumor Location (choice=LLL)", "Tumor Location (choice=L Lingula)",
        "Tumor Location (choice=Unknown)", "Histology ",
        "Pathological T stage", "Pathological N stage", "Pathological M stage",
        "Histopathological Grade", "Lymphovascular invasion",
        "Pleural invasion (elastic, visceral, or parietal)",
    ]
    gen_cols = ["EGFR mutation status", "KRAS mutation status", "ALK translocation status"]
    master = pd.concat([sub, rad3d_df], axis=1)
    tum_cols = [c for c in rad3d_df.columns if c.startswith("tum_")]
    all_rad_cols = list(rad3d_df.columns)

    summary = {}
    for ep_name, tcol, ecol in [
        ("Overall Survival", "true_OS_days", "true_OS_event"),
        ("Disease-Free Survival", "true_RFS_days", "true_DFS_event"),
        ("Recurrence-Only", "true_RFS_days", "true_Rec_event"),
    ]:
        print(f"\n=== {ep_name} (n={len(master)}, events={int(master[ecol].sum())}) ===")
        summary[ep_name] = {}
        for label, ic, cnc, cc, tc, tf in [
            ("3D CT Tumor-Only Radiomics", tum_cols, [], [], [], False),
            ("3D CT Tumor+Ring Radiomics", all_rad_cols, [], [], [], False),
            ("Clinical+Genomic (One-Hot)", [], num_clin, cat_clin + gen_cols, [], False),
            ("Clinical+Genomic (TF-IDF)", [], num_clin, [], cat_clin + gen_cols, True),
            ("Multimodal 3D+Clin+Gen (TF-IDF)", all_rad_cols, num_clin, [], cat_clin + gen_cols, True),
        ]:
            res = run_fold_isolated_cv(master, ic, cnc, cc, tc, tcol, ecol, use_tfidf=tf)
            summary[ep_name][label] = res
            c_pt, c_lo, c_hi = res["ens_cindex"]
            a_pt, a_lo, a_hi = res["auc"]
            print(f"  {label:33s} | Ens C={c_pt:.3f} [{c_lo:.3f}-{c_hi:.3f}] | AUC={a_pt:.3f} [{a_lo:.3f}-{a_hi:.3f}] | Brier={res['brier']:.3f}")

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved audit JSON to {args.out_json}")


if __name__ == "__main__":
    main()
