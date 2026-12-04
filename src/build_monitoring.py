"""Buat batch bulanan SIMULASI dan hitung metrik pemantauan.

Dataset tidak punya tanggal, jadi tiap bulan adalah sampel ulang dari test set.
Referensi = validation set. Jalankan: python -m src.build_monitoring
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import monitoring as mon

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "monitoring"
TARGET = "SeriousDlqin2yrs"
BATCH, MONTHS, SEED = 5000, 12, 42


def scenario(month):
    if month <= 6:
        return "Stabil"
    if month <= 9:
        return "Pergeseran populasi"
    return "Pergeseran populasi + default naik"


def sample_month(df, month, rng):
    """Skenario buatan: peminjam utilisasi tinggi makin banyak (bulan 7+),
    lalu default naik pada profil yang sama (bulan 10+)."""
    w = np.ones(len(df))
    if month >= 7:
        strength = min(month - 6, 4) / 4
        w += 3 * strength * (df["RevolvingUtilizationOfUnsecuredLines"] > 0.7).to_numpy()
    if month >= 10:
        w *= np.where(df[TARGET] == 1, 1 + 0.3 * (month - 9), 1.0)
    idx = rng.choice(len(df), size=BATCH, replace=True, p=w / w.sum())
    return df.iloc[idx]


def main():
    xgb = joblib.load(ROOT / "models" / "xgb.joblib")
    iso = joblib.load(ROOT / "models" / "iso_xgb.joblib")
    grade = joblib.load(ROOT / "models" / "grade_config.joblib")
    feats = xgb.get_booster().feature_names

    def score(path):
        df = pd.read_csv(path)
        df["PD"] = iso.predict(xgb.predict_proba(df[feats])[:, 1])
        df["grade"] = pd.cut(df["PD"], bins=grade["bins"], labels=grade["labels"], right=False)
        return df

    ref = score(ROOT / "data" / "clean" / "val_clean.csv")
    cur = score(ROOT / "data" / "clean" / "test_clean.csv")
    # Baseline AUC dari test set tanpa drift: validation dipakai untuk kalibrasi
    base_auc = mon.auc(cur[TARGET], cur["PD"])
    rng = np.random.default_rng(SEED)

    summary, drift, grades = [], [], []
    for month in range(1, MONTHS + 1):
        b = sample_month(cur, month, rng)
        psis = {c: mon.psi(ref[c], b[c]) for c in ["PD", *feats]}
        for name, value in psis.items():
            drift.append((month, name, value, mon.level(value, mon.PSI_LIMITS)))

        a = mon.auc(b[TARGET], b["PD"])
        z = mon.calibration_z(b["PD"], b[TARGET])
        s_psi = mon.level(max(psis.values()), mon.PSI_LIMITS)
        s_auc = mon.level(base_auc - a, mon.AUC_DROP_LIMITS)
        s_cal = mon.level(abs(z), mon.Z_LIMITS)
        summary.append({
            "month": month, "scenario": scenario(month), "n": len(b),
            "psi_score": psis["PD"], "psi_max": max(psis.values()),
            "psi_max_feature": max(psis, key=psis.get),
            "auc": a, "gini": 2 * a - 1, "auc_baseline": base_auc,
            "pd_mean": b["PD"].mean(), "default_rate": b[TARGET].mean(), "cal_z": z,
            "status_psi": s_psi, "status_auc": s_auc, "status_cal": s_cal,
            "status": mon.worst([s_psi, s_auc, s_cal]),
            "action": mon.recommend(s_psi, s_auc, s_cal),
        })
        for g, part in b.groupby("grade", observed=False):
            grades.append((month, g, len(part), part["PD"].mean(), part[TARGET].mean(),
                           mon.calibration_z(part["PD"], part[TARGET])))

    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(drift, columns=["month", "feature", "psi", "status"]).to_csv(OUT / "drift.csv", index=False)
    pd.DataFrame(grades, columns=["month", "grade", "n", "pd_mean", "default_rate", "cal_z"]).to_csv(
        OUT / "grades.csv", index=False)
    print(s[["month", "psi_max", "psi_max_feature", "auc", "pd_mean", "default_rate", "cal_z",
             "status_psi", "status_auc", "status_cal"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
