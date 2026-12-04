"""Metrik pemantauan portofolio: drift (PSI), ranking (AUC), kalibrasi."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Batas status. PSI 0,10 / 0,25 adalah aturan praktis industri;
# batas lain adalah asumsi proyek ini dan perlu disepakati pemilik model.
PSI_LIMITS = (0.10, 0.25)
AUC_DROP_LIMITS = (0.02, 0.05)
Z_LIMITS = (2.0, 3.0)
ORDER = ["Hijau", "Kuning", "Merah"]


def psi_bins(reference, n=10):
    """Batas bin dari kuantil data referensi (nilai kembar digabung)."""
    values = np.asarray(reference, dtype=float)
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n + 1)[1:-1]))
    # Fitur yang hampir selalu sama (misal jumlah telat = 0): pisahkan nilai di atasnya
    if len(edges) == 1 and edges[0] == values.min():
        above = values[values > edges[0]]
        if len(above):
            edges = np.array([edges[0], above.min()])
    return np.concatenate([[-np.inf], edges, [np.inf]])


def psi(reference, current, edges=None):
    """Population Stability Index antara dua sebaran."""
    edges = psi_bins(reference) if edges is None else edges
    r = np.histogram(reference, edges)[0] / len(reference)
    c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def calibration_z(pd_pred, actual):
    """Jarak default aktual dari prediksi, dalam satuan simpangan baku."""
    p = np.asarray(pd_pred, dtype=float)
    sd = np.sqrt(np.sum(p * (1 - p)))
    return float((np.sum(actual) - p.sum()) / sd) if sd > 0 else 0.0


def level(value, limits):
    amber, red = limits
    return ORDER[2] if value >= red else ORDER[1] if value >= amber else ORDER[0]


def worst(levels):
    return max(levels, key=ORDER.index)


def auc(actual, pd_pred):
    return float(roc_auc_score(actual, pd_pred))


def recommend(psi_status, auc_status, cal_status):
    if auc_status == "Merah":
        return "Latih ulang model: kemampuan membedakan risiko turun."
    if cal_status == "Merah":
        return "Kalibrasi ulang PD: default aktual jauh dari prediksi."
    if psi_status == "Merah":
        return "Selidiki perubahan populasi pemohon."
    if "Kuning" in (psi_status, auc_status, cal_status):
        return "Pantau lebih ketat bulan depan."
    return "Tidak perlu tindakan."
