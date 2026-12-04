import numpy as np

from src import monitoring as mon


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 20000)
    assert mon.psi(a, a) < 1e-9
    assert mon.psi(a, rng.normal(1, 1, 20000)) > 0.25


def test_psi_mostly_zero_feature():
    ref = np.r_[np.zeros(950), np.ones(50)]
    assert mon.psi(ref, np.r_[np.zeros(700), np.ones(300)]) > 0.25


def test_calibration_and_status():
    p = np.full(1000, 0.1)
    assert abs(mon.calibration_z(p, np.r_[np.ones(100), np.zeros(900)])) < 1e-9
    assert mon.level(0.05, mon.PSI_LIMITS) == "Hijau"
    assert mon.level(0.30, mon.PSI_LIMITS) == "Merah"
    assert mon.worst(["Hijau", "Merah", "Kuning"]) == "Merah"
