"""Tests for flimlab.fisher Fisher information and CRLB."""

import numpy as np

from flimlab.config import load_config
from flimlab.fisher import crlb_mixture_f, crlb_tau, fisher_matrix


def test_ideal_limit_crlb_matches_tau_over_sqrt_n() -> None:
    """In the ideal limit (sigma_irf -> 0, rho = 0, T = 20*tau, K >= 2048), CRLB -> tau / sqrt(N)."""
    tau = 4.0
    N_sig = 1000.0
    params = {
        "T": 20.0 * tau,
        "K": 4096,
        "t0": 0.0,
        "sigma_irf": 1e-6,
    }
    sigma_crlb = crlb_tau(tau=tau, N_sig=N_sig, N_bg=0.0, params=params, free_amplitude=True)
    ideal = tau / np.sqrt(N_sig)
    rel_diff = abs(sigma_crlb - ideal) / ideal
    assert rel_diff < 0.02


def test_crlb_scales_inverse_sqrt_n_when_no_background() -> None:
    cfg = load_config()
    N_vals = np.array([100.0, 300.0, 1000.0, 3000.0, 10000.0])
    crlbs = np.array([crlb_tau(4.0, n, 0.0, cfg, free_amplitude=True) for n in N_vals])
    slope, _ = np.polyfit(np.log(N_vals), np.log(crlbs), 1)
    assert np.isclose(slope, -0.5, atol=0.01)


def test_crlb_increases_with_rho_and_sigma_irf() -> None:
    cfg = load_config()
    N_sig = 1000.0

    # Monotonic increase with background ratio rho
    rhos = [0.0, 0.02, 0.10, 0.50]
    crlb_rho = [crlb_tau(4.0, N_sig, rho * N_sig, cfg) for rho in rhos]
    assert all(crlb_rho[i] < crlb_rho[i + 1] for i in range(len(crlb_rho) - 1))

    # Monotonic increase with IRF width sigma_irf
    sigmas = [0.05, 0.10, 0.25, 0.50]
    crlb_sig = []
    for s in sigmas:
        p = {"T": cfg.T, "K": cfg.K, "t0": cfg.t0, "sigma_irf": s}
        crlb_sig.append(crlb_tau(4.0, N_sig, cfg.rho * N_sig, p))
    assert all(crlb_sig[i] < crlb_sig[i + 1] for i in range(len(crlb_sig) - 1))


def test_fisher_matrix_symmetric_positive_definite_and_step_stable() -> None:
    cfg = load_config()
    N_sig = 1000.0
    N_bg = cfg.rho * N_sig

    F_2 = fisher_matrix((4.0, N_sig), cfg, N_bg=N_bg, rel_step=1e-5)
    assert F_2.shape == (2, 2)
    assert np.allclose(F_2, F_2.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(F_2) > 0.0)

    F_3 = fisher_matrix((4.0, N_sig, N_bg), cfg, rel_step=1e-5)
    assert F_3.shape == (3, 3)
    assert np.allclose(F_3, F_3.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(F_3) > 0.0)

    # Step-size stability check: 1e-5 vs 1e-6
    c1 = crlb_tau(4.0, N_sig, N_bg, cfg, rel_step=1e-5)
    c2 = crlb_tau(4.0, N_sig, N_bg, cfg, rel_step=1e-6)
    assert np.isclose(c1, c2, rtol=1e-7)

    # Unknown background cannot have smaller CRLB than known background
    c_unk = crlb_tau(4.0, N_sig, N_bg, cfg, unknown_bg=True)
    assert c_unk > c1


def test_crlb_mixture_f_reasonable() -> None:
    cfg = load_config()
    sf = crlb_mixture_f(0.5, N_sig=1000.0, N_bg=20.0, params=cfg, tau_free=4.0, tau_bound=3.5)
    assert 0.0 < sf < 1.0
