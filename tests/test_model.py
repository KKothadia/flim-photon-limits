"""Tests for flimlab.model forward decay model."""

import numpy as np
import pytest

from flimlab.model import bin_edges, emg_cdf, expected_counts, q_mixture, q_mono


def test_q_mono_normalization_and_nonnegativity() -> None:
    for tau in (0.5, 3.5, 4.0, 10.0):
        q = q_mono(tau=tau, T=25.0, K=256, mu=1.0, sigma=0.10)
        assert q.shape == (256,)
        assert np.all(q >= 0.0)
        assert np.isclose(np.sum(q), 1.0, atol=1e-12)


@pytest.mark.parametrize("tau", [1.5, 3.5, 4.0])
@pytest.mark.parametrize("sigma", [0.05, 0.20])
def test_q_mono_matches_bruteforce_numerical_convolution(tau: float, sigma: float) -> None:
    T = 25.0
    K = 64
    mu = 2.0
    q_analytic = q_mono(tau=tau, T=T, K=K, mu=mu, sigma=sigma)

    # Fine time grid aligned with bin edges for brute-force FFT convolution.
    n_sub = 2000
    bin_w = T / K
    dt = bin_w / n_sub
    t_grid = np.linspace(0.0, T, K * n_sub + 1)

    # Exponential decay kernel on [0, T + 8*sigma] with 0.5 endpoint weight at t=0.
    n_irf = int(np.ceil(8.0 * sigma / dt))
    s_irf = np.arange(-n_irf, n_irf + 1) * dt
    irf = np.exp(-0.5 * (s_irf / sigma) ** 2) / (np.sqrt(2.0 * np.pi) * sigma)
    irf /= np.sum(irf) * dt

    t_exp = np.arange(0, K * n_sub + 1 + n_irf) * dt
    exp_pdf = np.exp(-t_exp / tau) / tau
    exp_pdf[0] *= 0.5  # trapezoidal weight at step discontinuity t = 0

    from scipy.signal import fftconvolve

    # Convolve exp_pdf(t >= 0) with IRF centered at s = 0, then align t = mu.
    conv_full = fftconvolve(exp_pdf, irf, mode="full") * dt
    # Index in conv_full corresponding to t_exp = 0, s_irf = 0 is n_irf.
    # We want t_grid - mu = t_exp + s_irf, so shift by -mu in steps.
    mu_steps = int(round(mu / dt))
    assert np.isclose(mu_steps * dt, mu, atol=1e-9)
    idx = np.arange(len(t_grid)) - mu_steps + n_irf
    valid = (idx >= 0) & (idx < len(conv_full))
    density = np.where(valid, conv_full[np.clip(idx, 0, len(conv_full) - 1)], 0.0)

    q_num = np.empty(K, dtype=np.float64)
    for i in range(K):
        sl = slice(i * n_sub, (i + 1) * n_sub + 1)
        q_num[i] = np.trapezoid(density[sl], t_grid[sl])
    q_num /= np.sum(q_num)

    significant = q_analytic > 1e-6
    rel_err = np.abs(q_analytic[significant] - q_num[significant]) / q_analytic[significant]
    assert np.max(rel_err) < 1e-4


def test_small_sigma_recovers_ideal_truncated_exponential() -> None:
    T = 25.0
    K = 256
    tau = 4.0
    mu = 1.0
    edges = bin_edges(T, K)

    # Ideal truncated exponential starting at t = mu
    shifted = np.maximum(edges - mu, 0.0)
    ideal_cdf = np.where(edges >= mu, 1.0 - np.exp(-shifted / tau), 0.0)
    q_ideal = np.diff(ideal_cdf) / (ideal_cdf[-1] - ideal_cdf[0])

    q_small = q_mono(tau=tau, T=T, K=K, mu=mu, sigma=1e-6)
    assert np.allclose(q_small, q_ideal, atol=1e-5)

    q_zero = q_mono(tau=tau, T=T, K=K, mu=mu, sigma=0.0)
    assert np.allclose(q_zero, q_ideal, atol=1e-12)


def test_q_mixture_endpoints() -> None:
    T, K, mu, sigma = 25.0, 256, 1.0, 0.10
    q_f = q_mono(4.0, T, K, mu, sigma)
    q_b = q_mono(3.5, T, K, mu, sigma)

    assert np.allclose(q_mixture(0.0, 4.0, 3.5, T, K, mu, sigma), q_f, atol=1e-12)
    assert np.allclose(q_mixture(1.0, 4.0, 3.5, T, K, mu, sigma), q_b, atol=1e-12)
    q_half = q_mixture(0.5, 4.0, 3.5, T, K, mu, sigma)
    assert np.isclose(np.sum(q_half), 1.0, atol=1e-12)


def test_expected_counts() -> None:
    q = q_mono(4.0, 25.0, 256, 1.0, 0.10)
    lam = expected_counts(q, N_sig=1000.0, N_bg=20.0)
    assert lam.shape == (256,)
    assert np.isclose(np.sum(lam), 1020.0, atol=1e-9)
