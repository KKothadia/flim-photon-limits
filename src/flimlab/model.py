"""Forward TCSPC decay model with Gaussian IRF convolution.

All time parameters (tau, T, mu, sigma, x) are in nanoseconds (ns).
"""

from __future__ import annotations

import numpy as np
from scipy.special import log_ndtr, ndtr


def bin_edges(T: float, K: int) -> np.ndarray:
    """Return K + 1 uniformly spaced bin edges over [0, T] in ns.

    Args:
        T: Acquisition window length in ns.
        K: Number of histogram bins.

    Returns:
        1D array of shape (K + 1,) with bin edges in ns.
    """
    return np.linspace(0.0, float(T), int(K) + 1)


def emg_cdf(
    x: np.ndarray | float,
    tau: float,
    mu: float,
    sigma: float,
) -> np.ndarray:
    """Cumulative distribution function of an exponentially modified Gaussian (EMG).

    Computes F(x; tau) = Phi(u) - exp(a + log_ndtr(u - sigma / tau)),
    where u = (x - mu) / sigma and a = -(x - mu) / tau + sigma^2 / (2 * tau^2).

    Args:
        x: Evaluation points in ns.
        tau: Exponential decay lifetime in ns (must be > 0).
        mu: Gaussian IRF center / offset t0 in ns.
        sigma: Gaussian IRF standard deviation in ns (must be >= 0).

    Returns:
        Array of CDF values with the same shape as x.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if tau <= 0:
        raise ValueError(f"tau must be positive, got {tau}")
    if sigma < 0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")

    if sigma == 0.0:
        shifted = np.maximum(x_arr - mu, 0.0)
        return np.where(x_arr >= mu, 1.0 - np.exp(-shifted / tau), 0.0)

    u = (x_arr - mu) / sigma
    a = -(x_arr - mu) / tau + 0.5 * (sigma / tau) ** 2
    b = u - sigma / tau
    cdf = ndtr(u) - np.exp(a + log_ndtr(b))
    return np.clip(cdf, 0.0, 1.0)


def q_mono(
    tau: float,
    T: float,
    K: int,
    mu: float,
    sigma: float,
) -> np.ndarray:
    """Normalized bin probabilities for a mono-exponential decay convolved with a Gaussian IRF.

    Args:
        tau: Fluorescence lifetime in ns.
        T: Acquisition window length in ns.
        K: Number of time bins.
        mu: Gaussian IRF center t0 in ns.
        sigma: Gaussian IRF standard deviation in ns.

    Returns:
        1D array of shape (K,) summing to 1.0 over the window [0, T].
    """
    edges = bin_edges(T, K)
    cdf_vals = emg_cdf(edges, tau=tau, mu=mu, sigma=sigma)
    diffs = np.maximum(np.diff(cdf_vals), 0.0)
    total = float(cdf_vals[-1] - cdf_vals[0])
    if total <= 0.0:
        raise ValueError("EMG CDF difference over [0, T] is non-positive.")
    q = diffs / total
    # Renormalize to guard against tiny floating-point clipping drift.
    return q / np.sum(q)


def q_mixture(
    f: float,
    tau_free: float,
    tau_bound: float,
    T: float,
    K: int,
    mu: float,
    sigma: float,
) -> np.ndarray:
    """Normalized bin probabilities for a two-state (free + bound) lifetime mixture.

    Args:
        f: Fraction of detected signal photons originating from the bound state in [0, 1].
        tau_free: Free-state lifetime in ns.
        tau_bound: Bound-state lifetime in ns.
        T: Acquisition window length in ns.
        K: Number of time bins.
        mu: Gaussian IRF center t0 in ns.
        sigma: Gaussian IRF standard deviation in ns.

    Returns:
        1D array of shape (K,) summing to 1.0.
    """
    q_f = q_mono(tau_free, T=T, K=K, mu=mu, sigma=sigma)
    q_b = q_mono(tau_bound, T=T, K=K, mu=mu, sigma=sigma)
    return (1.0 - f) * q_f + f * q_b


def expected_counts(
    q: np.ndarray,
    N_sig: float,
    N_bg: float,
) -> np.ndarray:
    """Expected photon counts per bin: lambda_i = N_sig * q_i + N_bg / K.

    Args:
        q: Normalized signal bin probabilities of shape (K,).
        N_sig: Expected number of detected signal photons in the window.
        N_bg: Expected number of uniform background photons in the window.

    Returns:
        1D array of expected counts per bin, shape (K,).
    """
    q_arr = np.asarray(q, dtype=np.float64)
    K = q_arr.shape[0]
    return float(N_sig) * q_arr + float(N_bg) / K
