"""Poisson TCSPC decay simulation utilities.

All time parameters are in nanoseconds (ns).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .model import expected_counts, q_mixture, q_mono


def _get_param(params: Any, name: str) -> Any:
    if isinstance(params, Mapping):
        return params[name]
    return getattr(params, name)


def sample_decay(
    tau: float,
    N_sig: float,
    rho: float,
    params: Any,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate a mono-exponential TCSPC histogram with Poisson photon counts.

    Args:
        tau: True fluorescence lifetime in ns.
        N_sig: Expected number of detected signal photons in the window.
        rho: Background-to-signal ratio N_bg / N_sig.
        params: Config or mapping providing T, K, t0, sigma_irf.
        rng: NumPy random Generator.

    Returns:
        1D integer array of shape (K,) with simulated Poisson bin counts.
    """
    T = float(_get_param(params, "T"))
    K = int(_get_param(params, "K"))
    t0 = float(_get_param(params, "t0"))
    sigma_irf = float(_get_param(params, "sigma_irf"))

    N_bg = float(rho) * float(N_sig)
    q = q_mono(tau=tau, T=T, K=K, mu=t0, sigma=sigma_irf)
    lam = expected_counts(q, N_sig=N_sig, N_bg=N_bg)
    return rng.poisson(lam)


def sample_mixture(
    f: float,
    tau_free: float,
    tau_bound: float,
    N_sig: float,
    rho: float,
    params: Any,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate a two-state (free + bound) TCSPC histogram with Poisson counts.

    Args:
        f: Fraction of detected signal photons from the bound state in [0, 1].
        tau_free: Free-state lifetime in ns.
        tau_bound: Bound-state lifetime in ns.
        N_sig: Expected number of detected signal photons in the window.
        rho: Background-to-signal ratio N_bg / N_sig.
        params: Config or mapping providing T, K, t0, sigma_irf.
        rng: NumPy random Generator.

    Returns:
        1D integer array of shape (K,) with simulated Poisson bin counts.
    """
    T = float(_get_param(params, "T"))
    K = int(_get_param(params, "K"))
    t0 = float(_get_param(params, "t0"))
    sigma_irf = float(_get_param(params, "sigma_irf"))

    N_bg = float(rho) * float(N_sig)
    q = q_mixture(
        f=f,
        tau_free=tau_free,
        tau_bound=tau_bound,
        T=T,
        K=K,
        mu=t0,
        sigma=sigma_irf,
    )
    lam = expected_counts(q, N_sig=N_sig, N_bg=N_bg)
    return rng.poisson(lam)
