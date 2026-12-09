"""Fisher information matrix and Cramér-Rao lower bound (CRLB) for TCSPC FLIM.

All time parameters (tau, T, t0, sigma_irf) are in nanoseconds (ns).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .model import expected_counts, q_mixture, q_mono


def _get_param(params: Any, name: str, default: Any = None) -> Any:
    if isinstance(params, Mapping):
        return params.get(name, default)
    return getattr(params, name, default)


def _dq_dtau(
    tau: float,
    T: float,
    K: int,
    t0: float,
    sigma_irf: float,
    rel_step: float = 1e-5,
) -> np.ndarray:
    """Central finite-difference derivative dq/dtau with step h = rel_step * tau."""
    h = rel_step * tau
    q_plus = q_mono(tau + h, T=T, K=K, mu=t0, sigma=sigma_irf)
    q_minus = q_mono(tau - h, T=T, K=K, mu=t0, sigma=sigma_irf)
    return (q_plus - q_minus) / (2.0 * h)


def fisher_matrix(
    theta: tuple[float, ...] | np.ndarray,
    params: Any,
    N_bg: float | None = None,
    rel_step: float = 1e-5,
) -> np.ndarray:
    """Compute the Poisson Fisher information matrix for mono-exponential TCSPC decay.

    Supports two parameterizations:
    - Primary case: theta = (tau, N_sig) with fixed known N_bg.
    - Unknown background: theta = (tau, N_sig, N_bg).

    Args:
        theta: Parameter vector (tau, N_sig) or (tau, N_sig, N_bg), with tau in ns.
        params: Config or mapping providing T, K, t0, sigma_irf (and optionally N_bg).
        N_bg: Known background photon count (required if theta has length 2 and params
            does not specify N_bg; defaults to 0.0 if neither is given).
        rel_step: Relative step size for central finite difference of dq/dtau.

    Returns:
        Symmetric positive-definite Fisher information matrix of shape (p, p).
    """
    theta_arr = np.asarray(theta, dtype=np.float64)
    if theta_arr.shape[0] not in (2, 3):
        raise ValueError(f"theta must have length 2 or 3, got {theta_arr.shape[0]}")

    tau = float(theta_arr[0])
    N_sig = float(theta_arr[1])
    if theta_arr.shape[0] == 3:
        bg = float(theta_arr[2])
    elif N_bg is not None:
        bg = float(N_bg)
    else:
        bg = float(_get_param(params, "N_bg", 0.0))

    T = float(_get_param(params, "T"))
    K = int(_get_param(params, "K"))
    t0 = float(_get_param(params, "t0"))
    sigma_irf = float(_get_param(params, "sigma_irf"))

    q = q_mono(tau, T=T, K=K, mu=t0, sigma=sigma_irf)
    lam = expected_counts(q, N_sig=N_sig, N_bg=bg)

    dq = _dq_dtau(tau, T=T, K=K, t0=t0, sigma_irf=sigma_irf, rel_step=rel_step)
    dlam_dtau = N_sig * dq
    dlam_dN = q

    if theta_arr.shape[0] == 2:
        J = np.vstack([dlam_dtau, dlam_dN])  # (2, K)
    else:
        dlam_dbg = np.full(K, 1.0 / K, dtype=np.float64)
        J = np.vstack([dlam_dtau, dlam_dN, dlam_dbg])  # (3, K)

    # Guard against zero expected counts in empty bins (e.g., before IRF when sigma_irf ~ 0)
    mask = lam > 0.0
    J_m = J[:, mask]
    lam_m = lam[mask]
    return (J_m / lam_m) @ J_m.T


def crlb_tau(
    tau: float,
    N_sig: float,
    N_bg: float,
    params: Any,
    free_amplitude: bool = True,
    unknown_bg: bool = False,
    rel_step: float = 1e-5,
) -> float:
    """Compute the Cramér-Rao lower bound (standard deviation) for lifetime tau in ns.

    Args:
        tau: True fluorescence lifetime in ns.
        N_sig: Expected detected signal photons.
        N_bg: Expected background photons in the window.
        params: Config or mapping providing T, K, t0, sigma_irf.
        free_amplitude: If True, N_sig is an unknown nuisance parameter.
        unknown_bg: If True (requires free_amplitude=True), N_bg is also unknown.
        rel_step: Relative finite-difference step for dq/dtau.

    Returns:
        CRLB standard deviation for tau in ns.
    """
    if unknown_bg and not free_amplitude:
        raise ValueError("unknown_bg=True requires free_amplitude=True.")

    theta = (tau, N_sig, N_bg) if unknown_bg else (tau, N_sig)
    F = fisher_matrix(theta, params, N_bg=N_bg, rel_step=rel_step)

    if not free_amplitude:
        return float(1.0 / np.sqrt(F[0, 0]))

    cov = np.linalg.inv(F)
    return float(np.sqrt(cov[0, 0]))


def crlb_mixture_f(
    f: float,
    N_sig: float,
    N_bg: float,
    params: Any,
    tau_free: float | None = None,
    tau_bound: float | None = None,
) -> float:
    """Compute the CRLB standard deviation for bound-state photon fraction f.

    Parameter vector is theta = (f, N_sig) with known tau_free, tau_bound, and N_bg.

    Args:
        f: Bound-state photon fraction in [0, 1].
        N_sig: Expected detected signal photons.
        N_bg: Expected background photons in the window.
        params: Config or mapping providing T, K, t0, sigma_irf (and tau_free / tau_bound).
        tau_free: Free-state lifetime in ns (defaults to params.tau_free).
        tau_bound: Bound-state lifetime in ns (defaults to params.tau_bound_list[0]).

    Returns:
        CRLB standard deviation for f (dimensionless).
    """
    T = float(_get_param(params, "T"))
    K = int(_get_param(params, "K"))
    t0 = float(_get_param(params, "t0"))
    sigma_irf = float(_get_param(params, "sigma_irf"))

    if tau_free is None:
        tau_free = float(_get_param(params, "tau_free"))
    if tau_bound is None:
        tb_list = _get_param(params, "tau_bound_list", None)
        tau_bound = float(tb_list[0]) if tb_list is not None else float(_get_param(params, "tau_bound"))

    q_f = q_mono(tau_free, T=T, K=K, mu=t0, sigma=sigma_irf)
    q_b = q_mono(tau_bound, T=T, K=K, mu=t0, sigma=sigma_irf)
    q_mix = q_mixture(f, tau_free=tau_free, tau_bound=tau_bound, T=T, K=K, mu=t0, sigma=sigma_irf)
    lam = expected_counts(q_mix, N_sig=N_sig, N_bg=N_bg)

    dlam_df = N_sig * (q_b - q_f)
    dlam_dN = q_mix
    J = np.vstack([dlam_df, dlam_dN])

    mask = lam > 0.0
    F = (J[:, mask] / lam[mask]) @ J[:, mask].T
    cov = np.linalg.inv(F)
    return float(np.sqrt(cov[0, 0]))
