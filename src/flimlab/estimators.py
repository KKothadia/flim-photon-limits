"""Lifetime estimators for TCSPC histogram data.

All time parameters are in nanoseconds (ns).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.optimize import brentq, minimize

from .fisher import crlb_tau
from .model import bin_edges, expected_counts, q_mono

TAU_MIN_NS = 0.05
TAU_MAX_NS = 50.0
N_MIN = 0.1
N_MAX = 1e8


@dataclass(frozen=True)
class FitResult:
    """Result returned by all lifetime estimators.

    Attributes:
        tau_hat: Estimated lifetime in ns.
        N_hat: Estimated signal photon count.
        sigma_hat: Estimated 1-sigma uncertainty on tau_hat in ns (or NaN if unavailable).
        converged: True if the solver converged cleanly.
        hit_bound: True if the estimate hit a parameter bound.
        n_iter: Number of solver iterations / evaluations.
    """

    tau_hat: float
    N_hat: float
    sigma_hat: float
    converged: bool
    hit_bound: bool
    n_iter: int


def _get_param(params: Any, name: str) -> Any:
    if isinstance(params, Mapping):
        return params[name]
    return getattr(params, name)


def _extract_acq(params: Any) -> tuple[float, int, float, float]:
    return (
        float(_get_param(params, "T")),
        int(_get_param(params, "K")),
        float(_get_param(params, "t0")),
        float(_get_param(params, "sigma_irf")),
    )


def _bin_centers(T: float, K: int) -> np.ndarray:
    edges = bin_edges(T, K)
    return 0.5 * (edges[:-1] + edges[1:])


def est_mean_arrival(
    counts: np.ndarray,
    N_bg: float,
    params: Any,
) -> FitResult:
    """Estimate lifetime via model-calibrated mean photon arrival time.

    Solves m(tau) = observed_mean on [0.05, 50.0] ns using Brent's method,
    where m(tau) = (N_sig * sum(t_i * q_i(tau)) + N_bg * T / 2) / (N_sig + N_bg).

    Args:
        counts: Observed photon counts per bin, shape (K,).
        N_bg: Known expected background photon count in the window.
        params: Config or mapping providing T, K, t0, sigma_irf.

    Returns:
        FitResult with sigma_hat = np.nan.
    """
    x = np.asarray(counts, dtype=np.float64)
    T, K, t0, sigma_irf = _extract_acq(params)
    t_centers = _bin_centers(T, K)

    total_counts = float(np.sum(x))
    if total_counts <= 0.0:
        return FitResult(
            tau_hat=TAU_MIN_NS,
            N_hat=1.0,
            sigma_hat=float("nan"),
            converged=False,
            hit_bound=True,
            n_iter=0,
        )

    N_sig0 = max(total_counts - float(N_bg), 1.0)
    obs_mean = float(np.dot(t_centers, x) / total_counts)

    def model_mean(tau: float) -> float:
        q = q_mono(tau, T=T, K=K, mu=t0, sigma=sigma_irf)
        sig_mean = float(np.dot(t_centers, q))
        return (N_sig0 * sig_mean + float(N_bg) * 0.5 * T) / (N_sig0 + float(N_bg))

    m_low = model_mean(TAU_MIN_NS)
    m_high = model_mean(TAU_MAX_NS)

    if obs_mean <= m_low:
        return FitResult(
            tau_hat=TAU_MIN_NS,
            N_hat=N_sig0,
            sigma_hat=float("nan"),
            converged=True,
            hit_bound=True,
            n_iter=0,
        )
    if obs_mean >= m_high:
        return FitResult(
            tau_hat=TAU_MAX_NS,
            N_hat=N_sig0,
            sigma_hat=float("nan"),
            converged=True,
            hit_bound=True,
            n_iter=0,
        )

    tau_hat, r = brentq(
        lambda t: model_mean(t) - obs_mean,
        TAU_MIN_NS,
        TAU_MAX_NS,
        xtol=1e-5,
        rtol=1e-6,
        full_output=True,
    )
    return FitResult(
        tau_hat=float(tau_hat),
        N_hat=N_sig0,
        sigma_hat=float("nan"),
        converged=bool(r.converged),
        hit_bound=False,
        n_iter=int(r.iterations),
    )


def _poisson_nll(x: np.ndarray, lam: np.ndarray) -> float:
    """Poisson negative log-likelihood up to an additive constant: sum(lam - x*log(lam))."""
    lam_safe = np.maximum(lam, 1e-300)
    pos = x > 0
    return float(np.sum(lam_safe) - np.dot(x[pos], np.log(lam_safe[pos])))


def _check_hit_bound(tau_hat: float, N_hat: float) -> bool:
    return (
        tau_hat <= TAU_MIN_NS * (1.0 + 1e-4)
        or tau_hat >= TAU_MAX_NS * (1.0 - 1e-4)
        or N_hat <= N_MIN * (1.0 + 1e-4)
        or N_hat >= N_MAX * (1.0 - 1e-4)
    )


def fit_mle_poisson(
    counts: np.ndarray,
    N_bg: float,
    params: Any,
    unknown_bg: bool = False,
) -> FitResult:
    """Fit mono-exponential TCSPC decay by Poisson maximum likelihood (L-BFGS-B).

    Optimizes over (log tau, log N_sig) when unknown_bg=False, or
    (log tau, log N_sig, log N_bg) when unknown_bg=True.
    Initializes from est_mean_arrival and falls back to a coarse tau grid in [0.3, 12] ns
    if the initial optimization does not converge.

    Args:
        counts: Observed photon counts per bin, shape (K,).
        N_bg: Known background photon count (ignored as fixed if unknown_bg=True,
            used only for initialization).
        params: Config or mapping providing T, K, t0, sigma_irf.
        unknown_bg: If True, jointly fit N_bg alongside (tau, N_sig).

    Returns:
        FitResult with Wald sigma_hat from the Fisher information matrix.
    """
    x = np.asarray(counts, dtype=np.float64)
    T, K, t0, sigma_irf = _extract_acq(params)

    init = est_mean_arrival(x, N_bg=N_bg if not unknown_bg else 0.0, params=params)
    tau0 = float(np.clip(init.tau_hat, 0.2, 20.0))
    N0 = float(np.clip(init.N_hat, 1.0, N_MAX * 0.5))

    if not unknown_bg:
        bounds = [(np.log(TAU_MIN_NS), np.log(TAU_MAX_NS)), (np.log(N_MIN), np.log(N_MAX))]

        def obj(u: np.ndarray) -> float:
            tau = float(np.exp(u[0]))
            N_sig = float(np.exp(u[1]))
            q = q_mono(tau, T=T, K=K, mu=t0, sigma=sigma_irf)
            lam = expected_counts(q, N_sig=N_sig, N_bg=N_bg)
            return _poisson_nll(x, lam)

        res = minimize(obj, x0=np.array([np.log(tau0), np.log(N0)]), method="L-BFGS-B", bounds=bounds)
        total_iter = int(res.nit)

        if not res.success:
            best_res = res
            for tau_grid in np.linspace(0.3, 12.0, 12):
                cand = minimize(
                    obj,
                    x0=np.array([np.log(tau_grid), np.log(N0)]),
                    method="L-BFGS-B",
                    bounds=bounds,
                )
                total_iter += int(cand.nit)
                if cand.success and (not best_res.success or cand.fun < best_res.fun):
                    best_res = cand
            res = best_res

        tau_hat = float(np.exp(res.x[0]))
        N_hat = float(np.exp(res.x[1]))
        bg_eval = float(N_bg)
    else:
        bg0 = max(float(N_bg), 1.0)
        bounds = [
            (np.log(TAU_MIN_NS), np.log(TAU_MAX_NS)),
            (np.log(N_MIN), np.log(N_MAX)),
            (np.log(1e-3), np.log(N_MAX)),
        ]

        def obj_unk(u: np.ndarray) -> float:
            tau = float(np.exp(u[0]))
            N_sig = float(np.exp(u[1]))
            bg = float(np.exp(u[2]))
            q = q_mono(tau, T=T, K=K, mu=t0, sigma=sigma_irf)
            lam = expected_counts(q, N_sig=N_sig, N_bg=bg)
            return _poisson_nll(x, lam)

        res = minimize(
            obj_unk,
            x0=np.array([np.log(tau0), np.log(N0), np.log(bg0)]),
            method="L-BFGS-B",
            bounds=bounds,
        )
        total_iter = int(res.nit)

        if not res.success:
            best_res = res
            for tau_grid in np.linspace(0.3, 12.0, 12):
                cand = minimize(
                    obj_unk,
                    x0=np.array([np.log(tau_grid), np.log(N0), np.log(bg0)]),
                    method="L-BFGS-B",
                    bounds=bounds,
                )
                total_iter += int(cand.nit)
                if cand.success and (not best_res.success or cand.fun < best_res.fun):
                    best_res = cand
            res = best_res

        tau_hat = float(np.exp(res.x[0]))
        N_hat = float(np.exp(res.x[1]))
        bg_eval = float(np.exp(res.x[2]))

    hit_bound = _check_hit_bound(tau_hat, N_hat)
    try:
        sigma_hat = crlb_tau(
            tau=tau_hat,
            N_sig=N_hat,
            N_bg=bg_eval,
            params=params,
            free_amplitude=True,
            unknown_bg=unknown_bg,
        )
    except np.linalg.LinAlgError:
        sigma_hat = float("nan")

    return FitResult(
        tau_hat=tau_hat,
        N_hat=N_hat,
        sigma_hat=sigma_hat,
        converged=bool(res.success),
        hit_bound=hit_bound,
        n_iter=total_iter,
    )


def _fit_ls_core(
    counts: np.ndarray,
    N_bg: float,
    params: Any,
    weights: np.ndarray | None,
) -> FitResult:
    x = np.asarray(counts, dtype=np.float64)
    T, K, t0, sigma_irf = _extract_acq(params)

    init = est_mean_arrival(x, N_bg=N_bg, params=params)
    tau0 = float(np.clip(init.tau_hat, 0.2, 20.0))
    N0 = float(np.clip(init.N_hat, 1.0, N_MAX * 0.5))
    bounds = [(np.log(TAU_MIN_NS), np.log(TAU_MAX_NS)), (np.log(N_MIN), np.log(N_MAX))]

    def obj(u: np.ndarray) -> float:
        tau = float(np.exp(u[0]))
        N_sig = float(np.exp(u[1]))
        q = q_mono(tau, T=T, K=K, mu=t0, sigma=sigma_irf)
        lam = expected_counts(q, N_sig=N_sig, N_bg=N_bg)
        resid = lam - x
        if weights is None:
            return float(np.dot(resid, resid))
        return float(np.sum(weights * resid * resid))

    res = minimize(obj, x0=np.array([np.log(tau0), np.log(N0)]), method="L-BFGS-B", bounds=bounds)
    total_iter = int(res.nit)

    if not res.success:
        best_res = res
        for tau_grid in np.linspace(0.3, 12.0, 12):
            cand = minimize(
                obj,
                x0=np.array([np.log(tau_grid), np.log(N0)]),
                method="L-BFGS-B",
                bounds=bounds,
            )
            total_iter += int(cand.nit)
            if cand.success and (not best_res.success or cand.fun < best_res.fun):
                best_res = cand
        res = best_res

    tau_hat = float(np.exp(res.x[0]))
    N_hat = float(np.exp(res.x[1]))
    return FitResult(
        tau_hat=tau_hat,
        N_hat=N_hat,
        sigma_hat=float("nan"),
        converged=bool(res.success),
        hit_bound=_check_hit_bound(tau_hat, N_hat),
        n_iter=total_iter,
    )


def fit_ls(counts: np.ndarray, N_bg: float, params: Any) -> FitResult:
    """Fit mono-exponential TCSPC decay by unweighted least squares."""
    return _fit_ls_core(counts, N_bg=N_bg, params=params, weights=None)


def fit_ls_neyman(counts: np.ndarray, N_bg: float, params: Any) -> FitResult:
    """Fit mono-exponential TCSPC decay by Neyman weighted least squares: w_i = 1 / max(x_i, 1)."""
    x = np.asarray(counts, dtype=np.float64)
    weights = 1.0 / np.maximum(x, 1.0)
    return _fit_ls_core(x, N_bg=N_bg, params=params, weights=weights)
