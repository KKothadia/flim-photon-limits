"""Batched PyTorch Fisher-scoring MLE fitter for TCSPC FLIM (Stage 9, engineering).

All time parameters are in nanoseconds (ns).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from .model import bin_edges


def _emg_cdf_torch(
    x: torch.Tensor,
    tau: torch.Tensor,
    mu: float,
    sigma: float,
) -> torch.Tensor:
    """Vectorized EMG CDF in PyTorch.

    x: shape (1, K + 1)
    tau: shape (B, 1)
    Returns shape (B, K + 1).
    """
    if sigma == 0.0:
        shifted = torch.clamp(x - mu, min=0.0)
        return torch.where(x >= mu, 1.0 - torch.exp(-shifted / tau), torch.zeros_like(shifted))

    u = (x - mu) / sigma
    a = -(x - mu) / tau + 0.5 * (sigma / tau) ** 2
    b = u - sigma / tau
    cdf = torch.special.ndtr(u) - torch.exp(a + torch.special.log_ndtr(b))
    return torch.clamp(cdf, 0.0, 1.0)


def _q_mono_torch(
    tau: torch.Tensor,
    edges: torch.Tensor,
    mu: float,
    sigma: float,
) -> torch.Tensor:
    """Compute normalized bin probabilities of shape (B, K) for tau of shape (B, 1)."""
    cdf = _emg_cdf_torch(edges.unsqueeze(0), tau, mu=mu, sigma=sigma)
    diffs = torch.clamp(cdf[:, 1:] - cdf[:, :-1], min=0.0)
    total = torch.clamp(cdf[:, -1:] - cdf[:, :1], min=1e-30)
    q = diffs / total
    return q / torch.clamp(q.sum(dim=-1, keepdim=True), min=1e-30)


def fit_mle_batched_torch(
    counts: np.ndarray,
    N_bg: float | np.ndarray,
    params: Any,
    n_iter: int = 20,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched Fisher-scoring Poisson MLE in PyTorch for theta = (tau, N_sig).

    Args:
        counts: Array of shape (B, K) with photon counts per bin.
        N_bg: Scalar or array of shape (B,) with known background counts.
        params: Config or mapping providing T, K, t0, sigma_irf.
        n_iter: Number of damped Fisher-scoring iterations.
        device: 'cpu', 'cuda', or None (auto-select).

    Returns:
        (tau_hat, N_hat, sigma_hat) as 1D numpy arrays of shape (B,).
    """
    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    T = float(params.T if hasattr(params, "T") else params["T"])
    K = int(params.K if hasattr(params, "K") else params["K"])
    t0 = float(params.t0 if hasattr(params, "t0") else params["t0"])
    sigma_irf = float(params.sigma_irf if hasattr(params, "sigma_irf") else params["sigma_irf"])

    x = torch.as_tensor(counts, dtype=torch.float64, device=dev)
    B = x.shape[0]
    bg = torch.as_tensor(N_bg, dtype=torch.float64, device=dev)
    if bg.ndim == 0:
        bg = bg.expand(B)
    bg_bin = (bg / K).unsqueeze(1)  # (B, 1)

    edges = torch.as_tensor(bin_edges(T, K), dtype=torch.float64, device=dev)

    # Coarse grid initialization over 24 candidate lifetimes in [0.3, 12.0] ns
    N_hat = torch.clamp(x.sum(dim=1) - bg, min=1.0).unsqueeze(1)  # (B, 1)
    tau_grid = torch.linspace(0.3, 12.0, 24, dtype=torch.float64, device=dev).unsqueeze(1)
    q_grid = _q_mono_torch(tau_grid, edges, mu=t0, sigma=sigma_irf)  # (24, K)

    # Evaluate NLL on coarse grid in chunks to bound memory
    lam_grid = torch.clamp(N_hat.unsqueeze(1) * q_grid.unsqueeze(0) + bg_bin.unsqueeze(1), min=1e-300)
    nll_grid = lam_grid.sum(dim=2) - (x.unsqueeze(1) * torch.log(lam_grid)).sum(dim=2)  # (B, 24)
    best_idx = torch.argmin(nll_grid, dim=1)
    tau = tau_grid[best_idx]  # (B, 1)

    # Damped Fisher scoring in (tau, N_sig)
    for _ in range(n_iter):
        q = _q_mono_torch(tau, edges, mu=t0, sigma=sigma_irf)
        h = 1e-4 * tau
        dq = (_q_mono_torch(tau + h, edges, mu=t0, sigma=sigma_irf) - _q_mono_torch(tau - h, edges, mu=t0, sigma=sigma_irf)) / (2.0 * h)

        lam = torch.clamp(N_hat * q + bg_bin, min=1e-300)
        inv_lam = 1.0 / lam
        resid_w = (x - lam) * inv_lam

        d_tau = N_hat * dq
        d_N = q

        g0 = (resid_w * d_tau).sum(dim=1)
        g1 = (resid_w * d_N).sum(dim=1)

        I00 = (d_tau * d_tau * inv_lam).sum(dim=1)
        I01 = (d_tau * d_N * inv_lam).sum(dim=1)
        I11 = (d_N * d_N * inv_lam).sum(dim=1)

        det = torch.clamp(I00 * I11 - I01 * I01, min=1e-30)
        step_tau = (I11 * g0 - I01 * g1) / det
        step_N = (-I01 * g0 + I00 * g1) / det

        # Damping: limit relative step per iteration to +/- 40%
        step_tau = torch.clamp(step_tau, -0.4 * tau.squeeze(1), 0.4 * tau.squeeze(1))
        step_N = torch.clamp(step_N, -0.4 * N_hat.squeeze(1), 0.4 * N_hat.squeeze(1))

        tau = torch.clamp(tau + step_tau.unsqueeze(1), min=0.05, max=50.0)
        N_hat = torch.clamp(N_hat + step_N.unsqueeze(1), min=0.1, max=1e8)

    # Final Wald sigma_hat from Fisher information
    q = _q_mono_torch(tau, edges, mu=t0, sigma=sigma_irf)
    h = 1e-5 * tau
    dq = (_q_mono_torch(tau + h, edges, mu=t0, sigma=sigma_irf) - _q_mono_torch(tau - h, edges, mu=t0, sigma=sigma_irf)) / (2.0 * h)
    lam = torch.clamp(N_hat * q + bg_bin, min=1e-300)
    inv_lam = 1.0 / lam
    d_tau = N_hat * dq
    I00 = (d_tau * d_tau * inv_lam).sum(dim=1)
    I01 = (d_tau * q * inv_lam).sum(dim=1)
    I11 = (q * q * inv_lam).sum(dim=1)
    det = torch.clamp(I00 * I11 - I01 * I01, min=1e-30)
    sigma_hat = torch.sqrt(torch.clamp(I11 / det, min=0.0))

    return (
        tau.squeeze(1).cpu().numpy(),
        N_hat.squeeze(1).cpu().numpy(),
        sigma_hat.cpu().numpy(),
    )


def benchmark_batched_vs_scipy(
    cfg: Any,
    n_pixels_list: tuple[int, ...] = (4096, 65536),
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Benchmark PyTorch batched fitting vs SciPy loop on synthetic decays."""
    from .estimators import fit_mle_poisson
    from .simulate import sample_decay

    rng = np.random.default_rng(np.random.SeedSequence(seed))
    results: list[dict[str, Any]] = []

    for n_pix in n_pixels_list:
        N_sig = 300.0
        N_bg = cfg.rho * N_sig
        # Generate n_pix decays quickly
        q = _q_mono_torch(
            torch.tensor([[cfg.tau_free]], dtype=torch.float64),
            torch.as_tensor(bin_edges(cfg.T, cfg.K), dtype=torch.float64),
            mu=cfg.t0,
            sigma=cfg.sigma_irf,
        ).numpy()[0]
        lam = N_sig * q + N_bg / cfg.K
        counts = rng.poisson(lam, size=(n_pix, cfg.K))

        t0_cpu = time.perf_counter()
        _ = fit_mle_batched_torch(counts, N_bg=N_bg, params=cfg, device="cpu")
        t_torch_cpu = time.perf_counter() - t0_cpu

        t_torch_gpu = float("nan")
        if torch.cuda.is_available():
            _ = fit_mle_batched_torch(counts[:64], N_bg=N_bg, params=cfg, device="cuda")
            torch.cuda.synchronize()
            t0_gpu = time.perf_counter()
            _ = fit_mle_batched_torch(counts, N_bg=N_bg, params=cfg, device="cuda")
            torch.cuda.synchronize()
            t_torch_gpu = time.perf_counter() - t0_gpu

        # Time SciPy on 256 decays and extrapolate to n_pix (and run full 4096 if n_pix == 4096)
        n_scipy = n_pix if n_pix <= 4096 else 512
        t0_sp = time.perf_counter()
        for i in range(n_scipy):
            _ = fit_mle_poisson(counts[i], N_bg=N_bg, params=cfg)
        t_sp_elapsed = time.perf_counter() - t0_sp
        t_scipy_est = t_sp_elapsed * (n_pix / n_scipy)

        results.append(
            {
                "n_pixels": int(n_pix),
                "torch_cpu_s": float(t_torch_cpu),
                "torch_gpu_s": float(t_torch_gpu),
                "scipy_seq_s": float(t_scipy_est),
                "scipy_measured_n": int(n_scipy),
                "speedup_cpu_vs_scipy": float(t_scipy_est / t_torch_cpu),
            }
        )
    return results
