"""Synthetic FLIM image generation, spatial pooling methods, and metrics (Stage 8).

All time parameters are in nanoseconds (ns).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.ndimage import uniform_filter

from .config import Config
from .estimators import fit_mle_poisson
from .model import expected_counts, q_mono


@dataclass(frozen=True)
class SyntheticImage:
    """Container for a synthetic 64x64 TCSPC FLIM image."""

    tau_true: np.ndarray       # shape (H, W), ns
    n_sig_map: np.ndarray      # shape (H, W), expected signal photons per pixel
    n_bg_map: np.ndarray       # shape (H, W), expected background photons per pixel
    counts: np.ndarray         # shape (H, W, K), Poisson photon counts
    regions: np.ndarray        # shape (H, W), string labels: flat, edge_band, gradient, hotspot


def generate_synthetic_image(
    mean_photons: float,
    cfg: Config,
    rng: np.random.Generator,
    size: int = 64,
) -> SyntheticImage:
    """Generate a 64x64 synthetic TCSPC FLIM image with known ground truth.

    Structure:
    - Background: tau = 4.0 ns.
    - Central disc (radius 18 px): tau = 3.5 ns (sharp edge).
    - Horizontal strip (rows 4..9, cols 8..55): smooth gradient 4.0 -> 3.5 ns.
    - Small 4x4 hotspot (rows 54..57, cols 10..13): tau = 3.0 ns.
    - Brightness map: smooth modulation between 0.3x and 1.7x mean_photons.
    """
    H = W = size
    yy, xx = np.mgrid[0:H, 0:W]

    tau_true = np.full((H, W), cfg.tau_free, dtype=np.float64)
    regions = np.full((H, W), "flat", dtype=object)

    # Central disc (radius 18 px)
    cy, cx = H / 2.0, W / 2.0
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    disc_mask = dist <= 18.0
    tau_true[disc_mask] = 3.5

    # Edge band within 2 px of disc boundary
    edge_mask = np.abs(dist - 18.0) <= 2.0
    regions[edge_mask] = "edge_band"

    # Horizontal strip with smooth gradient 4.0 -> 3.5 ns
    grad_rows = (yy >= 4) & (yy < 10) & (xx >= 8) & (xx < 56)
    grad_vals = 4.0 - 0.5 * ((xx - 8) / 47.0)
    tau_true[grad_rows] = grad_vals[grad_rows]
    regions[grad_rows] = "gradient"

    # 4x4 hotspot with tau = 3.0 ns
    hotspot_mask = (yy >= 54) & (yy < 58) & (xx >= 10) & (xx < 14)
    tau_true[hotspot_mask] = 3.0
    regions[hotspot_mask] = "hotspot"

    # Smooth brightness modulation between 0.3x and 1.7x
    mod = 1.0 + 0.7 * np.sin(2.0 * np.pi * xx / W) * np.cos(2.0 * np.pi * yy / H)
    n_sig_map = float(mean_photons) * mod
    n_bg_map = cfg.rho * n_sig_map

    # Sample Poisson counts pixel-by-pixel (vectorized over unique tau values where possible)
    counts = np.zeros((H, W, cfg.K), dtype=np.int64)
    unique_taus, inv = np.unique(tau_true, return_inverse=True)
    q_table = np.array([q_mono(float(t), T=cfg.T, K=cfg.K, mu=cfg.t0, sigma=cfg.sigma_irf) for t in unique_taus])
    q_img = q_table[inv].reshape(H, W, cfg.K)
    lam = n_sig_map[:, :, None] * q_img + (n_bg_map[:, :, None] / cfg.K)
    counts = rng.poisson(lam)

    return SyntheticImage(
        tau_true=tau_true,
        n_sig_map=n_sig_map,
        n_bg_map=n_bg_map,
        counts=counts,
        regions=regions,
    )


def _box_sum_counts(counts: np.ndarray, n_bg_map: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum counts and background over a w x w neighbourhood (using reflect/nearest or valid-count scaling)."""
    if w == 1:
        return counts.astype(np.float64), n_bg_map.astype(np.float64)
    # Use constant=0 mode? Better: reflect or nearest? Using nearest/constant=0 with exact pixel count
    # uniform_filter with mode='nearest' averages over w*w; multiply by w*w for box sum.
    # To avoid boundary artifacts while keeping exact Poisson statistics, sum with zero-padding:
    H, W, K = counts.shape
    pad = w // 2
    c_pad = np.pad(counts.astype(np.float64), ((pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=0.0)
    b_pad = np.pad(n_bg_map.astype(np.float64), ((pad, pad), (pad, pad)), mode="constant", constant_values=0.0)

    # Cumulative sum in 2D for fast exact box sum
    c_sum = np.zeros_like(counts, dtype=np.float64)
    b_sum = np.zeros((H, W), dtype=np.float64)
    for dy in range(w):
        for dx in range(w):
            c_sum += c_pad[dy : dy + H, dx : dx + W, :]
            b_sum += b_pad[dy : dy + H, dx : dx + W]
    return c_sum, b_sum


def _fit_pixel_batch(
    flat_counts: np.ndarray,
    flat_bg: np.ndarray,
    cfg: Config,
) -> tuple[np.ndarray, np.ndarray]:
    n_pix = flat_counts.shape[0]
    taus = np.empty(n_pix, dtype=np.float64)
    sigmas = np.empty(n_pix, dtype=np.float64)
    for i in range(n_pix):
        res = fit_mle_poisson(flat_counts[i], N_bg=float(flat_bg[i]), params=cfg)
        taus[i] = res.tau_hat
        sigmas[i] = res.sigma_hat
    return taus, sigmas


def _fit_window_map(
    counts: np.ndarray,
    n_bg_map: np.ndarray,
    w: int,
    cfg: Config,
    n_jobs: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    H, W, K = counts.shape
    c_sum, b_sum = _box_sum_counts(counts, n_bg_map, w)
    flat_c = c_sum.reshape(-1, K)
    flat_b = b_sum.reshape(-1)
    n_pix = flat_c.shape[0]
    chunk = 128
    batches = [(flat_c[i : i + chunk], flat_b[i : i + chunk]) for i in range(0, n_pix, chunk)]
    out = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_fit_pixel_batch)(bc, bb, cfg) for bc, bb in batches
    )
    taus = np.concatenate([o[0] for o in out]).reshape(H, W)
    sigmas = np.concatenate([o[1] for o in out]).reshape(H, W)
    return taus, sigmas


def _lepski_select(
    tau_maps: dict[int, np.ndarray],
    sigma_maps: dict[int, np.ndarray],
    windows: tuple[int, ...] = (1, 3, 5, 7, 9),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply Lepski-type adaptive window selection per pixel.

    Choose the largest w such that for all smaller w', |tau_w - tau_w'| <= 2 * sigma_w'.
    """
    H, W = tau_maps[windows[0]].shape
    tau_out = tau_maps[windows[0]].copy()
    sigma_out = sigma_maps[windows[0]].copy()
    w_chosen = np.full((H, W), windows[0], dtype=int)

    for idx, w in enumerate(windows):
        if idx == 0:
            continue
        ok = np.ones((H, W), dtype=bool)
        for w_prev in windows[:idx]:
            diff = np.abs(tau_maps[w] - tau_maps[w_prev])
            ok &= diff <= 2.0 * sigma_maps[w_prev]
        # Only update pixels where all smaller windows also passed (monotone growth)
        # i.e. w_chosen == windows[idx - 1] and ok
        grow = (w_chosen == windows[idx - 1]) & ok
        tau_out[grow] = tau_maps[w][grow]
        sigma_out[grow] = sigma_maps[w][grow]
        w_chosen[grow] = w

    return tau_out, sigma_out, w_chosen


def _edge_blur_width(tau_map: np.ndarray, size: int = 64) -> float:
    """Compute 10-90% edge blur width (pixels) across the central disc boundary (r = 18)."""
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size / 2.0, size / 2.0
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    # Exclude gradient and hotspot rows/cols just in case, though r in [12, 24] is well inside [8, 56]
    r_bins = np.arange(12.0, 24.5, 0.5)
    r_centers = 0.5 * (r_bins[:-1] + r_bins[1:])
    prof = np.array([np.mean(tau_map[(dist >= r_bins[i]) & (dist < r_bins[i + 1])]) for i in range(len(r_centers))])

    # Step goes from ~3.5 (inside) to ~4.0 (outside): 10% = 3.55, 90% = 3.95
    try:
        r10 = float(np.interp(3.55, prof, r_centers))
        r90 = float(np.interp(3.95, prof, r_centers))
        return max(r90 - r10, 0.0)
    except Exception:
        return float("nan")


def compute_image_metrics(
    tau_hat: np.ndarray,
    sigma_hat: np.ndarray,
    img: SyntheticImage,
    method_name: str,
    mean_photons: float,
) -> list[dict[str, Any]]:
    """Compute overall and region-wise metrics for an estimated lifetime map."""
    err = tau_hat - img.tau_true
    covered = np.abs(err) <= 1.959964 * sigma_hat
    blur_w = _edge_blur_width(tau_hat, size=img.tau_true.shape[0])

    hotspot_mask = img.regions == "hotspot"
    hotspot_det = float(np.mean(tau_hat[hotspot_mask] < 3.3))
    hotspot_fpr = float(np.mean(tau_hat[~hotspot_mask] < 3.3))

    records: list[dict[str, Any]] = [
        {
            "mean_photons": float(mean_photons),
            "method": method_name,
            "region": "overall",
            "rmse": float(np.sqrt(np.mean(err**2))),
            "coverage_95": float(np.mean(covered)),
            "edge_blur_px": blur_w,
            "hotspot_det_rate": hotspot_det,
            "hotspot_fpr": hotspot_fpr,
        }
    ]

    for reg in ("flat", "edge_band", "gradient", "hotspot"):
        m = img.regions == reg
        records.append(
            {
                "mean_photons": float(mean_photons),
                "method": method_name,
                "region": reg,
                "rmse": float(np.sqrt(np.mean(err[m] ** 2))),
                "coverage_95": float(np.mean(covered[m])),
                "edge_blur_px": blur_w,
                "hotspot_det_rate": hotspot_det,
                "hotspot_fpr": hotspot_fpr,
            }
        )
    return records


def run_e5(
    cfg: Config,
    results_dir: str | Path = "results",
    n_jobs: int = -1,
    mean_photon_grid: tuple[int, ...] = (50, 100, 200),
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Run Experiment E5: synthetic 64x64 FLIM image pooling comparison.

    Returns:
        (df_metrics, maps_for_n100) where maps_for_n100 holds arrays for Figure 5.
    """
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    root_ss = np.random.SeedSequence([cfg.master_seed, 5])
    n_seeds = root_ss.spawn(len(mean_photon_grid))
    windows = (1, 3, 5, 7, 9)

    all_metrics: list[dict[str, Any]] = []
    maps_n100: dict[str, np.ndarray] = {}

    for mean_n, n_ss in zip(mean_photon_grid, n_seeds):
        rng = np.random.default_rng(n_ss)
        img = generate_synthetic_image(float(mean_n), cfg, rng=rng, size=64)

        tau_maps: dict[int, np.ndarray] = {}
        sigma_maps: dict[int, np.ndarray] = {}
        for w in windows:
            t_map, s_map = _fit_window_map(img.counts, img.n_bg_map, w=w, cfg=cfg, n_jobs=n_jobs)
            tau_maps[w] = t_map
            sigma_maps[w] = s_map

        tau_lepski, sigma_lepski, w_chosen = _lepski_select(tau_maps, sigma_maps, windows=windows)

        methods = {
            "M1_pixel": (tau_maps[1], sigma_maps[1]),
            "M2_pool3x3": (tau_maps[3], sigma_maps[3]),
            "M2_pool5x5": (tau_maps[5], sigma_maps[5]),
            "M3_lepski": (tau_lepski, sigma_lepski),
        }
        for m_name, (t_est, s_est) in methods.items():
            all_metrics.extend(compute_image_metrics(t_est, s_est, img, m_name, float(mean_n)))

        if mean_n == 100:
            maps_n100 = {
                "tau_true": img.tau_true,
                "regions": img.regions,
                "M1_pixel_tau": tau_maps[1],
                "M1_pixel_sigma": sigma_maps[1],
                "M2_pool3x3_tau": tau_maps[3],
                "M2_pool3x3_sigma": sigma_maps[3],
                "M2_pool5x5_tau": tau_maps[5],
                "M2_pool5x5_sigma": sigma_maps[5],
                "M3_lepski_tau": tau_lepski,
                "M3_lepski_sigma": sigma_lepski,
                "M3_lepski_w": w_chosen,
            }
            np.savez_compressed(out_dir / "e5_maps_n100.npz", **maps_n100)

    df_metrics = pd.DataFrame(all_metrics)
    df_metrics.to_csv(out_dir / "e5_metrics.csv", index=False)
    return df_metrics, maps_n100
