# Notes, Deviations, and Open Questions

This file logs ambiguities in the specification, implementation choices, external cross-checks, and any deviations.

## Stage 2 — Fisher Information & CRLB Checks
- **Ideal-limit verification:** With `tau = 4.0` ns, `N_sig = 1000`, `N_bg = 0`, `T = 80.0` ns (`20 * tau`), `K = 4096`, `t0 = 0.0` ns, `sigma_irf = 1e-6` ns, and `free_amplitude = True`, `crlb_tau` returns `0.126491` ns vs. the analytical ideal limit `tau / sqrt(N_sig) = 0.126491` ns (relative difference `1.41e-06`, well within the 2% gate).
- **Bouchet et al. (2019) external cross-check:** The open-source code at figshare DOI `10.6084/m9.figshare.8332733` is written in **MATLAB** (not Python) and was not executed directly in this Python environment. Our implementation follows the exact Poisson bin-count Fisher matrix formulation $I_{jk} = \sum_i (\partial \lambda_i/\partial \theta_j)(\partial \lambda_i/\partial \theta_k)/\lambda_i$ and was cross-checked against the analytical ideal limit and finite-difference step-size stability (`1e-5` vs `1e-6` relative step, agreeing to `< 1e-7` relative).

## Stage 3 — Estimators
- **Optional phasor lifetime skipped:** Standard single-frequency phasor formulas assume an untruncated periodic decay or an analytical reference phasor for the IRF and finite 25 ns window; to avoid uncalibrated bias, we skipped the optional phasor estimator and retained the four core estimators (`fit_mle_poisson`, `fit_ls`, `fit_ls_neyman`, `est_mean_arrival`).
- **Initializer note:** The spec's Stage 3 text mentions "Initialise from estimator 3" (in a 1-indexed list where `est_mean_arrival` is #4); we initialize `fit_mle_poisson` and least-squares fits from `est_mean_arrival` with `N_sig0 = max(sum(x) - N_bg, 1)`.

## Stage 8 — Spatial Pooling (E5)
- **Optional M4 (TV MAP) skipped:** To keep runtime and code complexity focused on the three core methods (per-pixel MLE, fixed 3x3/5x5 pooling, and Lepski adaptive pooling), we skipped the optional total-variation MAP estimator.
- **Image layout choices:** The 64x64 synthetic image places the central disc (radius 18 px) at `(32, 32)`, the horizontal gradient strip at rows `4..9`, cols `8..55`, and the `4x4` hotspot at rows `54..57`, cols `10..13` so that the features do not overlap.

## Stage 9 — Batched PyTorch Fitting
- **Agreement with SciPy MLE (1,000 random decays at `N_sig = 500`, `tau = 4.0` ns):** `max |tau_torch - tau_scipy| = 2.26e-5` ns (median `9.93e-7` ns), `max |sigma_torch - sigma_scipy| = 1.78e-6` ns.
- **Benchmark (CPU only; CUDA not available on this host):** `4,096` pixels took `2.98 s` (PyTorch CPU) vs `18.05 s` (SciPy sequential), a `6.06x` speedup; `65,536` pixels took `62.16 s` (PyTorch CPU) vs `378.39 s` (SciPy sequential, extrapolated from 512 pixels), a `6.09x` speedup.
