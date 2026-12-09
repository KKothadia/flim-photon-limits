"""Tests for Stage 9 (batched PyTorch fitting) and Stage 10 (allocation E6)."""

import numpy as np

from flimlab.allocation import run_e6
from flimlab.batched import fit_mle_batched_torch
from flimlab.config import load_config
from flimlab.estimators import fit_mle_poisson
from flimlab.simulate import sample_decay


def test_batched_torch_agrees_with_scipy() -> None:
    cfg = load_config()
    rng = np.random.default_rng(np.random.SeedSequence(314))
    N_sig = 500.0
    N_bg = cfg.rho * N_sig
    counts = np.array([sample_decay(4.0, N_sig, cfg.rho, cfg, rng) for _ in range(50)])

    tau_t, N_t, sig_t = fit_mle_batched_torch(counts, N_bg=N_bg, params=cfg, device="cpu")
    scipy_fits = [fit_mle_poisson(counts[i], N_bg=N_bg, params=cfg) for i in range(50)]
    tau_sp = np.array([f.tau_hat for f in scipy_fits])
    sig_sp = np.array([f.sigma_hat for f in scipy_fits])

    assert np.max(np.abs(tau_t - tau_sp)) < 1e-3
    assert np.max(np.abs(sig_t - sig_sp)) < 1e-3


def test_mini_e6_smoke(tmp_path) -> None:
    cfg = load_config()
    _, df_summary = run_e6(
        cfg,
        results_dir=tmp_path,
        n_jobs=1,
        n_trials=10,
        checkpoints=(400, 800),
    )
    assert set(df_summary["policy"]) == {"uniform", "max_variance", "max_misclass", "lookahead"}
