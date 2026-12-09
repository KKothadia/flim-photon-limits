"""Tests for E1/E2 experiment drivers and profile-likelihood intervals."""

from dataclasses import replace

import numpy as np

from flimlab.config import load_config
from flimlab.estimators import fit_mle_poisson
from flimlab.experiments import profile_interval_tau, run_e1, run_e2
from flimlab.simulate import sample_decay


def test_profile_interval_contains_mle_and_widens_with_cutoff() -> None:
    cfg = load_config()
    rng = np.random.default_rng(np.random.SeedSequence(42))
    counts = sample_decay(4.0, 300.0, cfg.rho, cfg, rng)
    res = fit_mle_poisson(counts, N_bg=cfg.rho * 300.0, params=cfg)
    lo68, hi68 = profile_interval_tau(counts, cfg.rho * 300.0, cfg, res.tau_hat, res.N_hat, cutoff=1.0)
    lo95, hi95 = profile_interval_tau(counts, cfg.rho * 300.0, cfg, res.tau_hat, res.N_hat, cutoff=3.841459)

    assert lo95 < lo68 < res.tau_hat < hi68 < hi95


def test_mini_e1_and_e2_smoke(tmp_path) -> None:
    cfg = replace(
        load_config(),
        n_sig_grid=(100, 1000),
        repeats_default=20,
        repeats_low_n=20,
        repeats_profile=10,
        tau_bound_list=(3.5,),
    )
    _, df_e1, df_cov = run_e1(cfg, results_dir=tmp_path, n_jobs=1)
    assert set(df_e1["estimator"]) == {"mle", "ls", "ls_neyman", "mean_arrival"}
    assert len(df_cov) == 2
    assert (tmp_path / "e1.parquet").exists()

    _, df_e2 = run_e2(cfg, results_dir=tmp_path, n_jobs=1)
    assert len(df_e2) == 2
    assert (tmp_path / "e2.parquet").exists()
