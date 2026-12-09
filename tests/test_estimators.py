"""Tests for flimlab.simulate and flimlab.estimators."""

import numpy as np
import pytest

from flimlab.config import load_config
from flimlab.estimators import est_mean_arrival, fit_ls, fit_ls_neyman, fit_mle_poisson
from flimlab.simulate import sample_decay, sample_mixture


@pytest.mark.parametrize("tau_true", [2.0, 4.0, 6.0])
def test_high_photon_recovery_within_one_percent(tau_true: float) -> None:
    cfg = load_config()
    rng = np.random.default_rng(np.random.SeedSequence(cfg.master_seed))
    counts = sample_decay(tau=tau_true, N_sig=1e5, rho=0.0, params=cfg, rng=rng)

    for fn in (fit_mle_poisson, fit_ls, fit_ls_neyman, est_mean_arrival):
        res = fn(counts, N_bg=0.0, params=cfg)
        assert res.converged
        assert not res.hit_bound
        rel_err = abs(res.tau_hat - tau_true) / tau_true
        assert rel_err < 0.01, f"{fn.__name__} failed at tau={tau_true}: got {res.tau_hat}"


def test_mle_consistency_bias_decreases_with_n() -> None:
    cfg = load_config()
    tau_true = 4.0
    rng = np.random.default_rng(np.random.SeedSequence(12345))
    biases = []
    for N_sig in (100, 1000, 10000):
        N_bg = cfg.rho * N_sig
        taus = []
        for _ in range(150):
            c = sample_decay(tau=tau_true, N_sig=N_sig, rho=cfg.rho, params=cfg, rng=rng)
            res = fit_mle_poisson(c, N_bg=N_bg, params=cfg)
            assert res.converged
            taus.append(res.tau_hat)
        biases.append(abs(float(np.mean(taus)) - tau_true))

    assert biases[2] < biases[0]
    assert biases[2] < 0.02


def test_seed_reproducibility() -> None:
    cfg = load_config()
    c1 = sample_decay(4.0, 1000.0, cfg.rho, cfg, np.random.default_rng(np.random.SeedSequence(99)))
    c2 = sample_decay(4.0, 1000.0, cfg.rho, cfg, np.random.default_rng(np.random.SeedSequence(99)))
    assert np.array_equal(c1, c2)

    m1 = sample_mixture(0.5, 4.0, 3.5, 1000.0, cfg.rho, cfg, np.random.default_rng(np.random.SeedSequence(99)))
    m2 = sample_mixture(0.5, 4.0, 3.5, 1000.0, cfg.rho, cfg, np.random.default_rng(np.random.SeedSequence(99)))
    assert np.array_equal(m1, m2)
