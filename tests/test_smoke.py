"""Smoke tests for flimlab package and configuration loading."""

from flimlab import Config, load_config


def test_import_and_load_default_config() -> None:
    cfg = load_config()
    assert isinstance(cfg, Config)
    assert cfg.T == 25.0
    assert cfg.K == 256
    assert cfg.tau_free == 4.0
    assert cfg.sigma_irf == 0.10
    assert cfg.t0 == 1.0
    assert cfg.rho == 0.02
    assert cfg.n_sig_grid == (30, 100, 300, 1000, 3000, 10000)
