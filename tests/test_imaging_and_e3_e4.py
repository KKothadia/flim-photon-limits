"""Tests for Stage 6-8 modules (E3, E4, and spatial imaging E5)."""

from dataclasses import replace

import numpy as np

from flimlab.config import load_config
from flimlab.experiments import fit_mixture_fraction_mle, run_e3
from flimlab.imaging import _lepski_select, generate_synthetic_image
from flimlab.simulate import sample_mixture


def test_fit_mixture_fraction_mle_recovers_f() -> None:
    cfg = load_config()
    rng = np.random.default_rng(np.random.SeedSequence(7))
    counts = sample_mixture(0.6, cfg.tau_free, 3.0, 5000.0, cfg.rho, cfg, rng)
    f_hat = fit_mixture_fraction_mle(counts, cfg.tau_free, 3.0, cfg.rho * 5000.0, cfg)
    assert abs(f_hat - 0.6) < 0.08


def test_mini_e3_smoke(tmp_path) -> None:
    cfg = load_config()
    _, df_summary = run_e3(cfg, results_dir=tmp_path, n_jobs=1, repeats=10)
    assert "sigma_irf" in set(df_summary["sweep"])
    assert "unknown_bg" in set(df_summary["sweep"])


def test_synthetic_image_structure_and_lepski() -> None:
    cfg = load_config()
    rng = np.random.default_rng(np.random.SeedSequence(11))
    img = generate_synthetic_image(100.0, cfg, rng=rng, size=64)
    assert img.tau_true.shape == (64, 64)
    assert img.counts.shape == (64, 64, cfg.K)
    assert np.isclose(img.tau_true[32, 32], 3.5)
    assert np.isclose(img.tau_true[55, 11], 3.0)
    assert np.isclose(img.tau_true[0, 0], 4.0)
    assert np.all(img.n_sig_map >= 29.0) and np.all(img.n_sig_map <= 171.0)

    # Lepski should choose larger window on flat identical maps
    ones = np.full((8, 8), 4.0)
    sig = np.full((8, 8), 0.2)
    t_maps = {w: ones for w in (1, 3, 5)}
    s_maps = {w: sig for w in (1, 3, 5)}
    _, _, w_chosen = _lepski_select(t_maps, s_maps, windows=(1, 3, 5))
    assert np.all(w_chosen == 5)
