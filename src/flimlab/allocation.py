"""Experiment E6: Decision-aware photon allocation toy (Stage 10, stretch).

All time parameters are in nanoseconds (ns).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import Config
from .model import q_mono


def _precompute_likelihood_table(
    cfg: Config,
    tau_min: float = 2.5,
    tau_max: float = 5.5,
    n_grid: int = 400,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (tau_grid, p_table, log_p_table) with background mixture."""
    tau_grid = np.linspace(tau_min, tau_max, n_grid)
    p_table = np.empty((n_grid, cfg.K), dtype=np.float64)
    for g, tau in enumerate(tau_grid):
        q = q_mono(float(tau), T=cfg.T, K=cfg.K, mu=cfg.t0, sigma=cfg.sigma_irf)
        p_table[g] = (q + cfg.rho / cfg.K) / (1.0 + cfg.rho)
    p_table = np.clip(p_table, 1e-300, 1.0)
    return tau_grid, p_table, np.log(p_table)


def _posterior_stats(log_post: np.ndarray, tau_grid: np.ndarray, theta_thr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (post, var_tau, misclass_prob) for shape (M, G) log_post."""
    lp = log_post - np.max(log_post, axis=1, keepdims=True)
    post = np.exp(lp)
    post /= np.sum(post, axis=1, keepdims=True)
    mean_tau = post @ tau_grid
    var_tau = post @ (tau_grid**2) - mean_tau**2
    below = np.sum(post[:, tau_grid < theta_thr], axis=1)
    misclass = np.minimum(below, 1.0 - below)
    return post, var_tau, misclass


def _choose_region(
    policy: str,
    step_idx: int,
    log_post: np.ndarray,
    tau_grid: np.ndarray,
    p_table: np.ndarray,
    log_p_table: np.ndarray,
    theta_thr: float,
    batch_size: int,
    rng: np.random.Generator,
    n_mc_lookahead: int = 24,
) -> int:
    M = log_post.shape[0]
    if policy == "uniform":
        return int(step_idx % M)

    post, var_tau, misclass = _posterior_stats(log_post, tau_grid, theta_thr)
    if policy == "max_variance":
        return int(np.argmax(var_tau))
    if policy == "max_misclass":
        return int(np.argmax(misclass))

    if policy == "lookahead":
        below_mask = tau_grid < theta_thr
        best_r = 0
        best_gain = -1.0
        for r in range(M):
            if misclass[r] < 1e-5:
                continue
            # Sample n_mc_lookahead posterior-predictive photon batches of size batch_size
            g_draws = rng.choice(len(tau_grid), size=n_mc_lookahead, p=post[r])
            expected_new_mis = 0.0
            for g in g_draws:
                c_sim = rng.multinomial(batch_size, p_table[g])
                lp_new = log_post[r] + c_sim @ log_p_table.T
                lp_new -= np.max(lp_new)
                p_new = np.exp(lp_new)
                p_new /= np.sum(p_new)
                b_new = float(np.sum(p_new[below_mask]))
                expected_new_mis += min(b_new, 1.0 - b_new)
            expected_new_mis /= n_mc_lookahead
            gain = float(misclass[r] - expected_new_mis)
            if gain > best_gain:
                best_gain = gain
                best_r = r
        return best_r

    raise ValueError(f"Unknown policy: {policy}")


def _e6_trial_worker(
    trial_idx: int,
    seed: np.random.SeedSequence,
    cfg: Config,
    M: int,
    theta_thr: float,
    batch_size: int,
    checkpoints: tuple[int, ...],
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    tau_grid, p_table, log_p_table = _precompute_likelihood_table(cfg)

    # Sample M true lifetimes spread around theta_thr = 3.75 ns
    taus_true = np.clip(rng.normal(theta_thr, 0.35, size=M), 2.7, 5.0)
    true_below = taus_true < theta_thr

    # True multinomial bin probabilities for each region
    p_true = np.empty((M, cfg.K), dtype=np.float64)
    for r in range(M):
        q = q_mono(float(taus_true[r]), T=cfg.T, K=cfg.K, mu=cfg.t0, sigma=cfg.sigma_irf)
        p_true[r] = (q + cfg.rho / cfg.K) / (1.0 + cfg.rho)

    max_budget = max(checkpoints)
    n_steps = max_budget // batch_size

    # Pre-generate photon batches per (step, region) via common random numbers?
    # Better: each policy shares the same taus_true and independent rng stream per policy
    records: list[dict[str, Any]] = []
    policies = ("uniform", "max_variance", "max_misclass", "lookahead")
    policy_rngs = [np.random.default_rng(s) for s in seed.spawn(len(policies))]

    for policy, p_rng in zip(policies, policy_rngs):
        log_post = np.zeros((M, len(tau_grid)), dtype=np.float64)  # flat prior
        for step in range(1, n_steps + 1):
            r = _choose_region(
                policy=policy,
                step_idx=step - 1,
                log_post=log_post,
                tau_grid=tau_grid,
                p_table=p_table,
                log_p_table=log_p_table,
                theta_thr=theta_thr,
                batch_size=batch_size,
                rng=p_rng,
            )
            c_obs = p_rng.multinomial(batch_size, p_true[r])
            log_post[r] += c_obs @ log_p_table.T

            budget = step * batch_size
            if budget in checkpoints:
                post, _, _ = _posterior_stats(log_post, tau_grid, theta_thr)
                pred_below = np.sum(post[:, tau_grid < theta_thr], axis=1) > 0.5
                acc = float(np.mean(pred_below == true_below))
                records.append(
                    {
                        "trial": int(trial_idx),
                        "policy": policy,
                        "budget": int(budget),
                        "accuracy": acc,
                    }
                )
    return records


def run_e6(
    cfg: Config,
    results_dir: str | Path = "results",
    n_jobs: int = -1,
    n_trials: int = 500,
    M: int = 8,
    theta_thr: float = 3.75,
    batch_size: int = 50,
    checkpoints: tuple[int, ...] = (400, 800, 1200, 1600, 2400, 3200),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Experiment E6: decision-aware photon allocation across M=8 regions."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    root_ss = np.random.SeedSequence([cfg.master_seed, 6])
    trial_seeds = root_ss.spawn(n_trials)

    res_lists = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_e6_trial_worker)(t, trial_seeds[t], cfg, M, theta_thr, batch_size, checkpoints)
        for t in range(n_trials)
    )
    rows = [row for sub in res_lists for row in sub]
    df_raw = pd.DataFrame(rows)
    df_raw.to_parquet(out_dir / "e6.parquet", index=False)

    df_summary = (
        df_raw.groupby(["policy", "budget"], as_index=False)
        .agg(
            accuracy=("accuracy", "mean"),
            accuracy_se=("accuracy", lambda s: float(np.std(s, ddof=1) / np.sqrt(len(s)))),
            trials=("accuracy", "count"),
        )
    )
    df_summary.to_csv(out_dir / "e6_summary.csv", index=False)
    return df_raw, df_summary
