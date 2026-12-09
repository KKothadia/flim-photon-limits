"""Monte Carlo experiment drivers for flimlab (Stages 4-7).

All time parameters are in nanoseconds (ns).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy.stats import norm

from .config import Config
from .estimators import (
    TAU_MAX_NS,
    TAU_MIN_NS,
    est_mean_arrival,
    fit_ls,
    fit_ls_neyman,
    fit_mle_poisson,
)
from .fisher import crlb_tau
from .model import expected_counts, q_mono
from .simulate import sample_decay

ESTIMATOR_FUNCS = {
    "mle": fit_mle_poisson,
    "ls": fit_ls,
    "ls_neyman": fit_ls_neyman,
    "mean_arrival": est_mean_arrival,
}


def _profile_nll_at_tau(
    tau: float,
    x: np.ndarray,
    N_bg: float,
    T: float,
    K: int,
    t0: float,
    sigma_irf: float,
    n_init: float,
) -> float:
    """Compute min_{N_sig > 0} NLL(tau, N_sig) for a fixed tau."""
    q = q_mono(tau, T=T, K=K, mu=t0, sigma=sigma_irf)
    total_x = float(np.sum(x))
    if N_bg <= 0.0:
        N_opt = max(total_x, 1e-6)
        lam = np.maximum(N_opt * q, 1e-300)
        pos = x > 0
        return float(np.sum(lam) - np.dot(x[pos], np.log(lam[pos])))

    bg_bin = N_bg / K
    pos = x > 0
    x_pos = x[pos]
    q_pos = q[pos]

    def grad_n(N_sig: float) -> float:
        # d(NLL)/dN_sig = 1 - sum(x_i * q_i / (N_sig * q_i + bg_bin))
        denom = N_sig * q_pos + bg_bin
        return float(1.0 - np.sum(x_pos * q_pos / denom))

    # grad_n is strictly increasing in N_sig from <0 (or >0 if signal is 0) to +1.
    if grad_n(1e-3) >= 0.0:
        N_opt = 1e-3
    else:
        hi = max(total_x * 2.0, n_init * 2.0, 100.0)
        while grad_n(hi) < 0.0 and hi < 1e9:
            hi *= 4.0
        N_opt = float(brentq(grad_n, 1e-3, hi, xtol=1e-6, rtol=1e-6))

    lam = np.maximum(N_opt * q + bg_bin, 1e-300)
    return float(np.sum(lam) - np.dot(x_pos, np.log(lam[pos])))


def profile_interval_tau(
    counts: np.ndarray,
    N_bg: float,
    params: Any,
    tau_hat: float,
    N_hat: float,
    cutoff: float = 3.841458820694124,
) -> tuple[float, float]:
    """Compute profile-likelihood confidence interval for tau at 2*Delta(NLL) = cutoff.

    Args:
        counts: Observed photon counts per bin, shape (K,).
        N_bg: Known background photon count.
        params: Config or mapping providing T, K, t0, sigma_irf.
        tau_hat: MLE lifetime estimate in ns.
        N_hat: MLE signal photon count estimate.
        cutoff: Deviance cutoff (1.0 for 68.3%, 3.8415 for 95%).

    Returns:
        (tau_low, tau_high) interval bounds in ns.
    """
    x = np.asarray(counts, dtype=np.float64)
    T = float(params.T if hasattr(params, "T") else params["T"])
    K = int(params.K if hasattr(params, "K") else params["K"])
    t0 = float(params.t0 if hasattr(params, "t0") else params["t0"])
    sigma_irf = float(params.sigma_irf if hasattr(params, "sigma_irf") else params["sigma_irf"])

    nll_min = _profile_nll_at_tau(tau_hat, x, N_bg, T, K, t0, sigma_irf, N_hat)
    target = nll_min + 0.5 * cutoff

    def dev(tau: float) -> float:
        return _profile_nll_at_tau(tau, x, N_bg, T, K, t0, sigma_irf, N_hat) - target

    if tau_hat <= TAU_MIN_NS * (1.0 + 1e-4) or dev(TAU_MIN_NS) <= 0.0:
        tau_low = TAU_MIN_NS
    else:
        tau_low = float(brentq(dev, TAU_MIN_NS, tau_hat, xtol=1e-4, rtol=1e-5))

    if tau_hat >= TAU_MAX_NS * (1.0 - 1e-4) or dev(TAU_MAX_NS) <= 0.0:
        tau_high = TAU_MAX_NS
    else:
        tau_high = float(brentq(dev, tau_hat, TAU_MAX_NS, xtol=1e-4, rtol=1e-5))

    return tau_low, tau_high


def _e1_worker(
    N_sig: int,
    repeat_idx: int,
    seed: np.random.SeedSequence,
    cfg: Config,
    do_profile: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    rng = np.random.default_rng(seed)
    N_bg = cfg.rho * N_sig
    counts = sample_decay(cfg.tau_free, N_sig=float(N_sig), rho=cfg.rho, params=cfg, rng=rng)

    rows: list[dict[str, Any]] = []
    mle_res = None
    for name, fn in ESTIMATOR_FUNCS.items():
        res = fn(counts, N_bg=N_bg, params=cfg)
        if name == "mle":
            mle_res = res
        rows.append(
            {
                "N": int(N_sig),
                "estimator": name,
                "repeat": int(repeat_idx),
                "tau_hat": res.tau_hat,
                "sigma_hat": res.sigma_hat,
                "converged": res.converged,
                "hit_bound": res.hit_bound,
            }
        )

    cov_row = None
    if do_profile and mle_res is not None:
        z68 = float(norm.ppf(0.841344746))  # 1.0
        z95 = float(norm.ppf(0.975))        # 1.95996
        tau_true = cfg.tau_free
        wald_68 = abs(mle_res.tau_hat - tau_true) <= z68 * mle_res.sigma_hat
        wald_95 = abs(mle_res.tau_hat - tau_true) <= z95 * mle_res.sigma_hat

        lo68, hi68 = profile_interval_tau(counts, N_bg, cfg, mle_res.tau_hat, mle_res.N_hat, cutoff=1.0)
        lo95, hi95 = profile_interval_tau(
            counts, N_bg, cfg, mle_res.tau_hat, mle_res.N_hat, cutoff=3.841458820694124
        )
        cov_row = {
            "N": int(N_sig),
            "repeat": int(repeat_idx),
            "wald_68": bool(wald_68),
            "wald_95": bool(wald_95),
            "profile_68": bool(lo68 <= tau_true <= hi68),
            "profile_95": bool(lo95 <= tau_true <= hi95),
        }

    return rows, cov_row


def run_e1(
    cfg: Config,
    results_dir: str | Path = "results",
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Experiment E1: precision, bias, efficiency, and interval coverage vs photon count.

    Args:
        cfg: Loaded Config instance.
        results_dir: Output directory for parquet/CSV artifacts.
        n_jobs: Number of parallel workers for joblib.

    Returns:
        (df_raw, df_summary, df_coverage) DataFrames.
    """
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    root_ss = np.random.SeedSequence([cfg.master_seed, 1])
    n_seeds = root_ss.spawn(len(cfg.n_sig_grid))

    all_rows: list[dict[str, Any]] = []
    cov_rows: list[dict[str, Any]] = []

    for N_sig, n_ss in zip(cfg.n_sig_grid, n_seeds):
        R = cfg.repeats_low_n if N_sig <= 100 else cfg.repeats_default
        rep_seeds = n_ss.spawn(R)
        R_prof = min(cfg.repeats_profile, R)

        results = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_e1_worker)(N_sig, r, rep_seeds[r], cfg, r < R_prof) for r in range(R)
        )
        for rows, cov_row in results:
            all_rows.extend(rows)
            if cov_row is not None:
                cov_rows.append(cov_row)

    df_raw = pd.DataFrame(all_rows)
    df_raw.to_parquet(out_dir / "e1.parquet", index=False)

    # Summary statistics per (N, estimator)
    summary_records: list[dict[str, Any]] = []
    for N_sig in cfg.n_sig_grid:
        crlb = crlb_tau(cfg.tau_free, float(N_sig), cfg.rho * float(N_sig), cfg)
        sub_n = df_raw[df_raw["N"] == N_sig]
        for est_name in ESTIMATOR_FUNCS:
            sub = sub_n[sub_n["estimator"] == est_name]
            failed = (~sub["converged"]) | sub["hit_bound"]
            valid = sub[~failed]
            taus = valid["tau_hat"].to_numpy(dtype=float) if len(valid) > 0 else sub["tau_hat"].to_numpy(dtype=float)
            bias = float(np.mean(taus) - cfg.tau_free)
            std = float(np.std(taus, ddof=1))
            rmse = float(np.sqrt(np.mean((taus - cfg.tau_free) ** 2)))
            R_tot = len(sub)
            summary_records.append(
                {
                    "N": int(N_sig),
                    "estimator": est_name,
                    "repeats": int(R_tot),
                    "crlb": crlb,
                    "bias": bias,
                    "std": std,
                    "rmse": rmse,
                    "efficiency": std / crlb,
                    "failure_rate": float(np.mean(failed)),
                    # Standard error of sample std ~ std / sqrt(2*(R-1))
                    "std_se": std / np.sqrt(2.0 * max(len(taus) - 1, 1)),
                }
            )
    df_summary = pd.DataFrame(summary_records)
    df_summary.to_csv(out_dir / "e1_summary.csv", index=False)

    # Coverage summary
    df_cov_raw = pd.DataFrame(cov_rows)
    cov_summary_records: list[dict[str, Any]] = []
    for N_sig in cfg.n_sig_grid:
        sub = df_cov_raw[df_cov_raw["N"] == N_sig]
        R_p = len(sub)
        rec: dict[str, Any] = {"N": int(N_sig), "repeats_profile": int(R_p)}
        for col in ("wald_68", "wald_95", "profile_68", "profile_95"):
            p = float(sub[col].mean())
            rec[col] = p
            rec[f"{col}_se"] = float(np.sqrt(p * (1.0 - p) / max(R_p, 1)))
        cov_summary_records.append(rec)
    df_coverage = pd.DataFrame(cov_summary_records)
    df_coverage.to_csv(out_dir / "e1_coverage.csv", index=False)

    return df_raw, df_summary, df_coverage


def _e2_worker(
    N_sig: int,
    tau_bound: float,
    repeat_idx: int,
    seed: np.random.SeedSequence,
    cfg: Config,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    N_bg = cfg.rho * N_sig
    tau0 = cfg.tau_free
    tau1 = tau_bound

    # Precompute expected counts for LRT
    q0 = q_mono(tau0, T=cfg.T, K=cfg.K, mu=cfg.t0, sigma=cfg.sigma_irf)
    q1 = q_mono(tau1, T=cfg.T, K=cfg.K, mu=cfg.t0, sigma=cfg.sigma_irf)
    lam0 = np.maximum(expected_counts(q0, float(N_sig), N_bg), 1e-300)
    lam1 = np.maximum(expected_counts(q1, float(N_sig), N_bg), 1e-300)

    # Task A: 50/50 draw from tau0 or tau1
    true_label = int(repeat_idx % 2)  # exact 50/50 balance
    tau_task_a = tau0 if true_label == 0 else tau1
    c_a = sample_decay(tau_task_a, float(N_sig), cfg.rho, cfg, rng)
    # LRT: choose tau1 if logL(tau1) > logL(tau0)
    llr = float(np.sum(c_a * np.log(lam1 / lam0) - (lam1 - lam0)))
    pred_lrt = 1 if llr > 0.0 else 0
    fit_a = fit_mle_poisson(c_a, N_bg=N_bg, params=cfg)
    midpoint = 0.5 * (tau0 + tau1)
    pred_mle = 1 if fit_a.tau_hat < midpoint else 0

    # Task B: two independent decays
    c1 = sample_decay(tau0, float(N_sig), cfg.rho, cfg, rng)
    c2_alt = sample_decay(tau1, float(N_sig), cfg.rho, cfg, rng)
    c2_null = sample_decay(tau0, float(N_sig), cfg.rho, cfg, rng)

    f1 = fit_mle_poisson(c1, N_bg=N_bg, params=cfg)
    f2_alt = fit_mle_poisson(c2_alt, N_bg=N_bg, params=cfg)
    f2_null = fit_mle_poisson(c2_null, N_bg=N_bg, params=cfg)

    z_alt = (f2_alt.tau_hat - f1.tau_hat) / np.sqrt(f1.sigma_hat**2 + f2_alt.sigma_hat**2)
    z_null = (f2_null.tau_hat - f1.tau_hat) / np.sqrt(f1.sigma_hat**2 + f2_null.sigma_hat**2)
    z_known_ref = (f2_alt.tau_hat - tau0) / f2_alt.sigma_hat

    return {
        "N": int(N_sig),
        "tau_bound": float(tau_bound),
        "delta_tau": float(tau0 - tau1),
        "repeat": int(repeat_idx),
        "task_a_true": true_label,
        "task_a_lrt_correct": bool(pred_lrt == true_label),
        "task_a_mle_correct": bool(pred_mle == true_label),
        "task_b_power_detect": bool(abs(z_alt) > 1.96),
        "task_b_fpr_detect": bool(abs(z_null) > 1.96),
        "task_b_known_ref_detect": bool(abs(z_known_ref) > 1.96),
    }


def _interp_95_crossing(n_vals: np.ndarray, metric_vals: np.ndarray) -> float:
    """Log-linear interpolation for N where metric crosses 0.95."""
    for i in range(len(n_vals) - 1):
        y0, y1 = metric_vals[i], metric_vals[i + 1]
        if y0 < 0.95 <= y1:
            frac = (0.95 - y0) / (y1 - y0)
            return float(np.exp(np.log(n_vals[i]) + frac * (np.log(n_vals[i + 1]) - np.log(n_vals[i]))))
    if metric_vals[0] >= 0.95:
        return float(n_vals[0])
    return float("nan")


def run_e2(
    cfg: Config,
    results_dir: str | Path = "results",
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Experiment E2: detectability of 0.5 ns and 1.0 ns lifetime changes.

    Args:
        cfg: Loaded Config instance.
        results_dir: Output directory for parquet/CSV artifacts.
        n_jobs: Number of parallel workers for joblib.

    Returns:
        (df_raw, df_summary) DataFrames.
    """
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    root_ss = np.random.SeedSequence([cfg.master_seed, 2])
    tb_seeds = root_ss.spawn(len(cfg.tau_bound_list))

    all_rows: list[dict[str, Any]] = []
    for tau_bound, tb_ss in zip(cfg.tau_bound_list, tb_seeds):
        n_seeds = tb_ss.spawn(len(cfg.n_sig_grid))
        for N_sig, n_ss in zip(cfg.n_sig_grid, n_seeds):
            R = cfg.repeats_low_n if N_sig <= 100 else cfg.repeats_default
            rep_seeds = n_ss.spawn(R)
            rows = Parallel(n_jobs=n_jobs, prefer="processes")(
                delayed(_e2_worker)(N_sig, tau_bound, r, rep_seeds[r], cfg) for r in range(R)
            )
            all_rows.extend(rows)

    df_raw = pd.DataFrame(all_rows)
    df_raw.to_parquet(out_dir / "e2.parquet", index=False)

    summary_records: list[dict[str, Any]] = []
    for tau_bound in cfg.tau_bound_list:
        delta_tau = cfg.tau_free - tau_bound
        for N_sig in cfg.n_sig_grid:
            sub = df_raw[(df_raw["tau_bound"] == tau_bound) & (df_raw["N"] == N_sig)]
            R_tot = len(sub)
            sigma_crlb = crlb_tau(cfg.tau_free, float(N_sig), cfg.rho * float(N_sig), cfg)

            rec: dict[str, Any] = {
                "N": int(N_sig),
                "tau_bound": float(tau_bound),
                "delta_tau": float(delta_tau),
                "repeats": int(R_tot),
                "theory_task_a": float(norm.cdf(delta_tau / (2.0 * sigma_crlb))),
                "theory_task_b": float(norm.cdf(delta_tau / (sigma_crlb * np.sqrt(2.0)) - 1.96)),
                "theory_task_b_known_ref": float(norm.cdf(delta_tau / sigma_crlb - 1.96)),
            }
            for col in (
                "task_a_lrt_correct",
                "task_a_mle_correct",
                "task_b_power_detect",
                "task_b_fpr_detect",
                "task_b_known_ref_detect",
            ):
                p = float(sub[col].mean())
                rec[col] = p
                rec[f"{col}_se"] = float(np.sqrt(p * (1.0 - p) / max(R_tot, 1)))
            summary_records.append(rec)

    df_summary = pd.DataFrame(summary_records)
    df_summary.to_csv(out_dir / "e2_summary.csv", index=False)

    # Also save 95% crossing summary
    crossing_records: list[dict[str, Any]] = []
    for tau_bound in cfg.tau_bound_list:
        sub = df_summary[df_summary["tau_bound"] == tau_bound].sort_values("N")
        n_arr = sub["N"].to_numpy(dtype=float)
        for metric in (
            "task_a_lrt_correct",
            "task_a_mle_correct",
            "task_b_power_detect",
            "task_b_known_ref_detect",
        ):
            crossing_records.append(
                {
                    "delta_tau": float(cfg.tau_free - tau_bound),
                    "metric": metric,
                    "n_95": _interp_95_crossing(n_arr, sub[metric].to_numpy(dtype=float)),
                }
            )
    pd.DataFrame(crossing_records).to_csv(out_dir / "e2_crossings.csv", index=False)

    return df_raw, df_summary


def _e3_worker(
    cond: dict[str, Any],
    repeat_idx: int,
    seed: np.random.SeedSequence,
    cfg: Config,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    N_sig = int(cond["N"])
    tau_true = cfg.tau_free

    truth_params = {
        "T": float(cond["T_true"]),
        "K": int(cond["K_true"]),
        "t0": float(cond["t0_true"]),
        "sigma_irf": float(cond["sigma_true"]),
    }
    fit_params = {
        "T": float(cond["T_fit"]),
        "K": int(cond["K_fit"]),
        "t0": float(cond["t0_fit"]),
        "sigma_irf": float(cond["sigma_fit"]),
    }

    rho_true = float(cond["rho_true"])
    N_bg_fit = float(cond["rho_fit"]) * N_sig
    counts = sample_decay(tau_true, float(N_sig), rho_true, truth_params, rng)
    res = fit_mle_poisson(
        counts,
        N_bg=N_bg_fit,
        params=fit_params,
        unknown_bg=bool(cond["unknown_bg"]),
    )
    return {
        "sweep": cond["sweep"],
        "label": cond["label"],
        "N": N_sig,
        "repeat": int(repeat_idx),
        "tau_hat": res.tau_hat,
        "sigma_hat": res.sigma_hat,
        "converged": res.converged,
        "hit_bound": res.hit_bound,
    }


def _build_e3_conditions(cfg: Config) -> list[dict[str, Any]]:
    conditions: list[dict[str, Any]] = []

    def add_cond(sweep: str, label: str, **overrides: Any) -> None:
        for N_sig in (100, 1000):
            base = {
                "sweep": sweep,
                "label": label,
                "N": N_sig,
                "T_true": cfg.T,
                "K_true": cfg.K,
                "t0_true": cfg.t0,
                "sigma_true": cfg.sigma_irf,
                "rho_true": cfg.rho,
                "T_fit": cfg.T,
                "K_fit": cfg.K,
                "t0_fit": cfg.t0,
                "sigma_fit": cfg.sigma_irf,
                "rho_fit": cfg.rho,
                "unknown_bg": False,
            }
            base.update(overrides)
            conditions.append(base)

    for s in (0.05, 0.10, 0.20, 0.40):
        add_cond("sigma_irf", f"{s:.2f}", sigma_true=s, sigma_fit=s)
    for r in (0.0, 0.01, 0.05, 0.20):
        add_cond("rho", f"{r:.2f}", rho_true=r, rho_fit=r)
    for s_true in (0.15, 0.25):
        add_cond("misspec_sigma", f"sigma={s_true:.2f}", sigma_true=s_true, sigma_fit=cfg.sigma_irf)
    for t0_true in (1.05, 1.10):
        add_cond("misspec_t0", f"t0={t0_true:.2f}", t0_true=t0_true, t0_fit=cfg.t0)
    for T_val in (12.5, 25.0, 50.0):
        add_cond("window_T", f"{T_val:.1f}", T_true=T_val, T_fit=T_val)
    for K_val in (64, 128, 256, 512):
        add_cond("bins_K", f"{K_val}", K_true=K_val, K_fit=K_val)
    add_cond("unknown_bg", "known_bg", unknown_bg=False)
    add_cond("unknown_bg", "unknown_bg", unknown_bg=True)

    return conditions


def run_e3(
    cfg: Config,
    results_dir: str | Path = "results",
    n_jobs: int = -1,
    repeats: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Experiment E3: robustness sweeps and misspecification checks at N=100, 1000."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    conditions = _build_e3_conditions(cfg)
    root_ss = np.random.SeedSequence([cfg.master_seed, 3])
    cond_seeds = root_ss.spawn(len(conditions))

    all_rows: list[dict[str, Any]] = []
    for cond, c_ss in zip(conditions, cond_seeds):
        rep_seeds = c_ss.spawn(repeats)
        rows = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_e3_worker)(cond, r, rep_seeds[r], cfg) for r in range(repeats)
        )
        all_rows.extend(rows)

    df_raw = pd.DataFrame(all_rows)
    df_raw.to_parquet(out_dir / "e3.parquet", index=False)

    summary_records: list[dict[str, Any]] = []
    for cond in conditions:
        sub = df_raw[
            (df_raw["sweep"] == cond["sweep"])
            & (df_raw["label"] == cond["label"])
            & (df_raw["N"] == cond["N"])
        ]
        valid = sub[sub["converged"] & (~sub["hit_bound"])]
        taus = valid["tau_hat"].to_numpy(dtype=float) if len(valid) > 0 else sub["tau_hat"].to_numpy(dtype=float)
        fit_params = {
            "T": float(cond["T_fit"]),
            "K": int(cond["K_fit"]),
            "t0": float(cond["t0_fit"]),
            "sigma_irf": float(cond["sigma_fit"]),
        }
        N_sig = float(cond["N"])
        crlb = crlb_tau(
            cfg.tau_free,
            N_sig,
            float(cond["rho_true"]) * N_sig,
            fit_params,
            unknown_bg=bool(cond["unknown_bg"]),
        )
        std = float(np.std(taus, ddof=1))
        bias = float(np.mean(taus) - cfg.tau_free)
        summary_records.append(
            {
                "sweep": cond["sweep"],
                "label": cond["label"],
                "N": int(cond["N"]),
                "repeats": int(len(sub)),
                "crlb": crlb,
                "bias": bias,
                "bias_se": std / np.sqrt(max(len(taus), 1)),
                "std": std,
                "std_se": std / np.sqrt(2.0 * max(len(taus) - 1, 1)),
                "rmse": float(np.sqrt(np.mean((taus - cfg.tau_free) ** 2))),
                "failure_rate": float(np.mean((~sub["converged"]) | sub["hit_bound"])),
            }
        )

    df_summary = pd.DataFrame(summary_records)
    df_summary.to_csv(out_dir / "e3_summary.csv", index=False)
    return df_raw, df_summary


def fit_mixture_fraction_mle(
    counts: np.ndarray,
    tau_free: float,
    tau_bound: float,
    N_bg: float,
    params: Any,
) -> float:
    """1D profile MLE for bound-state photon fraction f in [0, 1] with known lifetimes."""
    from scipy.optimize import minimize_scalar

    x = np.asarray(counts, dtype=np.float64)
    T = float(params.T if hasattr(params, "T") else params["T"])
    K = int(params.K if hasattr(params, "K") else params["K"])
    t0 = float(params.t0 if hasattr(params, "t0") else params["t0"])
    sigma_irf = float(params.sigma_irf if hasattr(params, "sigma_irf") else params["sigma_irf"])

    q_f = q_mono(tau_free, T=T, K=K, mu=t0, sigma=sigma_irf)
    q_b = q_mono(tau_bound, T=T, K=K, mu=t0, sigma=sigma_irf)
    total_x = float(np.sum(x))
    pos = x > 0
    x_pos = x[pos]
    bg_bin = N_bg / K

    def nll_prof_f(f: float) -> float:
        q = (1.0 - f) * q_f + f * q_b
        if N_bg <= 0.0:
            N_opt = max(total_x, 1e-6)
        else:
            q_pos = q[pos]

            def grad_n(N_sig: float) -> float:
                return float(1.0 - np.sum(x_pos * q_pos / (N_sig * q_pos + bg_bin)))

            if grad_n(1e-3) >= 0.0:
                N_opt = 1e-3
            else:
                hi = max(total_x * 2.0, 100.0)
                while grad_n(hi) < 0.0 and hi < 1e9:
                    hi *= 4.0
                N_opt = float(brentq(grad_n, 1e-3, hi, xtol=1e-6, rtol=1e-6))

        lam = np.maximum(N_opt * q + bg_bin, 1e-300)
        return float(np.sum(lam) - np.dot(x_pos, np.log(lam[pos])))

    res = minimize_scalar(nll_prof_f, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-4})
    return float(res.x)


def _e4_worker(
    tau_bound: float,
    f_true: float,
    N_sig: int,
    tau_bound_assumed: float,
    repeat_idx: int,
    seed: np.random.SeedSequence,
    cfg: Config,
) -> dict[str, Any]:
    from .simulate import sample_mixture

    rng = np.random.default_rng(seed)
    N_bg = cfg.rho * N_sig
    counts = sample_mixture(f_true, cfg.tau_free, tau_bound, float(N_sig), cfg.rho, cfg, rng)

    f_mle = fit_mixture_fraction_mle(counts, cfg.tau_free, tau_bound_assumed, N_bg, cfg)
    # Simpler estimator: mono-exponential MLE mapped linearly via intensity-weighted mean lifetime
    # tau_mean = (1 - f) * tau_free + f * tau_bound => f = (tau_free - tau_hat) / (tau_free - tau_bound)
    mono_res = fit_mle_poisson(counts, N_bg=N_bg, params=cfg)
    f_cal = float(np.clip((cfg.tau_free - mono_res.tau_hat) / (cfg.tau_free - tau_bound_assumed), 0.0, 1.0))

    return {
        "tau_bound_true": float(tau_bound),
        "tau_bound_assumed": float(tau_bound_assumed),
        "f_true": float(f_true),
        "N": int(N_sig),
        "repeat": int(repeat_idx),
        "f_mle": f_mle,
        "f_cal": f_cal,
    }


def run_e4(
    cfg: Config,
    results_dir: str | Path = "results",
    n_jobs: int = -1,
    repeats: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Experiment E4: two-state occupancy (bound fraction) estimation and misspecification."""
    from .fisher import crlb_mixture_f

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    f_grid = (0.1, 0.3, 0.5, 0.7, 0.9)
    root_ss = np.random.SeedSequence([cfg.master_seed, 4])

    # Nominal runs across (tau_bound, f, N)
    tasks: list[tuple[float, float, int, float]] = []
    for tb in cfg.tau_bound_list:
        for f_val in f_grid:
            for N_sig in cfg.n_sig_grid:
                tasks.append((tb, f_val, int(N_sig), tb))

    task_seeds = root_ss.spawn(len(tasks))
    all_rows: list[dict[str, Any]] = []
    for (tb, f_val, N_sig, tb_ass), t_ss in zip(tasks, task_seeds):
        rep_seeds = t_ss.spawn(repeats)
        rows = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_e4_worker)(tb, f_val, N_sig, tb_ass, r, rep_seeds[r], cfg) for r in range(repeats)
        )
        all_rows.extend(rows)

    df_raw = pd.DataFrame(all_rows)
    df_raw.to_parquet(out_dir / "e4.parquet", index=False)

    summary_records: list[dict[str, Any]] = []
    for tb in cfg.tau_bound_list:
        for f_val in f_grid:
            for N_sig in cfg.n_sig_grid:
                sub = df_raw[
                    (df_raw["tau_bound_true"] == tb)
                    & (df_raw["f_true"] == f_val)
                    & (df_raw["N"] == N_sig)
                ]
                crlb_f = crlb_mixture_f(
                    f_val,
                    float(N_sig),
                    cfg.rho * float(N_sig),
                    cfg,
                    tau_free=cfg.tau_free,
                    tau_bound=tb,
                )
                for col, est_name in (("f_mle", "profile_mle"), ("f_cal", "calibrated_mono")):
                    vals = sub[col].to_numpy(dtype=float)
                    std = float(np.std(vals, ddof=1))
                    summary_records.append(
                        {
                            "tau_bound": float(tb),
                            "f_true": float(f_val),
                            "N": int(N_sig),
                            "estimator": est_name,
                            "repeats": int(len(vals)),
                            "crlb_f": crlb_f,
                            "bias": float(np.mean(vals) - f_val),
                            "std": std,
                            "std_se": std / np.sqrt(2.0 * max(len(vals) - 1, 1)),
                            "rmse": float(np.sqrt(np.mean((vals - f_val) ** 2))),
                        }
                    )
    df_summary = pd.DataFrame(summary_records)
    df_summary.to_csv(out_dir / "e4_summary.csv", index=False)

    # Misspecification: tau_bound mis-known by +/- 0.1 ns at N = 1000 and 3000
    misspec_tasks: list[tuple[float, float, int, float]] = []
    for tb_nom in cfg.tau_bound_list:
        for delta in (-0.1, 0.1):
            for f_val in f_grid:
                for N_sig in (1000, 3000):
                    misspec_tasks.append((tb_nom + delta, f_val, N_sig, tb_nom))

    ms_ss = np.random.SeedSequence([cfg.master_seed, 401]).spawn(len(misspec_tasks))
    ms_rows: list[dict[str, Any]] = []
    for (tb_true, f_val, N_sig, tb_ass), t_ss in zip(misspec_tasks, ms_ss):
        rep_seeds = t_ss.spawn(500)
        rows = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_e4_worker)(tb_true, f_val, N_sig, tb_ass, r, rep_seeds[r], cfg) for r in range(500)
        )
        ms_rows.extend(rows)

    df_ms = pd.DataFrame(ms_rows)
    ms_summary = (
        df_ms.groupby(["tau_bound_assumed", "tau_bound_true", "f_true", "N"], as_index=False)
        .agg(
            bias_mle=("f_mle", lambda s: float(np.mean(s) - df_ms.loc[s.index, "f_true"].iloc[0])),
            std_mle=("f_mle", lambda s: float(np.std(s, ddof=1))),
            bias_cal=("f_cal", lambda s: float(np.mean(s) - df_ms.loc[s.index, "f_true"].iloc[0])),
        )
    )
    ms_summary.to_csv(out_dir / "e4_misspec.csv", index=False)

    return df_raw, df_summary, ms_summary
