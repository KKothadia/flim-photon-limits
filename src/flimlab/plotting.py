"""Plotting utilities for flimlab (Figures 1-6).

Uses the Okabe-Ito color-blind-safe palette and saves both PNG (200 dpi) and SVG.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Okabe-Ito color-blind-safe palette
PALETTE = {
    "mle": "#0072B2",          # blue
    "mean_arrival": "#009E73", # bluish green
    "ls": "#E69F00",           # orange
    "ls_neyman": "#D55E00",    # vermilion
    "crlb": "#000000",         # black
    "accent1": "#CC79A7",      # reddish purple
    "accent2": "#56B4E9",      # sky blue
    "accent3": "#F0E442",      # yellow
}

ESTIMATOR_LABELS = {
    "mle": "Poisson MLE",
    "mean_arrival": "Mean arrival time",
    "ls": "Unweighted LS",
    "ls_neyman": "Neyman LS",
}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_e1(
    df_summary: pd.DataFrame,
    out_dir: str | Path = "figures",
) -> None:
    """Generate Figure 1: std, bias, and efficiency vs N for each estimator."""
    out_path = Path(out_dir)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), constrained_layout=True)

    n_vals = np.sort(df_summary["N"].unique())
    crlb_vals = (
        df_summary[df_summary["estimator"] == "mle"]
        .sort_values("N")["crlb"]
        .to_numpy()
    )

    # Panel A: log-log std vs N
    ax = axes[0]
    ax.loglog(n_vals, crlb_vals, "--", color=PALETTE["crlb"], lw=2.0, label="CRLB")
    for est in ("mle", "mean_arrival", "ls", "ls_neyman"):
        sub = df_summary[df_summary["estimator"] == est].sort_values("N")
        x = sub["N"].to_numpy()
        y = sub["std"].to_numpy()
        se = sub["std_se"].to_numpy()
        ax.loglog(x, y, "o-", color=PALETTE[est], label=ESTIMATOR_LABELS[est], lw=1.6, ms=5)
        ax.fill_between(x, np.maximum(y - 1.96 * se, 1e-4), y + 1.96 * se, color=PALETTE[est], alpha=0.15)
    ax.set_xlabel("Expected signal photons $N_{\\mathrm{sig}}$")
    ax.set_ylabel("Estimator SD $\\sigma(\\hat{\\tau})$ (ns)")
    ax.set_title("(a) Precision vs. photon count")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)

    # Panel B: Bias vs N
    ax = axes[1]
    ax.axhline(0.0, color="0.4", ls=":", lw=1.2)
    for est in ("mle", "mean_arrival", "ls", "ls_neyman"):
        sub = df_summary[df_summary["estimator"] == est].sort_values("N")
        x = sub["N"].to_numpy()
        y = sub["bias"].to_numpy()
        se = sub["std"].to_numpy() / np.sqrt(sub["repeats"].to_numpy())
        ax.semilogx(x, y, "o-", color=PALETTE[est], label=ESTIMATOR_LABELS[est], lw=1.6, ms=5)
        ax.fill_between(x, y - 1.96 * se, y + 1.96 * se, color=PALETTE[est], alpha=0.15)
    ax.set_xlabel("Expected signal photons $N_{\\mathrm{sig}}$")
    ax.set_ylabel("Bias $\\mathbb{E}[\\hat{\\tau}] - \\tau_{\\mathrm{true}}$ (ns)")
    ax.set_title("(b) Bias vs. photon count")
    ax.grid(True, which="both", alpha=0.25)

    # Panel C: Efficiency = std / CRLB vs N
    ax = axes[2]
    ax.axhline(1.0, color=PALETTE["crlb"], ls="--", lw=1.5, label="CRLB (1.0)")
    for est in ("mle", "mean_arrival", "ls", "ls_neyman"):
        sub = df_summary[df_summary["estimator"] == est].sort_values("N")
        x = sub["N"].to_numpy()
        eff = sub["efficiency"].to_numpy()
        eff_se = sub["std_se"].to_numpy() / sub["crlb"].to_numpy()
        ax.semilogx(x, eff, "o-", color=PALETTE[est], label=ESTIMATOR_LABELS[est], lw=1.6, ms=5)
        ax.fill_between(x, eff - 1.96 * eff_se, eff + 1.96 * eff_se, color=PALETTE[est], alpha=0.15)
    ax.set_xlabel("Expected signal photons $N_{\\mathrm{sig}}$")
    ax.set_ylabel("Relative SD (SD / CRLB)")
    ax.set_title("(c) Efficiency vs. photon count")
    ax.set_ylim(bottom=0.8)
    ax.grid(True, which="both", alpha=0.25)

    r_min = int(df_summary["repeats"].min())
    r_max = int(df_summary["repeats"].max())
    fig.suptitle(
        f"Experiment E1: Mono-exponential lifetime precision ($\\tau = 4.0$ ns, $R = {r_min}$–${r_max}$, 95% MC bands)",
        fontsize=11,
    )
    _save_fig(fig, out_path, "fig1_e1_precision")


def plot_e1_coverage(
    df_cov: pd.DataFrame,
    out_dir: str | Path = "figures",
) -> None:
    """Generate Figure 1b: empirical coverage vs N for Wald and profile-likelihood intervals."""
    out_path = Path(out_dir)
    sub = df_cov.sort_values("N")
    x = sub["N"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True, sharey=False)

    for ax, level, w_col, p_col, target in [
        (axes[0], "68%", "wald_68", "profile_68", 0.6827),
        (axes[1], "95%", "wald_95", "profile_95", 0.95),
    ]:
        ax.axhline(target, color="0.3", ls="--", lw=1.4, label=f"Nominal ({level})")
        for col, lbl, col_hex in [
            (w_col, "Wald (Fisher)", PALETTE["ls"]),
            (p_col, "Profile likelihood", PALETTE["mle"]),
        ]:
            y = sub[col].to_numpy()
            se = sub[f"{col}_se"].to_numpy()
            ax.semilogx(x, y, "o-", color=col_hex, label=lbl, lw=1.8, ms=5)
            ax.fill_between(x, y - 1.96 * se, y + 1.96 * se, color=col_hex, alpha=0.18)
        ax.set_xlabel("Expected signal photons $N_{\\mathrm{sig}}$")
        ax.set_ylabel("Empirical coverage")
        ax.set_title(f"Nominal {level} interval coverage")
        ax.set_ylim(max(0.4, target - 0.2), 1.02)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(frameon=False, fontsize=9)

    r_prof = int(sub["repeats_profile"].iloc[0])
    fig.suptitle(
        f"Experiment E1b: Wald vs. profile-likelihood interval calibration ($R = {r_prof}$, 95% MC bands)",
        fontsize=11,
    )
    _save_fig(fig, out_path, "fig1b_e1_coverage")


def plot_e2(
    df_summary: pd.DataFrame,
    df_crossings: pd.DataFrame | None = None,
    out_dir: str | Path = "figures",
) -> None:
    """Generate Figure 2: detectability of 0.5 ns and 1.0 ns lifetime changes."""
    out_path = Path(out_dir)
    deltas = sorted(df_summary["delta_tau"].unique())
    fig, axes = plt.subplots(1, len(deltas), figsize=(6.2 * len(deltas), 4.8), constrained_layout=True, sharey=True)
    if len(deltas) == 1:
        axes = [axes]

    for ax, d_tau in zip(axes, deltas):
        sub = df_summary[np.isclose(df_summary["delta_tau"], d_tau)].sort_values("N")
        x = sub["N"].to_numpy()

        series = [
            ("task_a_lrt_correct", "Task A: LRT (known $\\tau_0, \\tau_1$)", PALETTE["mle"], "-", "theory_task_a"),
            ("task_a_mle_correct", "Task A: MLE midpoint", PALETTE["accent2"], "--", None),
            ("task_b_known_ref_detect", "Task B: Known-ref ($\\alpha=0.05$)", PALETTE["mean_arrival"], "-", "theory_task_b_known_ref"),
            ("task_b_power_detect", "Task B: Two-sample ($\\alpha=0.05$)", PALETTE["ls_neyman"], "-", "theory_task_b"),
        ]
        for col, lbl, c_hex, ls, th_col in series:
            y = sub[col].to_numpy()
            se = sub[f"{col}_se"].to_numpy()
            ax.semilogx(x, y, marker="o", ls=ls, color=c_hex, label=lbl, lw=1.7, ms=5)
            ax.fill_between(x, np.clip(y - 1.96 * se, 0, 1), np.clip(y + 1.96 * se, 0, 1), color=c_hex, alpha=0.14)
            if th_col is not None:
                ax.semilogx(x, sub[th_col].to_numpy(), ":", color=c_hex, lw=1.3, alpha=0.85)

        # Dummy line for Gaussian approximation legend entry
        ax.plot([], [], ":", color="0.3", lw=1.4, label="Gaussian approximation (CRLB)")
        ax.axhline(0.95, color="0.35", ls="-.", lw=1.1, label="95% threshold")

        # Mark 95% crossings if provided
        if df_crossings is not None:
            c_sub = df_crossings[np.isclose(df_crossings["delta_tau"], d_tau)]
            for _, row in c_sub.iterrows():
                n95 = row["n_95"]
                if np.isfinite(n95) and row["metric"] in ("task_a_lrt_correct", "task_b_power_detect", "task_b_known_ref_detect"):
                    ax.plot(n95, 0.95, "kd", ms=6, zorder=5)

        # Also plot FPR for Task B
        fpr = sub["task_b_fpr_detect"].to_numpy()
        ax.semilogx(x, fpr, "s--", color=PALETTE["accent1"], lw=1.2, ms=4, label="Task B: Null FPR ($\\Delta\\tau=0$)")

        ax.set_xlabel("Expected signal photons per condition $N_{\\mathrm{sig}}$")
        ax.set_title(f"$\\Delta\\tau = {d_tau:.1f}$ ns ($\\tau_0=4.0$ vs. $\\tau_1={4.0 - d_tau:.1f}$ ns)")
        ax.set_ylim(-0.02, 1.04)
        ax.grid(True, which="both", alpha=0.25)

    axes[0].set_ylabel("Balanced accuracy (Task A) / Power & FPR (Task B)")
    axes[-1].legend(frameon=False, fontsize=7.8, loc="center right")
    r_min = int(df_summary["repeats"].min())
    r_max = int(df_summary["repeats"].max())
    fig.suptitle(
        f"Experiment E2: Lifetime change detectability ($R = {r_min}$–${r_max}$, 95% MC bands)",
        fontsize=11,
    )
    _save_fig(fig, out_path, "fig2_e2_detectability")
