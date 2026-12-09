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


def plot_e3(
    df_summary: pd.DataFrame,
    out_dir: str | Path = "figures",
) -> None:
    """Generate Figure 3: robustness sweeps and misspecification checks at N=100, 1000."""
    out_path = Path(out_dir)
    sweeps = [
        ("sigma_irf", "IRF width $\\sigma_{\\mathrm{IRF}}$ (ns)"),
        ("rho", "Background ratio $\\rho$"),
        ("window_T", "Window $T$ (ns)"),
        ("bins_K", "Number of bins $K$"),
        ("misspec_sigma", "Misspecified $\\sigma_{\\mathrm{IRF}}$ (fit=0.10)"),
        ("misspec_t0", "Misspecified $t_0$ (fit=1.00)"),
        ("unknown_bg", "Known vs. unknown bg"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.2), constrained_layout=True)
    axes_flat = axes.ravel()

    colors_n = {100: PALETTE["ls_neyman"], 1000: PALETTE["mle"]}
    for idx, (sw_name, title) in enumerate(sweeps):
        ax = axes_flat[idx]
        sub_sw = df_summary[df_summary["sweep"] == sw_name]
        labels = list(dict.fromkeys(sub_sw["label"].tolist()))
        x_pos = np.arange(len(labels))
        width = 0.35

        for j, N_val in enumerate((100, 1000)):
            sub_n = sub_sw[sub_sw["N"] == N_val].set_index("label").reindex(labels)
            offset = (j - 0.5) * width
            if sw_name in ("misspec_sigma", "misspec_t0"):
                # Show bias with +/- SD error bar for misspecification
                y = sub_n["bias"].to_numpy()
                se = sub_n["bias_se"].to_numpy()
                ax.bar(x_pos + offset, y, width=width, color=colors_n[N_val], yerr=1.96 * se, capsize=3, label=f"N={N_val}")
                ax.axhline(0.0, color="0.3", ls="--", lw=1.0)
                ax.set_ylabel("Bias (ns)")
            else:
                y = sub_n["std"].to_numpy()
                se = sub_n["std_se"].to_numpy()
                crlb = sub_n["crlb"].to_numpy()
                ax.bar(x_pos + offset, y, width=width, color=colors_n[N_val], yerr=1.96 * se, capsize=3, label=f"N={N_val} SD")
                ax.plot(x_pos + offset, crlb, "k_", ms=10, mew=2.0, label=f"N={N_val} CRLB" if idx == 0 else None)
                ax.set_ylabel("SD $\\sigma(\\hat{\\tau})$ (ns)")

        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9.5)
        ax.grid(True, axis="y", alpha=0.25)

    axes_flat[0].legend(frameon=False, fontsize=7.5)
    axes_flat[-1].axis("off")
    r_rep = int(df_summary["repeats"].iloc[0])
    fig.suptitle(f"Experiment E3: Robustness sweeps and misspecification bias ($R = {r_rep}$, 95% MC error bars)", fontsize=11)
    _save_fig(fig, out_path, "fig3_e3_robustness")


def plot_e4(
    df_summary: pd.DataFrame,
    df_misspec: pd.DataFrame | None = None,
    out_dir: str | Path = "figures",
) -> None:
    """Generate Figure 4: two-state occupancy precision vs N and misspecification bias."""
    out_path = Path(out_dir)
    tb_vals = sorted(df_summary["tau_bound"].unique(), reverse=True)
    n_cols = len(tb_vals) + (1 if df_misspec is not None else 0)
    fig, axes = plt.subplots(1, n_cols, figsize=(5.2 * n_cols, 4.5), constrained_layout=True)
    if n_cols == 1:
        axes = [axes]

    f_colors = ["#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7"]
    f_grid = sorted(df_summary["f_true"].unique())

    for ax, tb in zip(axes[: len(tb_vals)], tb_vals):
        sub_tb = df_summary[(df_summary["tau_bound"] == tb) & (df_summary["estimator"] == "profile_mle")]
        for f_val, col in zip(f_grid, f_colors):
            sub = sub_tb[np.isclose(sub_tb["f_true"], f_val)].sort_values("N")
            x = sub["N"].to_numpy()
            y = sub["std"].to_numpy()
            crlb = sub["crlb_f"].to_numpy()
            ax.loglog(x, y, "o-", color=col, lw=1.6, ms=4.5, label=f"$f={f_val:.1f}$")
            ax.loglog(x, crlb, "--", color=col, lw=1.1, alpha=0.8)
        ax.axhline(0.10, color="0.3", ls="-.", lw=1.2, label="$\\sigma_f = 0.10$")
        ax.set_xlabel("Expected signal photons $N_{\\mathrm{sig}}$")
        ax.set_ylabel("Bound-fraction SD $\\sigma(\\hat{f})$")
        ax.set_title(f"$\\tau_{{\\mathrm{{bound}}}} = {tb:.1f}$ ns ($\\Delta\\tau = {4.0 - tb:.1f}$ ns)")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)

    if df_misspec is not None:
        ax = axes[-1]
        sub_ms = df_misspec[df_misspec["N"] == 1000]
        for tb_nom in tb_vals:
            for delta, ls in ((-0.1, "-"), (0.1, "--")):
                sub = sub_ms[
                    np.isclose(sub_ms["tau_bound_assumed"], tb_nom)
                    & np.isclose(sub_ms["tau_bound_true"], tb_nom + delta)
                ].sort_values("f_true")
                ax.plot(
                    sub["f_true"],
                    sub["bias_mle"],
                    marker="o",
                    ls=ls,
                    lw=1.6,
                    label=f"ass. {tb_nom:.1f}, true {tb_nom + delta:.1f}",
                )
        ax.axhline(0.0, color="0.3", ls=":", lw=1.1)
        ax.set_xlabel("True bound-state photon fraction $f$")
        ax.set_ylabel("Bias $\\mathbb{E}[\\hat{f}] - f_{\\mathrm{true}}$")
        ax.set_title("Misspecification bias ($\\pm 0.1$ ns, $N=1000$)")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=7.5)

    r_rep = int(df_summary["repeats"].iloc[0])
    fig.suptitle(f"Experiment E4: Two-state occupancy precision and misspecification ($R = {r_rep}$)", fontsize=11)
    _save_fig(fig, out_path, "fig4_e4_occupancy")


def plot_e5(
    df_metrics: pd.DataFrame,
    maps_n100: dict[str, np.ndarray],
    out_dir: str | Path = "figures",
) -> None:
    """Generate Figure 5: synthetic FLIM image maps, uncertainty, region bars, and RMSE vs N."""
    out_path = Path(out_dir)
    fig = plt.figure(figsize=(15.5, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 5)

    # Row 1: (a) true tau map + (b) M1, M2(3x3), M2(5x5), M3(Lepski)
    map_specs = [
        ("tau_true", "(a) Ground truth $\\tau$ (ns)"),
        ("M1_pixel_tau", "(b1) M1: Per-pixel MLE"),
        ("M2_pool3x3_tau", "(b2) M2: Fixed 3x3 pool"),
        ("M2_pool5x5_tau", "(b3) M2: Fixed 5x5 pool"),
        ("M3_lepski_tau", "(b4) M3: Adaptive Lepski"),
    ]
    for col_idx, (key, title) in enumerate(map_specs):
        ax = fig.add_subplot(gs[0, col_idx])
        im = ax.imshow(maps_n100[key], vmin=2.8, vmax=4.3, cmap="viridis")
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        if col_idx == 4:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="$\\tau$ (ns)")

    # Row 2, cols 0-1: (c) uncertainty maps for M1 and M3
    for col_idx, (key, title) in enumerate(
        [
            ("M1_pixel_sigma", "(c1) M1 uncertainty $\\hat{\\sigma}$ (ns)"),
            ("M3_lepski_sigma", "(c2) M3 Lepski $\\hat{\\sigma}$ (ns)"),
        ]
    ):
        ax = fig.add_subplot(gs[1, col_idx])
        im = ax.imshow(maps_n100[key], vmin=0.0, vmax=0.7, cmap="magma")
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        if col_idx == 1:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="$\\hat{\\sigma}$ (ns)")

    # Row 2, cols 2-3: (d) region-wise RMSE bars at mean N=100
    ax_bar = fig.add_subplot(gs[1, 2:4])
    sub100 = df_metrics[df_metrics["mean_photons"] == 100.0]
    regions = ["flat", "edge_band", "gradient", "hotspot"]
    methods = ["M1_pixel", "M2_pool3x3", "M2_pool5x5", "M3_lepski"]
    m_labels = ["M1 pixel", "M2 3x3", "M2 5x5", "M3 Lepski"]
    m_colors = [PALETTE["mle"], PALETTE["ls"], PALETTE["ls_neyman"], PALETTE["mean_arrival"]]
    x = np.arange(len(regions))
    w = 0.2
    for j, (m_name, lbl, col) in enumerate(zip(methods, m_labels, m_colors)):
        vals = [float(sub100[(sub100["method"] == m_name) & (sub100["region"] == r)]["rmse"].iloc[0]) for r in regions]
        ax_bar.bar(x + (j - 1.5) * w, vals, width=w, color=col, label=lbl)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(["Flat", "Edge band", "Gradient", "Hotspot"])
    ax_bar.set_ylabel("RMSE (ns)")
    ax_bar.set_title("(d) Region-wise RMSE at $\\bar{N}=100$")
    ax_bar.grid(True, axis="y", alpha=0.25)
    ax_bar.legend(frameon=False, fontsize=8)

    # Row 2, col 4: (e) overall RMSE vs mean photons per pixel
    ax_line = fig.add_subplot(gs[1, 4])
    sub_ov = df_metrics[df_metrics["region"] == "overall"]
    for m_name, lbl, col in zip(methods, m_labels, m_colors):
        s = sub_ov[sub_ov["method"] == m_name].sort_values("mean_photons")
        ax_line.plot(s["mean_photons"], s["rmse"], "o-", color=col, lw=1.6, label=lbl)
    ax_line.set_xlabel("Mean photons/pixel $\\bar{N}$")
    ax_line.set_ylabel("Overall RMSE (ns)")
    ax_line.set_title("(e) Overall RMSE vs. $\\bar{N}$")
    ax_line.grid(True, alpha=0.25)

    fig.suptitle("Experiment E5: Spatial pooling trade-offs on synthetic 64x64 FLIM image ($\\bar{N}=100$ shown in maps)", fontsize=11)
    _save_fig(fig, out_path, "fig5_e5_imaging")


def plot_e6(
    df_summary: pd.DataFrame,
    out_dir: str | Path = "figures",
) -> None:
    """Generate Figure 6: decision-aware photon allocation accuracy vs total budget."""
    out_path = Path(out_dir)
    fig, ax = plt.subplots(figsize=(7.0, 4.6), constrained_layout=True)

    policy_styles = [
        ("uniform", "Uniform round-robin", PALETTE["crlb"], "--"),
        ("max_variance", "Largest posterior variance", PALETTE["ls"], "-."),
        ("max_misclass", "Largest misclass. prob.", PALETTE["mean_arrival"], "-"),
        ("lookahead", "One-step look-ahead", PALETTE["mle"], "-"),
    ]
    for pol, lbl, col, ls in policy_styles:
        sub = df_summary[df_summary["policy"] == pol].sort_values("budget")
        x = sub["budget"].to_numpy()
        y = sub["accuracy"].to_numpy()
        se = sub["accuracy_se"].to_numpy()
        ax.plot(x, y, marker="o", ls=ls, color=col, lw=1.8, ms=5, label=lbl)
        ax.fill_between(x, y - 1.96 * se, y + 1.96 * se, color=col, alpha=0.14)

    n_trials = int(df_summary["trials"].iloc[0])
    ax.set_xlabel("Total photon budget $N_{\\mathrm{total}}$ ($M = 8$ regions, batch $= 50$)")
    ax.set_ylabel("Threshold decision accuracy ($\\tau_r < 3.75$ ns)")
    ax.set_title(f"Experiment E6: Decision-aware photon allocation toy ($n = {n_trials}$ trials, 95% MC bands)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    _save_fig(fig, out_path, "fig6_e6_allocation")
