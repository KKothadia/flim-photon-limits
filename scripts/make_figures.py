"""Regenerate all figures from saved results in results/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flimlab.plotting import plot_e1, plot_e1_coverage, plot_e2, plot_e3, plot_e4, plot_e5, plot_e6


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures from saved results.")
    parser.add_argument("--results-dir", type=str, default="results", help="Input results directory.")
    parser.add_argument("--figures-dir", type=str, default="figures", help="Output figures directory.")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    fig_dir = Path(args.figures_dir)

    if (res_dir / "e1_summary.csv").exists():
        plot_e1(pd.read_csv(res_dir / "e1_summary.csv"), out_dir=fig_dir)
        print("Saved fig1_e1_precision (.png/.svg)")
    if (res_dir / "e1_coverage.csv").exists():
        plot_e1_coverage(pd.read_csv(res_dir / "e1_coverage.csv"), out_dir=fig_dir)
        print("Saved fig1b_e1_coverage (.png/.svg)")
    if (res_dir / "e2_summary.csv").exists():
        crossings = pd.read_csv(res_dir / "e2_crossings.csv") if (res_dir / "e2_crossings.csv").exists() else None
        plot_e2(pd.read_csv(res_dir / "e2_summary.csv"), df_crossings=crossings, out_dir=fig_dir)
        print("Saved fig2_e2_detectability (.png/.svg)")
    if (res_dir / "e3_summary.csv").exists():
        plot_e3(pd.read_csv(res_dir / "e3_summary.csv"), out_dir=fig_dir)
        print("Saved fig3_e3_robustness (.png/.svg)")
    if (res_dir / "e4_summary.csv").exists():
        df_ms = pd.read_csv(res_dir / "e4_misspec.csv") if (res_dir / "e4_misspec.csv").exists() else None
        plot_e4(pd.read_csv(res_dir / "e4_summary.csv"), df_misspec=df_ms, out_dir=fig_dir)
        print("Saved fig4_e4_occupancy (.png/.svg)")
    if (res_dir / "e5_metrics.csv").exists() and (res_dir / "e5_maps_n100.npz").exists():
        maps = dict(np.load(res_dir / "e5_maps_n100.npz", allow_pickle=True))
        plot_e5(pd.read_csv(res_dir / "e5_metrics.csv"), maps_n100=maps, out_dir=fig_dir)
        print("Saved fig5_e5_imaging (.png/.svg)")
    if (res_dir / "e6_summary.csv").exists():
        plot_e6(pd.read_csv(res_dir / "e6_summary.csv"), out_dir=fig_dir)
        print("Saved fig6_e6_allocation (.png/.svg)")


if __name__ == "__main__":
    main()
