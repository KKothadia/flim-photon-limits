"""Run all configured experiments and save results to results/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flimlab.allocation import run_e6
from flimlab.batched import benchmark_batched_vs_scipy
from flimlab.config import load_config
from flimlab.experiments import run_e1, run_e2, run_e3, run_e4
from flimlab.imaging import run_e5


def main() -> None:
    parser = argparse.ArgumentParser(description="Run flim-photon-limits experiments.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--results-dir", type=str, default="results", help="Output directory.")
    parser.add_argument(
        "--only",
        nargs="+",
        default=["e1", "e2", "e3", "e4", "e5", "e6", "bench"],
        help="Subset of experiments to run (e.g., e1 e2 e3 e4 e5 e6 bench).",
    )
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel workers for joblib.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    targets = {t.lower() for t in args.only}

    if "e1" in targets:
        print("Running Experiment E1 (precision vs photon count)...")
        _, df_e1, df_cov = run_e1(cfg, results_dir=args.results_dir, n_jobs=args.n_jobs)
        mle_sub = df_e1[df_e1["estimator"] == "mle"].sort_values("N")
        print(mle_sub[["N", "std", "crlb", "efficiency", "bias", "failure_rate"]].to_string(index=False))
        print(df_cov[["N", "wald_68", "profile_68", "wald_95", "profile_95"]].to_string(index=False))

    if "e2" in targets:
        print("\nRunning Experiment E2 (detectability of 0.5 and 1.0 ns changes)...")
        _, df_e2 = run_e2(cfg, results_dir=args.results_dir, n_jobs=args.n_jobs)
        print(
            df_e2[
                [
                    "delta_tau",
                    "N",
                    "task_a_lrt_correct",
                    "task_a_mle_correct",
                    "task_b_known_ref_detect",
                    "task_b_power_detect",
                    "task_b_fpr_detect",
                ]
            ].to_string(index=False)
        )

    if "e3" in targets:
        print("\nRunning Experiment E3 (robustness sweeps)...")
        _, df_e3 = run_e3(cfg, results_dir=args.results_dir, n_jobs=args.n_jobs)
        print(df_e3[["sweep", "label", "N", "bias", "std", "crlb"]].to_string(index=False))

    if "e4" in targets:
        print("\nRunning Experiment E4 (two-state occupancy)...")
        _, df_e4, df_ms = run_e4(cfg, results_dir=args.results_dir, n_jobs=args.n_jobs)
        print(df_e4[df_e4["estimator"] == "profile_mle"][["tau_bound", "f_true", "N", "std", "crlb_f"]].head(12).to_string(index=False))
        print(df_ms.head(10).to_string(index=False))

    if "e5" in targets:
        print("\nRunning Experiment E5 (spatial pooling on 64x64 image)...")
        df_e5, _ = run_e5(cfg, results_dir=args.results_dir, n_jobs=args.n_jobs)
        print(df_e5[df_e5["mean_photons"] == 100.0].to_string(index=False))

    if "e6" in targets:
        print("\nRunning Experiment E6 (decision-aware photon allocation)...")
        _, df_e6 = run_e6(cfg, results_dir=args.results_dir, n_jobs=args.n_jobs)
        print(df_e6.to_string(index=False))

    if "bench" in targets:
        import pandas as pd

        print("\nRunning Stage 9 batched PyTorch vs SciPy benchmark...")
        bench_rows = benchmark_batched_vs_scipy(cfg)
        df_b = pd.DataFrame(bench_rows)
        df_b.to_csv(Path(args.results_dir) / "stage9_benchmark.csv", index=False)
        print(df_b.to_string(index=False))


if __name__ == "__main__":
    main()
