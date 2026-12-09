# Claims-to-Evidence Ledger

Every quantitative or qualitative claim in `README.md` maps directly to a verified test, saved results file, or figure below.

| Claim | Evidence (Test / Figure / Results File) |
|---|---|
| EMG forward model matches brute-force numerical convolution within `1e-4` relative error and recovers ideal truncated exponential as $\sigma_{\mathrm{IRF}} \to 0$. | `tests/test_model.py` (`test_q_mono_matches_bruteforce_numerical_convolution`, `test_small_sigma_recovers_ideal_truncated_exponential`) |
| CRLB matches ideal limit $\tau/\sqrt{N}$ within `< 2%` (observed `1.41e-6` relative diff), scales as $N^{-1/2}$, and increases monotonically with $\rho$ and $\sigma_{\mathrm{IRF}}$. | `tests/test_fisher.py`, `NOTES.md` (Stage 2) |
| Poisson MLE approaches CRLB efficiency (`1.008` at $N=1{,}000$, `1.001` at $N=10{,}000$), whereas unweighted LS has ~1.52–1.62× higher SD and Neyman LS is biased at low/moderate counts. | `results/e1_summary.csv`, `figures/fig1_e1_precision.png` |
| At $N=30$, 95% profile-likelihood intervals achieve 94.8% coverage vs. 93.0% for Wald intervals; both converge to nominal 68% and 95% for $N \ge 100$. | `results/e1_coverage.csv`, `figures/fig1b_e1_coverage.png` |
| Distinguishing $\Delta\tau = 0.5$ ns at 95% requires ~817 photons (Task A LRT), ~930 photons (Task B known-ref), and ~2,406 photons/condition (Task B two-sample); for $\Delta\tau = 1.0$ ns: ~180, ~229, and ~512 photons. | `results/e2_summary.csv`, `results/e2_crossings.csv`, `figures/fig2_e2_detectability.png` |
| Misspecifying $t_0$ by +0.05 / +0.10 ns causes +0.057 / +0.110 ns bias at $N=1{,}000$; unknown background increases CRLB SD by ~24% (0.140 to 0.174 ns). | `results/e3_summary.csv`, `figures/fig3_e3_robustness.png` |
| Estimating bound fraction $f=0.5$ to $\sigma_f \le 0.10$ requires ~10,000 photons ($\Delta\tau=0.5$ ns) and ~1,500–3,000 photons ($\Delta\tau=1.0$ ns); $\pm 0.1$ ns $\tau_{\mathrm{bound}}$ misspecification biases $\hat{f}$ by up to $\pm 0.19$. | `results/e4_summary.csv`, `results/e4_misspec.csv`, `figures/fig4_e4_occupancy.png` |
| Fixed 5×5 pooling reduces overall RMSE (0.482 to 0.123 ns) at $\bar{N}=100$ but degrades 4×4 hotspot detection (18.8% vs. 87.5% pixel MLE); Lepski preserves 68.8% hotspot detection with 69.5% post-selection coverage. | `results/e5_metrics.csv`, `figures/fig5_e5_imaging.png` |
| Batched PyTorch Fisher-scoring agrees with SciPy MLE within `2.26e-5` ns max diff (1,000 decays) and runs ~6.1× faster on CPU for 4,096 and 65,536 pixels. | `tests/test_batched_and_allocation.py`, `results/stage9_benchmark.csv`, `NOTES.md` (Stage 9) |
| One-step look-ahead allocation achieves 86.5% threshold accuracy at 3,200 total photons vs. 82.7% for uniform round-robin in the 8-region toy setup. | `results/e6_summary.csv`, `figures/fig6_e6_allocation.png` |
