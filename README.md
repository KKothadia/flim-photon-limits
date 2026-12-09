# flim-photon-limits

A reproducible Python simulation study of **how detected photon count limits quantitative lifetime readout of single-fluorescent-protein (single-FP) FLIM biosensors**, using synthetic time-correlated single photon counting (TCSPC) data with known ground truth.

## Motivation

Single-FP FLIM biosensors built on an mTurquoise2 scaffold exhibit a free-state lifetime near 4.0 ns and reported sensor dynamic ranges of roughly 0.5–1.0 ns (Zhong, Arai & Okada, *Cell Reports Methods*, 2024). Because practical FLIM experiments operate under finite photon budgets, instrument response function (IRF) broadening, background counts, and spatial heterogeneity, this repository quantifies the statistical limits of lifetime estimation, change detection, two-state occupancy readout, and spatial pooling against the Cramér–Rao lower bound (CRLB).

## What This Repository Does and Does Not Do

**What it does:**
- Simulates synthetic Poisson TCSPC histograms convolved with a Gaussian IRF (exponentially modified Gaussian forward model).
- Computes exact Poisson Fisher information matrices and CRLBs for mono-exponential lifetimes (with known or unknown background) and two-state mixtures.
- Benchmarks Poisson maximum likelihood estimation (MLE), unweighted least squares (LS), Neyman LS, and model-calibrated mean-arrival-time estimation.
- Evaluates Wald vs. profile-likelihood confidence interval calibration (E1/E1b), hypothesis discrimination vs. two-sample change detection (E2), robustness and misspecification bias (E3), two-state bound-fraction precision (E4), spatial pooling trade-offs on synthetic 64×64 images (E5), batched PyTorch Fisher-scoring speedup (engineering only), and a toy decision-aware photon allocation policy comparison (E6).

**What it does not do:**
- It does **not** analyze real microscope or laboratory data; all data are synthetic.
- Its default parameters ($T = 25.0$ ns, $K = 256$, $\sigma_{\mathrm{IRF}} = 0.10$ ns, $t_0 = 1.0$ ns, $\rho = 0.02$) are simulation choices, **not** lab hardware settings.
- The PyTorch batched fitter (`src/flimlab/batched.py`) is an engineering speed-up, not a scientific contribution.
- Experiment E6 (`src/flimlab/allocation.py`) is a toy simulation: in real laser-scanning microscopes, photon allocation depends on whether dwell time or laser power can be modulated per region (which is hardware-dependent), and region "importance" is reduced here to a single binary threshold decision.

## Key Distinctions in the Experiments

- **E2 Task A vs. Task B:** Task A tests *known-hypothesis discrimination* (deciding between two known candidate lifetimes $\tau_0 = 4.0$ ns and $\tau_1$). Task B tests *two-sample change detection* (comparing two independent noisy decays with unknown lifetimes via a two-sample $z$-test). Because two-sample comparison combines the variance of both estimates, it requires $\approx \sqrt{2}$ higher precision ($\approx 2\times$ more photons) than comparing against a known reference.
- **E4 Photon fraction vs. molar occupancy:** The mixture parameter $f$ in `q_mixture` is the fraction of *detected photons* originating from the bound state, which differs from molar occupancy whenever the free and bound states have different molecular brightness or quantum yield.

## Figure Gallery

| Figure | Takeaway |
|---|---|
| [fig1_e1_precision.png](file:///figures/fig1_e1_precision.png) | Poisson MLE attains CRLB efficiency ($\mathrm{SD}/\mathrm{CRLB} = 1.008$ at $N = 1{,}000$, $1.001$ at $N = 10{,}000$), whereas unweighted LS has ~1.52–1.62× higher SD and Neyman LS exhibits substantial bias at low-to-moderate counts. |
| [fig1b_e1_coverage.png](file:///figures/fig1b_e1_coverage.png) | At $N = 30$, 95% profile-likelihood intervals achieve 94.8% empirical coverage compared to 93.0% for Wald intervals; both converge to nominal 68% and 95% coverage for $N \ge 100$. |
| [fig2_e2_detectability.png](file:///figures/fig2_e2_detectability.png) | Distinguishing $\Delta\tau = 0.5$ ns at 95% accuracy/power requires ~817 photons in Task A (LRT), ~930 photons in Task B with a known reference, and ~2,406 photons per condition in two-sample Task B (for $\Delta\tau = 1.0$ ns: ~180, ~229, and ~512 photons, respectively). |
| [fig3_e3_robustness.png](file:///figures/fig3_e3_robustness.png) | Misspecifying the IRF offset $t_0$ by +0.05 or +0.10 ns causes direct positive lifetime bias (+0.057 ns and +0.110 ns at $N = 1{,}000$), while unknown background increases CRLB SD by ~24% (0.140 to 0.174 ns at $N = 1{,}000$). |
| [fig4_e4_occupancy.png](file:///figures/fig4_e4_occupancy.png) | Estimating bound-state photon fraction $f = 0.5$ to $\sigma_f \le 0.10$ requires ~10,000 photons when $\Delta\tau = 0.5$ ns and ~1,500–3,000 photons when $\Delta\tau = 1.0$ ns; mis-specifying $\tau_{\mathrm{bound}}$ by $\pm 0.1$ ns biases $\hat{f}$ by up to $\pm 0.19$. |
| [fig5_e5_imaging.png](file:///figures/fig5_e5_imaging.png) | At $\bar{N} = 100$ photons/pixel, fixed 5×5 pooling reduces overall RMSE (0.482 to 0.123 ns) but degrades the 4×4 hotspot (RMSE 0.464 ns, detection 18.8% vs. 87.5% for pixel MLE); Lepski adaptive pooling preserves 68.8% hotspot detection at the cost of lower post-selection interval coverage (69.5% overall). |
| [fig6_e6_allocation.png](file:///figures/fig6_e6_allocation.png) | In the 8-region toy allocation problem, one-step look-ahead reaches 86.5% threshold decision accuracy at 3,200 total photons vs. 82.7% for uniform round-robin allocation. |

## How to Reproduce

Run all tests, experiments, and figure generation from the repository root:

```bash
make all
```

Or run the individual steps directly (with `PYTHONPATH=src` if not installed):

```bash
python -m pytest -v
python scripts/run_experiments.py
python scripts/make_figures.py
```

Figures are regenerated solely from saved results in `results/` via `scripts/make_figures.py`.

## Limitations

- Synthetic data only; no real microscope or laboratory data are used.
- Single-exponential and two-state exponential decay models only.
- Known IRF ($\sigma_{\mathrm{IRF}}, t_0$) and known background ($\rho$) are assumed in the primary analysis.
- No photon pile-up, dead time, or detector non-linearity.
- No photobleaching, sample drift, or motion.
- The 4.0 ns free-state and 3.5 / 3.0 ns bound-state lifetimes are illustrative values, not measured sensor constants.
- Laboratory hardware and commercial analysis software were not consulted.
- All results constitute simulation evidence, not experimental validation.

## References

1. Zhong C, Arai S, Okada Y. Development of fluorescence lifetime biosensors for ATP, cAMP, citrate, and glucose using the mTurquoise2-based platform. *Cell Reports Methods* 2024; 4(11):100902. DOI: `10.1016/j.crmeth.2024.100902`.
2. Bouchet D, Krachmalnicoff V, Izeddin I. Cramér–Rao analysis of lifetime estimations in time-resolved fluorescence microscopy. *Optics Express* 2019; 27(15):21239–21252. Open-source CRLB code: figshare DOI `10.6084/m9.figshare.8332733`.
3. Köllner M, Wolfrum J. How many photons are necessary for fluorescence-lifetime measurements? *Chemical Physics Letters* 1992; 200(1–2):199–204. (Cited by Bouchet et al. 2019.)
4. Recurrent-network lifetime estimation near the CRLB: *Scientific Reports* 2024; DOI: `10.1038/s41598-024-52966-9` (cited as evidence that learned estimators near the bound exist).
