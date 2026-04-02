# Assignment: Stability Fleet Analysis with PIT Transforms on ROAS Posteriors

## Role: R&D Data Scientist at Cassandra

Welcome to your take-home assignment. This exercise evaluates your ability to assess **model stability and posterior calibration** using Probability Integral Transform (PIT) diagnostics on Marketing Mix Model outputs.

---

## Context

At Cassandra, we run MMMs across different configurations, time windows, and client data. A critical question is: **how stable are our ROAS estimates across model specifications?**

If two reasonable model configurations produce wildly different ROAS posteriors for the same channel, we have a stability problem. If posteriors are poorly calibrated (overconfident or miscalibrated), our budget recommendations may be unreliable.

**PIT transforms** provide a principled way to assess posterior calibration. For a well-calibrated posterior, the PIT values should be uniformly distributed. Deviations from uniformity reveal systematic miscalibration.

Your task is to build a **fleet of models**, extract ROAS posteriors, and use PIT-based diagnostics to assess calibration and cross-model stability.

---

## Objective

Build a PR against this repository that implements a **stability fleet analysis** using PIT transforms. Your goal is to:

1. **Install the current project** and verify tests pass
2. **Fit a fleet of MMM models** on `data/monthly_mocha.csv` with meaningful variation (different time windows, adstock types, control specifications, etc.)
3. **Extract ROAS posteriors** from each model in the fleet
4. **Apply PIT transforms** to assess posterior calibration
5. **Compare ROAS stability** across the fleet and identify which channels are stable vs. sensitive
6. **Document your approach** and findings

---

## Technical Requirements

### Fleet Design

Design a fleet of at least 3-5 model configurations with meaningful variation. Examples:

- **Rolling time windows**: Fit on different subsets (e.g., first 40 weeks, last 40 weeks, full dataset)
- **Adstock variation**: Geometric vs. Weibull decay
- **Control specification**: With/without trend and seasonal controls
- **Saturation functions**: Michaelis-Menten vs. logistic

The key is that each configuration should be a *reasonable* model — not intentionally broken.

### PIT Transform Implementation

For each model and channel:

1. Extract the ROAS posterior distribution (samples from the posterior)
2. Compute PIT values: for each holdout observation, evaluate the CDF of the posterior predictive at the observed value
3. Assess uniformity of PIT values using:
   - **PIT histograms**: Should be approximately flat for well-calibrated models
   - **ECDF plots**: PIT ECDF vs. uniform CDF diagonal
   - **KS test**: Kolmogorov-Smirnov test statistic and p-value against U(0,1)

### Stability Metrics

Across the fleet, compute:

- **Cross-model ROAS variance** per channel: How much does the ROAS posterior mean shift across configurations?
- **PIT uniformity scores** per channel per model: Which channels are well-calibrated?
- **Sensitivity ranking**: Rank channels from most stable to most specification-sensitive

### Implementation Notes

- Use the existing `PymcModel` class and `production_fleet()` method (see `poseidon_script.py` and `README.md` for examples)
- ROAS posteriors can be extracted from the fitted model's posterior samples
- Target: `subscriptions` column in `monthly_mocha.csv`
- Media channels: `meta_spend`, `google_spend`, `snapchat_spend`, `tiktok_spend`, `moloco_spend`, `liveintent_spend`, `roku_spend`, `beehiiv_spend`, `amazon_spend`
- The README already shows 5 model configurations and their comparison — use that as a starting point

---

## Code Style Rules

**Do NOT lint, auto-format, or reformat any existing files in the repo.** Only add your own code and `assignment-gonzalo.md`. This keeps diffs clean and makes it easy to see exactly what was added during review. If your editor auto-formats on save, disable it for this repo.

---

## Deliverables

1. **Code**: New branch `gonzalo/pit-stability-analysis` with all implementation
2. **This document updated**: Replace this section with your actual approach, methodology, and findings
3. **Visualizations** (saved in `plots/` or embedded in a notebook):
   - PIT histograms for each channel across the fleet
   - ECDF plots comparing PIT distributions to uniform
   - Heatmap of KS test p-values (channels x models)
   - Cross-model ROAS comparison (violin plots or ridgeline plots showing posterior overlap)
   - Sensitivity ranking chart
4. **Fleet summary table**: Model configurations, convergence diagnostics, and fit metrics
5. **Stability report**: Which channels are robust? Which are fragile? What drives the instability?

---

## Evaluation Criteria

| Criterion | Weight | What we're looking for |
|-----------|--------|----------------------|
| **Correct PIT transform implementation** | 25% | Proper CDF evaluation, correct interpretation of uniformity, statistically sound |
| **Fleet design** | 20% | Meaningful variation that tests real modeling choices, not trivial differences |
| **Diagnostic quality** | 20% | Clear PIT histograms, ECDF plots, KS statistics — properly labeled and interpreted |
| **Interpretation and actionable insights** | 20% | Which channels are stable? Why? What should Cassandra do about unstable channels? |
| **Code quality and reproducibility** | 15% | Clean code, docstrings on key functions, runs end-to-end from a fresh clone |

---

## Hints

- The README already has 5 models fitted — study their configurations and results for inspiration
- PIT is conceptually simple: if Y ~ F, then F(Y) ~ Uniform(0,1). The challenge is applying this correctly to posterior predictive distributions
- For ROAS, you may need to derive it from the model parameters (beta * adstock * saturation chain) rather than having it directly
- Small dataset (62 weeks) means posteriors may be wide — this is fine and actually makes stability analysis more interesting
- Consider using `arviz` for posterior extraction and diagnostics
- SciPy's `kstest` can do the KS test against a uniform distribution

---

## Submission

1. Push your branch `gonzalo/pit-stability-analysis` to this repo
2. Open a Pull Request targeting `main`
3. PR description should include a summary of your approach and key findings
4. The PR will be reviewed by the Chief Scientist

---

Good luck! We're looking for rigorous statistical thinking and clear communication of uncertainty.

*-- Cassandra R&D Team*
