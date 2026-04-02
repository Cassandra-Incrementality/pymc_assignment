# Assignment: Seasonal Gaussian Processes for Time-Varying Media Effects

## Role: R&D Data Scientist at Cassandra

Welcome to your take-home assignment. This exercise evaluates your ability to extend a Marketing Mix Model with **time-varying parameters** using Gaussian Process priors in PyMC.

---

## Context

Traditional MMM assumes static media coefficients — a dollar of spend on Meta has the same effect in January as in July. In reality, media effectiveness varies over time due to:

- **Seasonality**: Consumer behavior shifts (holiday shopping, summer slowdowns)
- **Market dynamics**: Competitive pressure, category trends
- **Creative fatigue / refresh cycles**: Ad performance decays and recovers

Your task is to model this variation using **Gaussian Processes** with seasonal kernel structures.

---

## Objective

Build a PR against this repository that implements **time-varying media coefficients via seasonal GPs** in the `PymcModel` class (or as a standalone extension). Your goal is to:

1. **Install the current project** and verify tests pass
2. **Fit a baseline static model** on `data/monthly_mocha.csv` (see `poseidon_script.py` for guidance on model setup)
3. **Implement seasonal GP priors** on media channel coefficients to capture time-varying effects
4. **Compare the GP model against the static baseline** with clear metrics and visualizations
5. **Document your approach** and findings

---

## Technical Requirements

### GP Kernel Design

Your GP implementation should address:

- **Periodic component**: Use a `Periodic` kernel (or `ExpQuad` with periodic features) to capture recurring seasonal patterns. Justify your choice of period (e.g., quarterly, annual)
- **Smoothness component**: Combine with an `RBF`/`ExpQuad` kernel to control how smoothly coefficients evolve between seasonal peaks
- **Composite kernel**: The product or sum of periodic + smoothness kernels should produce interpretable time-varying coefficients

### Model Specification

- Apply the GP prior to **at least one media channel's beta coefficient** (more channels welcome but not required — computational cost matters)
- The GP should output a time-varying multiplier or coefficient that modulates the channel's contribution at each time step
- Ensure the model remains identifiable: the GP should capture *relative* variation, not absorb the entire channel effect

### Implementation Notes

- Use `pymc.gp` module (HSGP approximation recommended for efficiency)
- The existing `PymcModel` uses PyMC-Marketing under the hood — you may extend the class or build a parallel implementation
- Target: `subscriptions` column in `monthly_mocha.csv`
- Media channels: `meta_spend`, `google_spend`, `snapchat_spend`, `tiktok_spend`, `moloco_spend`, `liveintent_spend`, `roku_spend`, `beehiiv_spend`, `amazon_spend`

---

## Deliverables

1. **Code**: New branch `kunal/seasonal-gps` with all implementation
2. **This document updated**: Replace this section with your actual approach, methodology, and findings
3. **Visualizations** (saved in `plots/` or embedded in a notebook):
   - Time-varying coefficient posterior for at least one channel (mean + credible interval)
   - Seasonal decomposition of the GP (showing the periodic structure)
   - Baseline vs GP model: predicted vs actual comparison
   - Contribution analysis: how channel attribution changes over time with GP vs static
4. **Model diagnostics**: R-hat, ESS, divergence counts, trace plots
5. **Comparison table**: Static baseline vs GP model on CRPS, MAPE, and any other relevant metrics

---

## Evaluation Criteria

| Criterion | Weight | What we're looking for |
|-----------|--------|----------------------|
| **Correct GP kernel specification** | 25% | Appropriate periodic + smoothness kernel, justified hyperprior choices, identifiable parameterization |
| **Model convergence and diagnostics** | 20% | Clean sampling (R-hat < 1.05, no divergences), appropriate tuning, HSGP approximation if needed |
| **Posterior visualizations and interpretation** | 20% | Clear plots showing *when* and *why* media effects vary, business-meaningful narrative |
| **Code quality and reproducibility** | 15% | Clean code, docstrings on key functions, runs end-to-end from a fresh clone |
| **Comparison against static baseline** | 20% | Fair comparison, correct metrics, honest assessment of when GPs help vs overfit |

---

## Hints

- Start simple: get a single-channel GP working before scaling to multiple channels
- `pm.gp.HSGP` is much faster than full GP for time series of this length
- Watch out for identifiability: if the GP absorbs all variation, your saturation curve becomes meaningless. Consider centering the GP or using an informative lengthscale prior
- The `monthly_mocha.csv` dataset has ~62 weekly observations — this is a small dataset for GPs. Discuss the implications
- LOO may not work well here (see Section 10 in README.md) — prefer out-of-sample validation

---

## Submission

1. Push your branch `kunal/seasonal-gps` to this repo
2. Open a Pull Request targeting `main`
3. PR description should include a summary of your approach and key findings
4. The PR will be reviewed by the Chief Scientist

---

Good luck! We're excited to see how you approach the intersection of GPs and marketing measurement.

*-- Cassandra R&D Team*
