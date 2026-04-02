# Gonzalo Assignment: Stability Fleet Analysis with PIT Transforms on ROAS Posteriors

## Role: R&D Data Scientist at Cassandra

Welcome to the take-home assignment for the R&D Data Scientist position. This exercise evaluates your ability to apply advanced Bayesian diagnostics to marketing measurement models.

---

## Objective

Recreate the **stability fleet analysis** using **PIT (Probability Integral Transform) transforms** to compare ROAS posteriors across models or time windows. The goal is to assess posterior calibration and stability of ROAS estimates using PIT-based diagnostics.

---

## Task

1. Install the current project and familiarize yourself with the existing `PymcModel` class
2. Fit MMM across multiple time windows or model configurations to generate a **fleet of ROAS posteriors**
3. Apply **PIT transforms** to each posterior to assess calibration (uniform PIT = well-calibrated)
4. Use **KS tests**, **PIT histograms**, and **ECDF plots** to quantify deviations from uniformity
5. Compare ROAS posteriors across the fleet: which channels are stable vs. sensitive to specification?
6. Highlight channels where PIT diagnostics flag miscalibration or instability

---

## Deliverables

1. All code changes on a new branch (e.g., `gonzalo/pit-stability-analysis`)
2. This document updated with your approach, findings, and interpretation
3. Diagnostic plots (PIT histograms, ECDF plots) saved to `plots/`
4. A brief presentation or summary comparing stability across channels

---

## Code Style Rules

**Do NOT lint, auto-format, or reformat any existing files in the repo.** Only add your own code and update this document. This keeps diffs clean and makes it easy to see exactly what was added during review. If your editor auto-formats on save, disable it for this repo.

---

## Evaluation Criteria

| Criterion | Weight |
|-----------|--------|
| **Correct implementation of PIT transforms on ROAS posteriors** — proper CDF evaluation, uniformity checks | 25% |
| **Fleet design** — meaningful variation in time windows, channel subsets, or prior specifications | 20% |
| **Diagnostic quality** — KS statistics, PIT histograms, ECDF departure plots | 20% |
| **Interpretation and actionable insights** — channel stability analysis, recommendations | 20% |
| **Code quality, documentation, and reproducibility** | 15% |

---

## Submission

Submit your work by opening a Pull Request from your branch against `main`. The PR should include:
- All code changes with clear commit history
- Updated documentation in this file with your approach and findings
- Diagnostic plots in `plots/`
- A summary of which channels show stable vs. unstable ROAS posteriors

---

Good luck! We look forward to reviewing your work.

*— Cassandra R&D Team*
