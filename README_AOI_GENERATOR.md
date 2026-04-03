# AOI Synthetic Data Generator

Synthetic geo-panel dataset generator for Always-On Incrementality (AOI) measurement research.

Produces realistic DMA-level marketing data with known ground truth causal effects, enabling rigorous validation of incrementality estimation methods.

CAS-364 | Cassandra R&D

---

## Quick Start

```python
from aoi_data_generator import AOIDataGenerator, AOIGeneratorConfig

# Minimal config: 75 DMAs, 18 months, Meta blackout test
config = AOIGeneratorConfig(
    n_geos=75,
    start_date="2023-01-01",
    end_date="2024-06-30",
    test_channel="meta",
    test_start_date="2023-10-01",
    test_end_date="2023-10-28",
    treatment_type="blackout",
    random_seed=42,
)

gen = AOIDataGenerator(config)
panel_df, ground_truth_df, dgp_config = gen.generate(output_dir="data/my_scenario")
```

### Generate all 5 pre-built benchmarks

```python
from aoi_data_generator import generate_all_benchmarks

generate_all_benchmarks(base_output_dir="data/benchmarks")
```

Or from the command line:

```bash
python aoi_data_generator.py data/benchmarks
```

---

## Output Schema

### `panel.csv` — Main analysis dataset

| Column | Type | Description |
|---|---|---|
| `date` | datetime | Daily date |
| `geo_id` | str | DMA identifier (e.g., `DMA_001`) |
| `geo_name` | str | DMA name (e.g., `New York`) |
| `channel` | str | Marketing channel |
| `spend` | float | Daily channel spend in this geo (USD) |
| `impressions` | float | Platform-reported impressions |
| `clicks` | float | Clicks (0 for TV/OOH/Radio) |
| `conversions` | float | Conversions (0 for TV/OOH/Radio) |
| `revenue` | float | Geo-level daily revenue / n_channels (aggregate; sum across channels for geo total) |
| `is_test_geo` | bool | Whether this geo is in the treatment group |
| `test_channel` | str | Which channel is being tested |
| `test_period` | bool | True only for test geos during the test window |

**Note on revenue:** Revenue is stored at the geo × date level, divided equally across channel rows. To get geo-level total daily revenue, aggregate: `panel_df.groupby(['date','geo_id'])['revenue'].sum()`.

### `ground_truth.csv` — True causal effects (oracle data)

| Column | Type | Description |
|---|---|---|
| `date` | datetime | Daily date |
| `geo_id` / `geo_name` | str | Geography identifiers |
| `channel` | str | Marketing channel |
| `true_iroas` | float | True geo-level iROAS for this channel |
| `adstocked_spend` | float | Spend after geometric adstock carryover |
| `saturated_spend` | float | Adstocked spend after Hill saturation |
| `true_incremental_revenue` | float | True causal revenue contribution |
| `is_test_geo` | bool | Test group flag |
| `test_period` | bool | Test window flag |
| `counterfactual_spend` | float | What spend would have been without treatment |

### `dgp_config.json` — Full DGP parameter record

JSON file documenting every parameter used to generate the dataset, including per-geo iROAS values for all channels. This is the ground truth oracle for validation.

---

## Configuration Parameters

### `AOIGeneratorConfig`

#### Scope

| Parameter | Default | Description |
|---|---|---|
| `n_geos` | 75 | Number of DMAs (max 210, recommend 50-150) |
| `start_date` | `"2023-01-01"` | Panel start date |
| `end_date` | `"2024-06-30"` | Panel end date |
| `channels` | None | Custom channel config list (see below). None = all 8 defaults |

#### Budget & Spend

| Parameter | Default | Description |
|---|---|---|
| `total_daily_budget_usd` | 50,000 | National daily budget (scaled by seasonality) |
| `budget_volatility` | 0.08 | Day-to-day spend noise (8% daily jitter) |
| `quarterly_budget_change_prob` | 0.50 | Probability of quarterly budget reallocation |
| `quarterly_reallocation_magnitude` | 0.20 | Max fractional shift per reallocation event |

#### Geo Heterogeneity

| Parameter | Default | Description |
|---|---|---|
| `geo_response_std` | 0.35 | Log-normal std for geo-level spend efficiency variation |
| `geo_baseline_trend_std` | 0.002 | Geo-specific linear trend noise |
| `geo_seasonality_noise` | 0.15 | Geo-level deviation from national seasonality |

#### Causal Structure

| Parameter | Default | Description |
|---|---|---|
| `true_iroas` | None | Override iROAS per channel: `{"meta": 2.5}` |
| `iroas_geo_heterogeneity` | 0.20 | Fractional std of geo-level iROAS around national true_iroas |
| `noise_to_signal_ratio` | 0.25 | Revenue noise std as fraction of signal |

#### Seasonality

| Parameter | Default | Description |
|---|---|---|
| `peak_season_multiplier` | 1.8 | Q4 holiday revenue multiplier |
| `back_to_school_multiplier` | 1.25 | Aug-Sep revenue multiplier |
| `summer_slowdown_factor` | 0.85 | Jun-Jul baseline revenue factor |

#### Test/Control Assignment

| Parameter | Default | Description |
|---|---|---|
| `test_channel` | None | Channel to test. None = no test (observational only) |
| `test_start_date` | None | Test window start. None = middle of date range |
| `test_end_date` | None | Test window end. None = 4 weeks after start |
| `test_geo_fraction` | 0.35 | Fraction of geos assigned to treatment |
| `treatment_type` | `"blackout"` | `"blackout"`, `"spend_down"`, `"spend_up"`, `"channel_swap"` |
| `geo_assignment_strategy` | `"matched_pairs"` | `"random"`, `"matched_pairs"`, `"synthetic_control_eligible"` |

#### Channel Lifecycle

| Parameter | Default | Description |
|---|---|---|
| `new_channel_launch_date` | None | Date when 4th channel (TikTok) activates |
| `channel_pause_date` | None | Date when last channel (Radio) pauses |
| `channel_pause_resume_date` | None | Date when paused channel resumes |

---

## Channels and Default Parameters

| Channel | Pattern | Budget Share | True iROAS | Adstock Decay | Saturation Alpha |
|---|---|---|---|---|---|
| google_search | always_on | 30% | 3.5 | 0.15 | 2.5 |
| meta | always_on | 25% | 1.8 | 0.25 | 1.8 |
| youtube | flight | 12% | 1.2 | 0.45 | 1.4 |
| tiktok | flight | 8% | 1.5 | 0.20 | 2.0 |
| display | always_on | 7% | 0.8 | 0.30 | 1.2 |
| tv | seasonal_flight | 10% | 0.9 | 0.55 | 1.1 |
| ooh | seasonal_flight | 5% | 0.6 | 0.60 | 1.0 |
| radio | seasonal_flight | 3% | 0.7 | 0.40 | 1.2 |

**TikTok launches 90 days into the date range by default** (new channel behavior).

**Channel patterns:**
- `always_on`: active nearly every day (0.5% pacing gaps)
- `flight`: discrete 3-6 week flights with 1-3 week gaps
- `seasonal_flight`: concentrated in Q4 (Oct-Dec, ~80% active) and back-to-school (Aug-Sep, ~60%)

---

## Realistic Marketer Behavior Features

### Quarterly budget planning cycles
Budgets are reset each quarter. The generator applies a quarterly reallocation event with configurable probability, shifting channel mix by up to 20% based on simulated performance signals.

### Seasonal spend scaling
Total daily budget scales with the national seasonality index: Q4 sees up to 2x the Q1 budget. This is how real marketers respond to seasonal demand.

### Weekday vs. weekend patterns
Each channel has a `weekend_factor`:
- Google Search: 0.65 (lower on weekends for B2B-leaning products)
- Meta: 1.15 (higher on weekends for consumer brands)
- TikTok: 1.20 (younger demographic, more active on weekends)
- TV: 1.30 (primetime weekend slots)

### Creative fatigue
Spend within a continuous flight gradually declines after 14 days as creative wears out, reaching a maximum of 20% reduction at 45 days. This mirrors real platform performance degradation curves.

### Mid-quarter performance reallocations
Every 45 days, there is a configurable probability of a mid-quarter budget reallocation, simulating marketers responding to ROAS signals.

---

## Benchmark Scenarios

Five pre-built scenarios are available in `data/benchmarks/`:

### Scenario 01: Clean Blackout
**What:** Single-channel Meta blackout, random geo assignment, low noise.
**Test:** Easiest — any reasonable method should recover iROAS within 15%.
**True Meta iROAS:** 1.8 | 80 geos | 28 test geos | 456 days

### Scenario 02: Correlated Spend (Confounded)
**What:** Google Search blackout during Q4 demand spike. Large geos assigned to treatment.
**Test:** Naive DiD OVERESTIMATES iROAS by 43-86%. Requires matching or synthetic control.
**True Google Search iROAS:** 3.5 | Expected naive estimate: 5.0-6.5
**100 geos | 35 test geos | 547 days**

### Scenario 03: Small Effect + High Noise
**What:** Display blackout with true iROAS=0.8 and 45% noise-to-signal ratio.
**Test:** Frequentist methods are underpowered. Bayesian with informative prior has 60-75% power vs. 30-40% naive.
**True Display iROAS:** 0.8 | 75 geos | 26 test geos | 215 days

### Scenario 04: Sequential Tests with Carryover
**What:** Meta blackout 14 days after a YouTube blackout. YouTube's slow adstock (decay=0.45) contaminates the Meta test baseline.
**Test:** Methods ignoring adstock UNDERESTIMATE Meta iROAS (1.2-1.4 vs. true 1.8).
**True Meta iROAS:** 1.8 | 90 geos | 31 test geos | 547 days

### Scenario 05: Heterogeneous Geo Response
**What:** TikTok spend-down test. Geo-level iROAS ranges from 0.3 (rural) to 4.5 (urban).
**Test:** Equal-weighted DiD OVERESTIMATES. Revenue-weighted or hierarchical Bayesian recovers truth.
**True national TikTok iROAS:** 1.5 | Urban geos iROAS ≈ 3.2 | Rural ≈ 0.5
**120 geos | 42 test geos | 547 days**

---

## How to Use Ground Truth for Validation

```python
import pandas as pd

# Load scenario 01
gt = pd.read_csv("data/benchmarks/scenario_01_clean_blackout/ground_truth.csv")
panel = pd.read_csv("data/benchmarks/scenario_01_clean_blackout/panel.csv")

# True national iROAS for Meta
meta_gt = gt[gt["channel"] == "meta"]
# Weight by adstocked_spend to get revenue-weighted average
true_iroas_national = (
    (meta_gt["true_incremental_revenue"] / (meta_gt["saturated_spend"] + 1e-8))
    .dropna()
    .replace([float("inf"), float("-inf")], float("nan"))
    .dropna()
    .mean()
)
print(f"Ground truth Meta iROAS: {true_iroas_national:.2f}")

# Per-geo true iROAS (from config)
import json
with open("data/benchmarks/scenario_01_clean_blackout/dgp_config.json") as f:
    config = json.load(f)

meta_config = next(c for c in config["channels"] if c["name"] == "meta")
geo_iroas = dict(zip(config["geo_names"], meta_config["true_iroas_per_geo"]))
print(f"Geo-level iROAS range: {min(geo_iroas.values()):.2f} - {max(geo_iroas.values()):.2f}")
```

### Validation pattern: comparing your estimate to ground truth

```python
# Your model's estimate
your_iroas_estimate = 1.85  # replace with actual model output

# Ground truth
true_iroas = 1.8

# Validation
error_pct = abs(your_iroas_estimate - true_iroas) / true_iroas * 100
print(f"Error: {error_pct:.1f}%")
print(f"PASS" if error_pct < 15 else "FAIL (>15% error threshold)")
```

---

## Spend Distribution Smell Test

After generating a full-year scenario, these statistics should pass the marketer smell test:

| Metric | Expected Range |
|---|---|
| Q4 avg spend vs Q1 | 1.3x - 2.5x |
| Google Search budget share | 25-40% |
| Meta budget share | 20-35% |
| TV/OOH/Radio active days | 20-35% of year |
| TikTok spend before day 90 | $0 (pre-launch) |
| Daily spend jitter (CV) | 5-15% |
| Weekend spend ratio (Meta) | 1.1x - 1.3x of weekday |

---

## Dependencies

```
numpy>=1.24
pandas>=2.0
scipy>=1.10
```

No additional dependencies beyond what `pymc_assignment` already requires.

---

## File Structure

```
pymc_assignment/
├── aoi_data_generator.py          # Main generator module
├── README_AOI_GENERATOR.md        # This file
└── data/
    └── benchmarks/
        ├── scenario_01_clean_blackout/
        │   ├── panel.csv              # Main analysis dataset (291,840 rows)
        │   ├── ground_truth.csv       # True causal effects (291,840 rows)
        │   └── dgp_config.json        # Full DGP parameter record
        ├── scenario_02_correlated_spend/
        ├── scenario_03_small_effect_noisy/
        ├── scenario_04_sequential_carryover/
        └── scenario_05_heterogeneous_geo/
```
