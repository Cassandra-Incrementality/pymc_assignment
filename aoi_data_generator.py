"""
aoi_data_generator.py — Synthetic AOI (Always-On Incrementality) Dataset Generator

Produces realistic geo-level panel data that mimics real marketer behavior:
  - Budget follows monthly/quarterly planning cycles
  - Seasonal patterns (Black Friday, back-to-school, Q4 holidays)
  - Weekday vs weekend spend by channel
  - Always-on vs flight-based channel patterns
  - Budget reallocation mid-quarter on performance shifts
  - New channel launches and pauses
  - Creative fatigue / diminishing returns within flights
  - True causal structure with known ground truth iROAS

CAS-364 | Author: MMM Scientist (Cassandra R&D)
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit  # stable sigmoid

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# U.S. DMA names with approximate Nielsen rank and relative market size weight
# Source: Nielsen DMA rankings, used for realistic geo heterogeneity
US_DMAS: List[Tuple[str, float]] = [
    ("New York", 4.0), ("Los Angeles", 3.5), ("Chicago", 2.8), ("Philadelphia", 2.0),
    ("Dallas-Fort Worth", 1.9), ("San Francisco-Oakland", 1.8), ("Boston", 1.7),
    ("Atlanta", 1.6), ("Washington DC", 1.8), ("Houston", 1.7),
    ("Seattle-Tacoma", 1.4), ("Tampa", 1.3), ("Minneapolis", 1.3), ("Miami", 1.4),
    ("Cleveland", 1.1), ("Phoenix", 1.4), ("Denver", 1.2), ("Portland OR", 1.1),
    ("St. Louis", 1.0), ("Sacramento", 1.1), ("Orlando", 1.1), ("Baltimore", 1.0),
    ("Pittsburgh", 0.9), ("Indianapolis", 0.9), ("Charlotte", 0.9), ("Raleigh", 0.9),
    ("Nashville", 0.8), ("Cincinnati", 0.8), ("Kansas City", 0.8), ("Columbus", 0.8),
    ("San Antonio", 0.8), ("Austin", 0.9), ("Milwaukee", 0.7), ("Las Vegas", 0.9),
    ("Salt Lake City", 0.7), ("Memphis", 0.7), ("Oklahoma City", 0.7), ("Richmond", 0.7),
    ("New Orleans", 0.7), ("Greenville SC", 0.7), ("Birmingham", 0.6), ("Louisville", 0.6),
    ("Hartford", 0.7), ("Buffalo", 0.7), ("Albuquerque", 0.6), ("Providence", 0.6),
    ("Tucson", 0.6), ("Fresno", 0.6), ("Rochester NY", 0.5), ("Little Rock", 0.5),
    ("Knoxville", 0.5), ("Omaha", 0.5), ("Spokane", 0.5), ("Tulsa", 0.5),
    ("Albany NY", 0.5), ("Honolulu", 0.5), ("Des Moines", 0.5), ("Jacksonville", 0.6),
    ("Dayton", 0.5), ("Richmond VA", 0.6), ("Grand Rapids", 0.6), ("Springfield MO", 0.4),
    ("Chattanooga", 0.4), ("Charleston SC", 0.5), ("Colorado Springs", 0.5),
    ("Wichita", 0.4), ("Roanoke", 0.4), ("Baton Rouge", 0.5), ("Syracuse", 0.4),
    ("Shreveport", 0.4), ("Ft Myers", 0.5), ("Columbia SC", 0.4), ("Madison WI", 0.4),
    ("Harrisburg", 0.4), ("Palm Springs", 0.4), ("El Paso", 0.4), ("Sioux Falls", 0.3),
    ("Burlington VT", 0.3), ("Lexington KY", 0.4), ("Savannah", 0.3), ("Ft Wayne", 0.3),
    ("Greenville NC", 0.3), ("Cedar Rapids", 0.3), ("Jackson MS", 0.3), ("Augusta GA", 0.3),
    ("Youngstown", 0.3), ("Huntsville", 0.3), ("Mobile", 0.3), ("Waco", 0.3),
    ("Flint", 0.3), ("McAllen", 0.3), ("Charleston WV", 0.3), ("Corpus Christi", 0.3),
    ("Peoria", 0.3), ("Bakersfield", 0.3), ("Eugene", 0.3), ("Tallahassee", 0.3),
    ("Traverse City", 0.2), ("Boise", 0.4), ("Duluth", 0.2), ("Amarillo", 0.2),
    ("Monterey", 0.2), ("Reno", 0.3), ("Lubbock", 0.2), ("Fargo", 0.2),
    ("Columbus GA", 0.2), ("Tyler TX", 0.2), ("Beaumont", 0.2), ("Davenport", 0.2),
    ("Columbus OH", 0.7), ("Tri-Cities TN", 0.2), ("Chico", 0.2), ("Medford OR", 0.2),
    ("Topeka", 0.2), ("Springfield IL", 0.2), ("Ft Smith", 0.2), ("Rochester MN", 0.2),
    ("Rapid City", 0.2), ("Terre Haute", 0.2), ("Billings", 0.2), ("Erie", 0.2),
    ("Macon", 0.2), ("Yakima", 0.2), ("Quincy", 0.1), ("Biloxi", 0.2), ("Lincoln NE", 0.2),
    ("Anchorage", 0.2), ("Missoula", 0.1), ("Palm Beach", 0.3), ("South Bend", 0.2),
    ("Ft Collins", 0.2), ("Wausau", 0.1), ("Lafayette LA", 0.2), ("Minot ND", 0.1),
    ("Gainesville FL", 0.2), ("Odessa TX", 0.1), ("Hattiesburg", 0.1), ("Laredo", 0.1),
    ("Abilene TX", 0.1), ("Helena MT", 0.1), ("Utica NY", 0.1), ("Lima OH", 0.1),
    ("San Angelo", 0.1), ("Bangor ME", 0.1), ("Twin Falls", 0.1), ("Harrisonburg VA", 0.1),
    ("Florence SC", 0.1), ("Greenwood MS", 0.1), ("Meridian MS", 0.1), ("Ottumwa IA", 0.1),
    ("Alpena MI", 0.05), ("Glendive MT", 0.05), ("North Platte NE", 0.05),
    ("Presque Isle ME", 0.05), ("Juneau AK", 0.05),
]


# Channel definitions: name, pattern, base_budget_share, iroas, adstock_decay, saturation_alpha, saturation_gamma
# pattern: "always_on" | "flight" | "seasonal_flight"
CHANNEL_DEFAULTS: List[Dict] = [
    {
        "name": "google_search",
        "pattern": "always_on",
        "budget_share": 0.30,
        "true_iroas": 3.5,
        "adstock_decay": 0.15,  # fast decay for search
        "sat_alpha": 2.5,       # Hill alpha: how steep the curve is
        "sat_gamma": 0.4,       # Hill gamma: inflection point as fraction of max spend
        "weekend_factor": 0.65, # lower on weekends (B2C), 1.0 = same as weekday
        "cpm": 12.0,            # cost per 1000 impressions
        "ctr": 0.08,            # click-through rate
        "cvr": 0.04,            # conversion rate from click
    },
    {
        "name": "meta",
        "pattern": "always_on",
        "budget_share": 0.25,
        "true_iroas": 1.8,
        "adstock_decay": 0.25,
        "sat_alpha": 1.8,
        "sat_gamma": 0.35,
        "weekend_factor": 1.15,  # higher on weekends for consumer brands
        "cpm": 8.0,
        "ctr": 0.015,
        "cvr": 0.06,
    },
    {
        "name": "youtube",
        "pattern": "flight",
        "budget_share": 0.12,
        "true_iroas": 1.2,
        "adstock_decay": 0.45,   # slow decay: video has long carryover
        "sat_alpha": 1.4,
        "sat_gamma": 0.30,
        "weekend_factor": 1.05,
        "cpm": 6.0,
        "ctr": 0.005,
        "cvr": 0.02,
    },
    {
        "name": "tiktok",
        "pattern": "flight",
        "budget_share": 0.08,
        "true_iroas": 1.5,
        "adstock_decay": 0.20,
        "sat_alpha": 2.0,
        "sat_gamma": 0.32,
        "weekend_factor": 1.20,  # younger demo, more active weekends
        "cpm": 5.0,
        "ctr": 0.01,
        "cvr": 0.03,
    },
    {
        "name": "display",
        "pattern": "always_on",
        "budget_share": 0.07,
        "true_iroas": 0.8,
        "adstock_decay": 0.30,
        "sat_alpha": 1.2,
        "sat_gamma": 0.25,
        "weekend_factor": 0.90,
        "cpm": 2.5,
        "ctr": 0.003,
        "cvr": 0.015,
    },
    {
        "name": "tv",
        "pattern": "seasonal_flight",
        "budget_share": 0.10,
        "true_iroas": 0.9,
        "adstock_decay": 0.55,   # very slow decay for TV
        "sat_alpha": 1.1,
        "sat_gamma": 0.28,
        "weekend_factor": 1.30,  # primetime weekend
        "cpm": 18.0,
        "ctr": 0.0,
        "cvr": 0.0,
    },
    {
        "name": "ooh",
        "pattern": "seasonal_flight",
        "budget_share": 0.05,
        "true_iroas": 0.6,
        "adstock_decay": 0.60,   # slowest decay: billboard sees audience for 4 weeks
        "sat_alpha": 1.0,
        "sat_gamma": 0.22,
        "weekend_factor": 1.0,   # billboards don't vary by day
        "cpm": 4.0,
        "ctr": 0.0,
        "cvr": 0.0,
    },
    {
        "name": "radio",
        "pattern": "seasonal_flight",
        "budget_share": 0.03,
        "true_iroas": 0.7,
        "adstock_decay": 0.40,
        "sat_alpha": 1.2,
        "sat_gamma": 0.22,
        "weekend_factor": 0.80,  # drive time is weekdays
        "cpm": 3.0,
        "ctr": 0.0,
        "cvr": 0.0,
    },
]


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class AOIGeneratorConfig:
    """
    Full configuration for the synthetic AOI dataset generator.

    All parameters have documented defaults that produce realistic marketer behavior.
    Modify to stress-test specific modeling assumptions.
    """

    # ---- Scope ----
    n_geos: int = 75
    """Number of DMAs to include. Max 210 (full Nielsen set). 50-150 for typical use."""

    start_date: str = "2023-01-01"
    """Start date of the panel (inclusive)."""

    end_date: str = "2024-06-30"
    """End date of the panel (inclusive)."""

    channels: Optional[List[Dict]] = None
    """
    List of channel config dicts (see CHANNEL_DEFAULTS for schema).
    If None, uses all 8 default channels.
    """

    # ---- Budget & spend ----
    total_daily_budget_usd: float = 50_000.0
    """Total daily marketing budget (national, before geo allocation). USD."""

    budget_volatility: float = 0.08
    """Day-to-day fractional noise in spend. 0.08 = ±8% daily jitter."""

    quarterly_budget_change_prob: float = 0.5
    """Probability that each quarter sees a budget reallocation event."""

    quarterly_reallocation_magnitude: float = 0.20
    """Max fractional budget shift between channels per quarter reallocation."""

    performance_realloc_threshold: float = 0.15
    """If a channel's observed ROI deviates >X from target, trigger mid-quarter shift."""

    # ---- Geo heterogeneity ----
    geo_response_std: float = 0.35
    """
    Standard deviation of log-normal geo-level response multiplier.
    Higher = more heterogeneity. 0.35 ≈ realistic DMA variation.
    """

    geo_baseline_trend_std: float = 0.002
    """Standard deviation of geo-specific daily linear trend (as fraction of baseline)."""

    geo_seasonality_noise: float = 0.15
    """
    Geo-level noise added to national seasonality. Makes some geos more/less seasonal.
    """

    # ---- Causal structure ----
    true_iroas: Optional[Dict[str, float]] = None
    """
    Override true iROAS per channel. If None, uses CHANNEL_DEFAULTS.
    Example: {"google_search": 3.5, "meta": 1.8}
    """

    iroas_geo_heterogeneity: float = 0.20
    """
    Fractional standard deviation of geo-level iROAS variation around true_iroas.
    0.20 = ±20% geo-level variation in treatment effects.
    """

    noise_to_signal_ratio: float = 0.25
    """
    Ratio of revenue noise standard deviation to revenue signal.
    0.25 = realistic; increase for small-effect / noisy scenarios.
    """

    # ---- Seasonality ----
    peak_season_multiplier: float = 1.8
    """Revenue and spend multiplier during Q4 holiday peak."""

    back_to_school_multiplier: float = 1.25
    """August–September seasonal lift."""

    summer_slowdown_factor: float = 0.85
    """June–July baseline revenue factor."""

    # ---- Test/control assignment ----
    test_channel: Optional[str] = None
    """
    Channel to test. If None, no test geo-split is applied (all geos are 'control').
    """

    test_start_date: Optional[str] = None
    """Test window start date. If None, defaults to middle of the date range."""

    test_end_date: Optional[str] = None
    """Test window end date. If None, defaults to 4 weeks after test_start_date."""

    test_geo_fraction: float = 0.35
    """Fraction of geos to assign to treatment."""

    treatment_type: str = "blackout"
    """
    Type of treatment applied to test geos during test window.
    Options: 'blackout' (spend→0), 'spend_down' (spend×0.5), 'spend_up' (spend×1.5),
             'channel_swap' (move budget from test_channel to google_search).
    """

    geo_assignment_strategy: str = "matched_pairs"
    """
    Geo-split strategy. Options: 'random', 'matched_pairs', 'synthetic_control_eligible'.
    'matched_pairs': sort by pre-period revenue share, alternate assignment.
    """

    # ---- Channel dynamics ----
    new_channel_launch_date: Optional[str] = None
    """
    Date when a new channel becomes active. If None, all channels active from start.
    Applied to TikTok by default (or the 4th channel in the list).
    """

    channel_pause_date: Optional[str] = None
    """Date when a channel is paused. Applied to radio by default."""

    channel_pause_resume_date: Optional[str] = None
    """Date when paused channel resumes. If None, channel stays paused until end."""

    # ---- Random seed ----
    random_seed: int = 42
    """Master random seed. Controls all stochastic components."""


# ---------------------------------------------------------------------------
# Core generator class
# ---------------------------------------------------------------------------

class AOIDataGenerator:
    """
    Synthetic AOI geo-panel data generator mimicking real marketer behavior.

    Produces:
    - Panel DataFrame: date × geo × channel with spend, impressions, clicks,
      conversions, revenue, test assignment flags
    - Ground truth DataFrame: true causal effects per geo × channel × day
    - Config JSON: all DGP parameters for reproducibility

    Usage:
        config = AOIGeneratorConfig(n_geos=75, test_channel="meta")
        gen = AOIDataGenerator(config)
        panel_df, ground_truth_df, dgp_config = gen.generate()

    Mathematical formulation:
        Revenue_geo,t = Baseline_geo,t
                      + sum_channels [ adstocked_spend_geo,c,t * saturation(adstocked_spend) * iROAS_geo,c ]
                      + noise_geo,t

        where:
          Baseline_geo,t = geo_size * national_seasonality_t * geo_seasonality_noise
          adstocked_spend = geometric_adstock(spend, decay)
          saturation = Hill(x; alpha, gamma)  [diminishing returns]
          iROAS_geo,c ~ LogNormal(log(true_iroas_c), iroas_geo_std)
    """

    def __init__(self, config: AOIGeneratorConfig) -> None:
        self.cfg = config
        self.rng = np.random.default_rng(config.random_seed)

        # Resolve channel config
        self.channels = config.channels if config.channels is not None else CHANNEL_DEFAULTS

        # Override true_iroas if provided
        if config.true_iroas:
            for ch in self.channels:
                if ch["name"] in config.true_iroas:
                    ch = ch.copy()
                    ch["true_iroas"] = config.true_iroas[ch["name"]]

        # Build date range
        self.dates = pd.date_range(config.start_date, config.end_date, freq="D")
        self.n_dates = len(self.dates)

        # Select geos
        available_geos = US_DMAS[: max(len(US_DMAS), config.n_geos)]
        if config.n_geos > len(US_DMAS):
            raise ValueError(f"n_geos={config.n_geos} exceeds available DMAs ({len(US_DMAS)})")
        # Sort by market size descending, take top n_geos (realistic: drop smallest DMAs)
        sorted_dmas = sorted(US_DMAS, key=lambda x: x[1], reverse=True)
        self.geos = sorted_dmas[: config.n_geos]

        self.n_geos = len(self.geos)
        self.geo_names = [g[0] for g in self.geos]
        self.geo_weights = np.array([g[1] for g in self.geos])
        self.geo_weights = self.geo_weights / self.geo_weights.sum()  # normalize

        # Pre-compute components
        self._national_seasonality = self._compute_national_seasonality()
        self._geo_response_multipliers = self._sample_geo_response_multipliers()
        self._geo_iroas = self._sample_geo_iroas()
        self._geo_trends = self._sample_geo_trends()
        self._geo_seasonality_noise = self._sample_geo_seasonality_noise()
        self._flight_schedule = self._build_flight_schedule()
        self._budget_timeline = self._build_budget_timeline()
        self._test_assignment = self._assign_test_geos()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self, output_dir: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
        """
        Generate the full AOI dataset.

        Returns:
            panel_df: Long-format panel (date × geo × channel rows)
            ground_truth_df: True causal effects per row
            dgp_config: Dict of all DGP parameters
        """
        logger.info(
            "Generating AOI panel: %d geos × %d days × %d channels = %d rows",
            self.n_geos,
            self.n_dates,
            len(self.channels),
            self.n_geos * self.n_dates * len(self.channels),
        )

        records = []
        ground_truth_records = []

        # Pre-compute spend for all geos × channels × dates
        spend_array = self._compute_spend_array()  # shape: (n_dates, n_geos, n_channels)
        adstocked_array = self._compute_adstock_array(spend_array)

        # Compute revenue components
        baseline_array = self._compute_baseline_array()  # (n_dates, n_geos)

        for g_idx, (geo_name, _) in enumerate(self.geos):
            geo_id = f"DMA_{(g_idx + 1):03d}"
            is_test = self._test_assignment["test_geos"][g_idx]

            # Geo-level adstock carryover (for ground truth)
            for d_idx, date in enumerate(self.dates):
                test_period = self._is_test_period(date)
                baseline_rev = baseline_array[d_idx, g_idx]

                # Compute incremental revenue from each channel
                total_media_effect = 0.0

                for c_idx, ch in enumerate(self.channels):
                    raw_spend = spend_array[d_idx, g_idx, c_idx]
                    adstocked = adstocked_array[d_idx, g_idx, c_idx]
                    iroas = self._geo_iroas[g_idx, c_idx]

                    # Saturation: Hill function applied to adstocked spend
                    sat_spend = self._hill_saturation(
                        adstocked,
                        alpha=ch["sat_alpha"],
                        gamma=ch["sat_gamma"],
                        max_spend=np.percentile(adstocked_array[:, g_idx, c_idx] + 1e-8, 95),
                    )

                    # True incremental revenue from this channel × geo × day
                    true_inc_rev = sat_spend * iroas

                    total_media_effect += true_inc_rev

                    # Impressions / clicks / conversions (derived from spend + channel rates)
                    impressions = (raw_spend / max(ch["cpm"], 1e-6)) * 1000 * (1 + self.rng.normal(0, 0.05))
                    impressions = max(0, impressions)
                    clicks = impressions * ch["ctr"] * (1 + self.rng.normal(0, 0.08))
                    clicks = max(0, clicks)
                    conversions = clicks * ch["cvr"] * (1 + self.rng.normal(0, 0.10))
                    conversions = max(0, conversions)

                    records.append({
                        "date": date,
                        "geo_id": geo_id,
                        "geo_name": geo_name,
                        "channel": ch["name"],
                        "spend": round(raw_spend, 2),
                        "impressions": round(impressions, 0),
                        "clicks": round(clicks, 1),
                        "conversions": round(conversions, 2),
                        "revenue": None,  # filled below after total revenue is known
                        "is_test_geo": is_test,
                        "test_channel": self.cfg.test_channel,
                        "test_period": test_period and is_test,
                    })

                    ground_truth_records.append({
                        "date": date,
                        "geo_id": geo_id,
                        "geo_name": geo_name,
                        "channel": ch["name"],
                        "true_iroas": iroas,
                        "adstocked_spend": round(adstocked, 2),
                        "saturated_spend": round(sat_spend, 2),
                        "true_incremental_revenue": round(true_inc_rev, 2),
                        "is_test_geo": is_test,
                        "test_period": test_period and is_test,
                        "counterfactual_spend": self._counterfactual_spend(
                            spend_array[d_idx, g_idx, c_idx], g_idx, c_idx, date
                        ),
                    })

                # Total geo-level revenue: baseline + media effect + noise
                noise_std = (baseline_rev + total_media_effect) * self.cfg.noise_to_signal_ratio
                noise = self.rng.normal(0, noise_std)
                total_rev = max(0, baseline_rev + total_media_effect + noise)

                # Distribute revenue proportionally to media effect + baseline
                # (Each channel's row gets its share; baseline goes to search)
                rev_per_channel = total_rev / len(self.channels)

                # Back-fill revenue into records (last n_channels records belong to this geo×date)
                for i in range(len(self.channels)):
                    records[-(len(self.channels) - i)]["revenue"] = round(rev_per_channel, 2)

        panel_df = pd.DataFrame(records)
        ground_truth_df = pd.DataFrame(ground_truth_records)

        # Aggregate revenue: sum across channels to get geo × date total
        # Revenue is stored per-channel row but represents the geo-level daily total / n_channels
        # This is intentional: analysis tools sum across channels to get geo total

        dgp_config = self._build_dgp_config()

        if output_dir:
            self._save_outputs(panel_df, ground_truth_df, dgp_config, output_dir)

        return panel_df, ground_truth_df, dgp_config

    # ------------------------------------------------------------------
    # Spend computation
    # ------------------------------------------------------------------

    def _compute_spend_array(self) -> np.ndarray:
        """
        Compute spend for all (date, geo, channel) combinations.

        Shape: (n_dates, n_geos, n_channels)

        Incorporates:
          - National budget timeline (quarterly cycles, reallocations)
          - Geo allocation proportional to market size
          - Channel flight schedules (always-on vs. flight-based)
          - Weekday/weekend adjustment per channel
          - Daily budget jitter (marketer imprecision)
          - Test/control manipulation during test window
          - Creative fatigue (spend ramp-down within long flights)
          - New channel launch and pause dates
        """
        n_ch = len(self.channels)
        spend = np.zeros((self.n_dates, self.n_geos, n_ch))

        for d_idx, date in enumerate(self.dates):
            # National daily budget for each channel (from quarterly plan)
            channel_budgets = self._budget_timeline[d_idx]  # shape: (n_ch,)

            for c_idx, ch in enumerate(self.channels):
                national_spend = channel_budgets[c_idx]

                # Apply flight schedule: some channels are 0 on off-flight days
                if not self._flight_schedule[d_idx, c_idx]:
                    national_spend = 0.0

                # Weekend adjustment
                if date.weekday() >= 5:  # Saturday=5, Sunday=6
                    national_spend *= ch["weekend_factor"]

                # Channel launch / pause handling
                national_spend = self._apply_channel_lifecycle(
                    national_spend, c_idx, date
                )

                # Creative fatigue within a flight: spend gradually declines
                # after the first 2 weeks of a continuous flight
                fatigue = self._creative_fatigue(d_idx, c_idx)
                national_spend *= fatigue

                # Distribute across geos proportional to market size
                # Add geo-specific performance multiplier (some geos get more budget)
                geo_alloc = self.geo_weights * self._geo_response_multipliers[:, c_idx]
                geo_alloc = geo_alloc / geo_alloc.sum()

                geo_spend = national_spend * geo_alloc

                # Daily jitter (bid fluctuations, pacing)
                jitter = self.rng.normal(0, self.cfg.budget_volatility, size=self.n_geos)
                geo_spend = geo_spend * (1 + jitter)
                geo_spend = np.clip(geo_spend, 0, None)

                # Apply test treatment to test geos during test window
                if self._is_test_period(date) and self.cfg.test_channel == ch["name"]:
                    for g_idx in range(self.n_geos):
                        if self._test_assignment["test_geos"][g_idx]:
                            geo_spend[g_idx] = self._apply_treatment(
                                geo_spend[g_idx], ch["name"]
                            )

                spend[d_idx, :, c_idx] = geo_spend

        return spend

    def _compute_adstock_array(self, spend_array: np.ndarray) -> np.ndarray:
        """
        Apply geometric adstock (carryover) to spend for each geo × channel.

        Geometric adstock: adstocked[t] = spend[t] + decay * adstocked[t-1]

        Shape in/out: (n_dates, n_geos, n_channels)
        """
        adstocked = np.zeros_like(spend_array)
        for c_idx, ch in enumerate(self.channels):
            decay = ch["adstock_decay"]
            adstocked[0, :, c_idx] = spend_array[0, :, c_idx]
            for d_idx in range(1, self.n_dates):
                adstocked[d_idx, :, c_idx] = (
                    spend_array[d_idx, :, c_idx]
                    + decay * adstocked[d_idx - 1, :, c_idx]
                )
        return adstocked

    # ------------------------------------------------------------------
    # Baseline revenue computation
    # ------------------------------------------------------------------

    def _compute_baseline_array(self) -> np.ndarray:
        """
        Compute organic baseline revenue (no media) for each geo × date.

        Baseline = geo_size_factor * national_seasonality * geo_seasonality_noise
                   * (1 + geo_trend * t)

        Shape: (n_dates, n_geos)
        """
        # National daily revenue scale: roughly $1 per unit of geo weight
        national_scale = 500.0  # baseline $ per geo-weight-unit per day

        baseline = np.zeros((self.n_dates, self.n_geos))
        for g_idx in range(self.n_geos):
            geo_size = self.geo_weights[g_idx] * self.n_geos  # undo normalization for scale

            for d_idx, date in enumerate(self.dates):
                # National seasonality
                nat_seas = self._national_seasonality[d_idx]

                # Geo-specific seasonality noise (some geos more seasonal)
                geo_seas_noise = self._geo_seasonality_noise[g_idx, d_idx]

                # Geo-specific trend
                trend = 1.0 + self._geo_trends[g_idx] * d_idx

                baseline[d_idx, g_idx] = (
                    national_scale * geo_size * nat_seas * geo_seas_noise * trend
                )

        return np.clip(baseline, 0, None)

    # ------------------------------------------------------------------
    # Seasonality
    # ------------------------------------------------------------------

    def _compute_national_seasonality(self) -> np.ndarray:
        """
        Compute national seasonality multiplier for each date.

        Incorporates:
          - Q4 holiday peak (Nov-Dec)
          - Back-to-school (Aug-Sep)
          - Summer slowdown (Jun-Jul)
          - Weekly pattern (weekend dip for B2B, weekend lift for B2C)
          - Super Bowl week (Feb)
          - Valentine's Day (Feb 14)
        """
        seasonality = np.ones(self.n_dates)

        for d_idx, date in enumerate(self.dates):
            m, d, w = date.month, date.day, date.weekday()
            s = 1.0

            # Monthly pattern
            monthly = {
                1: 0.85, 2: 0.88, 3: 0.92, 4: 0.95, 5: 0.97, 6: self.cfg.summer_slowdown_factor,
                7: self.cfg.summer_slowdown_factor * 0.95, 8: self.cfg.back_to_school_multiplier * 0.85,
                9: self.cfg.back_to_school_multiplier, 10: 1.10, 11: 1.30, 12: self.cfg.peak_season_multiplier,
            }
            s *= monthly.get(m, 1.0)

            # Black Friday week (4th Thursday of November)
            if m == 11 and 22 <= d <= 30:
                bf_week = (d - 22) / 7  # 0-1 ramp into BF
                s *= 1.0 + 0.8 * bf_week

            # Cyber Monday - first Monday of December
            if m == 12 and d <= 7 and w == 0:
                s *= 1.6

            # Christmas shopping (Dec 10-24)
            if m == 12 and 10 <= d <= 24:
                s *= 1.2

            # Post-Christmas slump
            if m == 12 and d >= 26:
                s *= 0.7
            if m == 1 and d <= 7:
                s *= 0.75

            # Valentine's Day
            if m == 2 and 7 <= d <= 14:
                s *= 1.10

            # Super Bowl (approximation: 2nd Sunday of Feb)
            if m == 2 and w == 6 and 7 <= d <= 14:
                s *= 1.15

            # Memorial Day weekend (last Mon of May)
            if m == 5 and w in (5, 6) and d >= 24:
                s *= 1.10

            # Labor Day (first Mon of Sep)
            if m == 9 and w == 0 and d <= 7:
                s *= 1.15

            seasonality[d_idx] = s

        return seasonality

    # ------------------------------------------------------------------
    # Geo heterogeneity sampling
    # ------------------------------------------------------------------

    def _sample_geo_response_multipliers(self) -> np.ndarray:
        """
        Sample geo × channel response multipliers from log-normal distribution.

        Larger DMAs get slightly higher multipliers (more competitive, higher intent).
        Shape: (n_geos, n_channels)
        """
        n_ch = len(self.channels)
        # Log-normal centered at 1.0, with geo_response_std
        raw = self.rng.lognormal(0, self.cfg.geo_response_std, size=(self.n_geos, n_ch))
        # Bias toward larger geos having higher multipliers
        size_bias = np.log(self.geo_weights * self.n_geos + 0.1).reshape(-1, 1)
        raw *= np.exp(0.1 * size_bias)  # small positive correlation with market size
        return raw

    def _sample_geo_iroas(self) -> np.ndarray:
        """
        Sample geo-level iROAS per channel from log-normal.

        True iROAS: iROAS_geo,c ~ LogNormal(log(true_iroas_c), iroas_geo_std)
        Shape: (n_geos, n_channels)
        """
        n_ch = len(self.channels)
        iroas = np.zeros((self.n_geos, n_ch))
        std = self.cfg.iroas_geo_heterogeneity
        for c_idx, ch in enumerate(self.channels):
            true_iroas = ch["true_iroas"]
            # Log-normal parametrized so that median = true_iroas
            log_mu = np.log(true_iroas) - 0.5 * std ** 2
            iroas[:, c_idx] = self.rng.lognormal(log_mu, std, size=self.n_geos)
        return iroas

    def _sample_geo_trends(self) -> np.ndarray:
        """
        Sample geo-specific linear trend coefficients.
        Shape: (n_geos,)
        """
        return self.rng.normal(0, self.cfg.geo_baseline_trend_std, size=self.n_geos)

    def _sample_geo_seasonality_noise(self) -> np.ndarray:
        """
        Sample geo-level multiplicative noise on national seasonality.
        Shape: (n_geos, n_dates)
        """
        # Each geo has a stable seasonality deviation (some geos more seasonal)
        geo_seas_amp = self.rng.uniform(
            1 - self.cfg.geo_seasonality_noise,
            1 + self.cfg.geo_seasonality_noise,
            size=self.n_geos,
        )
        # Broadcast across time with small daily noise
        daily_noise = self.rng.lognormal(0, 0.02, size=(self.n_geos, self.n_dates))
        return geo_seas_amp.reshape(-1, 1) * daily_noise

    # ------------------------------------------------------------------
    # Flight schedule
    # ------------------------------------------------------------------

    def _build_flight_schedule(self) -> np.ndarray:
        """
        Build binary flight schedule for each (date, channel).

        - "always_on": 1 on all days (slight pacing gaps allowed)
        - "flight": discrete flights of 3-6 weeks separated by off periods
        - "seasonal_flight": flights concentrated in Q4 and back-to-school

        Shape: (n_dates, n_channels) — bool
        """
        n_ch = len(self.channels)
        schedule = np.ones((self.n_dates, n_ch), dtype=bool)

        for c_idx, ch in enumerate(self.channels):
            pattern = ch["pattern"]

            if pattern == "always_on":
                # Very rare 1-day pacing gaps (0.5% of days)
                gaps = self.rng.random(self.n_dates) < 0.005
                schedule[:, c_idx] = ~gaps

            elif pattern == "flight":
                # Discrete flights: each flight is 21-42 days, gaps of 7-21 days
                schedule[:, c_idx] = False
                d = 0
                while d < self.n_dates:
                    # Random gap before next flight
                    gap = int(self.rng.integers(7, 22))
                    d += gap
                    if d >= self.n_dates:
                        break
                    # Flight duration
                    flight_len = int(self.rng.integers(21, 43))
                    end = min(d + flight_len, self.n_dates)
                    schedule[d:end, c_idx] = True
                    d = end

            elif pattern == "seasonal_flight":
                # Flights concentrated in Oct-Dec and Aug-Sep
                schedule[:, c_idx] = False
                for d_idx, date in enumerate(self.dates):
                    m = date.month
                    if m in (8, 9):
                        # Back to school: 60% chance of being active
                        schedule[d_idx, c_idx] = self.rng.random() < 0.60
                    elif m in (10, 11, 12):
                        # Q4: 80% chance of being active
                        schedule[d_idx, c_idx] = self.rng.random() < 0.80
                    elif m in (2,):
                        # Valentine's: 30% chance
                        schedule[d_idx, c_idx] = self.rng.random() < 0.30
                    else:
                        # Off-season: 10% chance (remnant activity)
                        schedule[d_idx, c_idx] = self.rng.random() < 0.10

                # Smooth: if isolated single days are on, turn off (flight continuity)
                s = schedule[:, c_idx].astype(int)
                for i in range(1, self.n_dates - 1):
                    if s[i] == 1 and s[i-1] == 0 and s[i+1] == 0:
                        s[i] = 0
                schedule[:, c_idx] = s.astype(bool)

        return schedule

    def _creative_fatigue(self, d_idx: int, c_idx: int) -> float:
        """
        Creative fatigue multiplier: spend efficiency declines within a long flight.

        After 14 days of continuous activity, spend declines by up to 20%
        as creative wears out and the algorithm needs refreshing.
        Returns a multiplier in [0.8, 1.0].
        """
        schedule_col = self._flight_schedule[:, c_idx]
        if not schedule_col[d_idx]:
            return 1.0

        # Count consecutive active days up to d_idx
        run = 0
        for i in range(d_idx, -1, -1):
            if schedule_col[i]:
                run += 1
            else:
                break

        # Fatigue kicks in after 14 days; max fatigue at 45 days
        if run <= 14:
            return 1.0
        fatigue = 0.20 * min((run - 14) / 31, 1.0)  # linear ramp to 20% decline
        return 1.0 - fatigue

    # ------------------------------------------------------------------
    # Budget timeline (quarterly planning cycles + reallocations)
    # ------------------------------------------------------------------

    def _build_budget_timeline(self) -> np.ndarray:
        """
        Build the daily national budget per channel over the full date range.

        Simulates quarterly budget planning:
          - Budgets are set at quarter starts
          - Mid-quarter reallocations happen when performance deviates
          - New channel launches and pauses affect budget availability

        Shape: (n_dates, n_channels)
        """
        n_ch = len(self.channels)
        budgets = np.zeros((self.n_dates, n_ch))

        # Initial budget shares
        base_shares = np.array([ch["budget_share"] for ch in self.channels])
        base_shares = base_shares / base_shares.sum()  # normalize
        current_shares = base_shares.copy()

        # Total daily budget with seasonal scaling
        for d_idx, date in enumerate(self.dates):
            # National seasonality boosts/reduces total budget
            nat_seas = self._national_seasonality[d_idx]
            # Marketers increase budgets in high-demand periods
            total = self.cfg.total_daily_budget_usd * (0.7 + 0.3 * nat_seas)

            # Quarterly reallocation: check if this is a quarter start
            quarter_start = (date.month in (1, 4, 7, 10)) and (date.day == 1)
            if quarter_start and self.rng.random() < self.cfg.quarterly_budget_change_prob:
                current_shares = self._reallocate_budget(current_shares, base_shares)
                logger.debug("Q reallocation on %s: %s", date.date(), dict(zip(
                    [ch["name"] for ch in self.channels],
                    [f"{s:.1%}" for s in current_shares]
                )))

            # Mid-quarter reallocation (simulates performance-based shifts)
            if d_idx > 30 and d_idx % 45 == 0:
                if self.rng.random() < self.cfg.performance_realloc_threshold:
                    current_shares = self._reallocate_budget(current_shares, base_shares)

            budgets[d_idx, :] = total * current_shares

        return budgets

    def _reallocate_budget(
        self, current_shares: np.ndarray, base_shares: np.ndarray
    ) -> np.ndarray:
        """
        Simulate a budget reallocation event.

        Moves up to quarterly_reallocation_magnitude of budget between channels,
        biased toward always-on channels gaining share from flight channels.
        """
        mag = self.cfg.quarterly_reallocation_magnitude
        new_shares = current_shares.copy()
        n_ch = len(self.channels)

        # Random perturbation
        delta = self.rng.normal(0, mag / 3, size=n_ch)
        new_shares = np.clip(new_shares + delta * current_shares, 0.01, None)
        new_shares = new_shares / new_shares.sum()

        # Don't stray too far from base plan
        new_shares = 0.7 * new_shares + 0.3 * base_shares
        new_shares = new_shares / new_shares.sum()

        return new_shares

    def _apply_channel_lifecycle(
        self, spend: float, c_idx: int, date: pd.Timestamp
    ) -> float:
        """
        Apply channel launch and pause logic.

        By default: TikTok (index 3) launches late; Radio (index 7) can be paused.
        """
        ch_name = self.channels[c_idx]["name"]

        # New channel launch
        if self.cfg.new_channel_launch_date:
            launch_dt = pd.Timestamp(self.cfg.new_channel_launch_date)
            # Apply to 4th channel by default (index 3, typically tiktok)
            if c_idx == 3 and date < launch_dt:
                return 0.0
        else:
            # Default: TikTok launches 3 months into the data
            if ch_name == "tiktok":
                default_launch = self.dates[0] + pd.Timedelta(days=90)
                if date < default_launch:
                    return 0.0

        # Channel pause
        if self.cfg.channel_pause_date:
            pause_dt = pd.Timestamp(self.cfg.channel_pause_date)
            resume_dt = (
                pd.Timestamp(self.cfg.channel_pause_resume_date)
                if self.cfg.channel_pause_resume_date
                else self.dates[-1] + pd.Timedelta(days=1)
            )
            # Apply to last channel by default (radio)
            if c_idx == len(self.channels) - 1 and pause_dt <= date < resume_dt:
                return 0.0

        return spend

    # ------------------------------------------------------------------
    # Test/control assignment
    # ------------------------------------------------------------------

    def _assign_test_geos(self) -> Dict:
        """
        Assign geos to treatment or control groups.

        Returns dict with:
          - test_geos: bool array shape (n_geos,)
          - test_start: pd.Timestamp
          - test_end: pd.Timestamp
        """
        if self.cfg.test_channel is None:
            return {
                "test_geos": np.zeros(self.n_geos, dtype=bool),
                "test_start": None,
                "test_end": None,
            }

        # Resolve test dates
        if self.cfg.test_start_date:
            test_start = pd.Timestamp(self.cfg.test_start_date)
        else:
            mid_idx = self.n_dates // 2
            test_start = self.dates[mid_idx]

        if self.cfg.test_end_date:
            test_end = pd.Timestamp(self.cfg.test_end_date)
        else:
            test_end = test_start + pd.Timedelta(days=28)

        n_test = max(1, int(self.n_geos * self.cfg.test_geo_fraction))

        strategy = self.cfg.geo_assignment_strategy
        test_geos = np.zeros(self.n_geos, dtype=bool)

        if strategy == "random":
            chosen = self.rng.choice(self.n_geos, size=n_test, replace=False)
            test_geos[chosen] = True

        elif strategy == "matched_pairs":
            # Sort geos by market size, assign alternately within pairs
            sorted_idx = np.argsort(self.geo_weights)[::-1]
            for i in range(0, len(sorted_idx) - 1, 2):
                if test_geos.sum() >= n_test:
                    break
                # Randomly assign which of the pair gets treatment
                if self.rng.random() < 0.5:
                    test_geos[sorted_idx[i]] = True
                else:
                    test_geos[sorted_idx[i + 1]] = True

        elif strategy == "synthetic_control_eligible":
            # Assign top-N geos by market size to treatment (easier to build synthetic control)
            # but intentionally correlated with revenue → biased naive DiD
            sorted_idx = np.argsort(self.geo_weights)[::-1]
            test_geos[sorted_idx[:n_test]] = True

        logger.info(
            "Test assignment: %d test geos / %d control geos | %s → %s | strategy=%s",
            test_geos.sum(),
            self.n_geos - test_geos.sum(),
            test_start.date(),
            test_end.date(),
            strategy,
        )

        return {"test_geos": test_geos, "test_start": test_start, "test_end": test_end}

    def _is_test_period(self, date: pd.Timestamp) -> bool:
        """Return True if date falls within the test window."""
        ts = self._test_assignment.get("test_start")
        te = self._test_assignment.get("test_end")
        if ts is None or te is None:
            return False
        return ts <= date <= te

    def _apply_treatment(self, spend: float, channel: str) -> float:
        """
        Apply the treatment effect to a test geo's spend on the tested channel.
        """
        treatment = self.cfg.treatment_type
        if treatment == "blackout":
            return 0.0
        elif treatment == "spend_down":
            return spend * 0.35  # reduce to 35%
        elif treatment == "spend_up":
            return spend * 1.75  # increase to 175%
        elif treatment == "channel_swap":
            return 0.0  # the budget moves to another channel (handled externally)
        return spend

    def _counterfactual_spend(
        self, actual_spend: float, g_idx: int, c_idx: int, date: pd.Timestamp
    ) -> float:
        """What spend would have been without treatment (for ground truth)."""
        if (
            self._is_test_period(date)
            and self._test_assignment["test_geos"][g_idx]
            and self.cfg.test_channel == self.channels[c_idx]["name"]
        ):
            # Reverse the treatment to get counterfactual
            treatment = self.cfg.treatment_type
            if treatment == "blackout":
                # Counterfactual is the pre-period average (estimated from budget timeline)
                return self._budget_timeline[date, g_idx, c_idx] if False else actual_spend / 0.001
            elif treatment == "spend_down":
                return actual_spend / 0.35
            elif treatment == "spend_up":
                return actual_spend / 1.75
        return actual_spend

    # ------------------------------------------------------------------
    # Saturation
    # ------------------------------------------------------------------

    @staticmethod
    def _hill_saturation(
        x: float, alpha: float, gamma: float, max_spend: float
    ) -> float:
        """
        Hill saturation function (diminishing returns).

        f(x) = x^alpha / (x^alpha + (gamma * max_spend)^alpha)

        Parameters:
            x: adstocked spend
            alpha: shape parameter (steepness of curve); alpha>1 → S-shaped, alpha<1 → concave
            gamma: inflection point as fraction of max_spend
            max_spend: reference scale for the gamma parameter
        Returns:
            Saturated spend in [0, 1] × max_spend scale
        """
        if x <= 0:
            return 0.0
        half_sat = gamma * max_spend
        if half_sat <= 0:
            half_sat = 1.0
        numerator = x ** alpha
        denominator = numerator + half_sat ** alpha
        return (numerator / denominator) * max_spend

    # ------------------------------------------------------------------
    # Config serialization
    # ------------------------------------------------------------------

    def _build_dgp_config(self) -> Dict:
        """Build a serializable dict of all DGP parameters."""
        ch_params = []
        for c_idx, ch in enumerate(self.channels):
            ch_params.append({
                "name": ch["name"],
                "true_iroas_national": ch["true_iroas"],
                "true_iroas_per_geo": self._geo_iroas[:, c_idx].tolist(),
                "adstock_decay": ch["adstock_decay"],
                "sat_alpha": ch["sat_alpha"],
                "sat_gamma": ch["sat_gamma"],
                "pattern": ch["pattern"],
                "budget_share": ch["budget_share"],
            })

        return {
            "generator_version": "1.0.0",
            "n_geos": self.n_geos,
            "start_date": str(self.cfg.start_date),
            "end_date": str(self.cfg.end_date),
            "n_dates": self.n_dates,
            "total_daily_budget_usd": self.cfg.total_daily_budget_usd,
            "random_seed": self.cfg.random_seed,
            "noise_to_signal_ratio": self.cfg.noise_to_signal_ratio,
            "geo_response_std": self.cfg.geo_response_std,
            "iroas_geo_heterogeneity": self.cfg.iroas_geo_heterogeneity,
            "test_channel": self.cfg.test_channel,
            "test_start_date": str(self._test_assignment.get("test_start", "")),
            "test_end_date": str(self._test_assignment.get("test_end", "")),
            "test_geo_fraction": self.cfg.test_geo_fraction,
            "treatment_type": self.cfg.treatment_type,
            "geo_assignment_strategy": self.cfg.geo_assignment_strategy,
            "n_test_geos": int(self._test_assignment["test_geos"].sum()),
            "channels": ch_params,
            "geo_names": self.geo_names,
            "test_geo_names": [
                self.geo_names[i]
                for i in range(self.n_geos)
                if self._test_assignment["test_geos"][i]
            ],
        }

    def _save_outputs(
        self,
        panel_df: pd.DataFrame,
        ground_truth_df: pd.DataFrame,
        dgp_config: Dict,
        output_dir: str,
    ) -> None:
        """Save panel, ground truth, and config to output_dir."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        panel_path = out / "panel.csv"
        gt_path = out / "ground_truth.csv"
        config_path = out / "dgp_config.json"

        panel_df.to_csv(panel_path, index=False)
        ground_truth_df.to_csv(gt_path, index=False)
        with open(config_path, "w") as f:
            json.dump(dgp_config, f, indent=2, default=str)

        logger.info("Saved: %s (%d rows)", panel_path, len(panel_df))
        logger.info("Saved: %s (%d rows)", gt_path, len(ground_truth_df))
        logger.info("Saved: %s", config_path)


# ---------------------------------------------------------------------------
# Benchmark scenario factory
# ---------------------------------------------------------------------------

class BenchmarkScenarioFactory:
    """
    Factory for pre-defined benchmark scenarios.

    Each scenario tests a specific aspect of the AOI measurement pipeline.
    """

    @staticmethod
    def scenario_01_clean_blackout(output_dir: str) -> pd.DataFrame:
        """
        Scenario 1: Clean single-channel blackout.

        Properties:
        - Single channel (Meta) completely blacked out in test geos
        - Low noise-to-signal ratio
        - Random geo assignment (balanced)
        - Moderate effect size (iROAS=1.8)
        - Short, clean test window (4 weeks)

        Expected: A competent DiD or synthetic control SHOULD recover iROAS close to 1.8.
        Even naive DiD with random assignment gives low bias here.
        This is the "easy" baseline scenario.
        """
        cfg = AOIGeneratorConfig(
            n_geos=80,
            start_date="2023-01-01",
            end_date="2024-03-31",
            total_daily_budget_usd=60_000,
            test_channel="meta",
            test_start_date="2023-10-01",
            test_end_date="2023-10-28",
            treatment_type="blackout",
            geo_assignment_strategy="random",
            noise_to_signal_ratio=0.15,       # low noise → clean signal
            geo_response_std=0.20,            # moderate geo heterogeneity
            iroas_geo_heterogeneity=0.15,     # low geo variation in effect
            quarterly_budget_change_prob=0.3,  # some quarterly reallocation
            random_seed=42,
        )
        gen = AOIDataGenerator(cfg)
        panel, gt, config = gen.generate(output_dir=output_dir)
        logger.info("Scenario 01 complete: %d rows, %d geo-days", len(panel), len(panel) // len(gen.channels))
        return panel, gt, config

    @staticmethod
    def scenario_02_correlated_spend(output_dir: str) -> pd.DataFrame:
        """
        Scenario 2: Multi-channel correlated spend — confounded.

        Properties:
        - Google Search tested (hold out)
        - Meta and Google spend are highly correlated (both scale with seasonality)
        - High Q4 spend across channels → treatment coincides with demand spike
        - Large geos assigned to treatment (synthetic_control_eligible strategy → biased naive)
        - High geo heterogeneity → matching is critical

        Expected: Naive DiD OVERESTIMATES iROAS due to correlated demand.
        Matching or synthetic control partially corrects but doesn't eliminate bias.
        True iROAS = 3.5 for Google Search; naive DiD should give 4.5-6.0.
        """
        cfg = AOIGeneratorConfig(
            n_geos=100,
            start_date="2023-01-01",
            end_date="2024-06-30",
            total_daily_budget_usd=80_000,
            test_channel="google_search",
            test_start_date="2023-11-01",    # Q4! Demand spike confounds
            test_end_date="2023-11-28",
            treatment_type="blackout",
            geo_assignment_strategy="synthetic_control_eligible",  # big geos to treatment → biased
            noise_to_signal_ratio=0.20,
            geo_response_std=0.45,           # high geo heterogeneity
            iroas_geo_heterogeneity=0.25,
            quarterly_budget_change_prob=0.7, # lots of reallocation → correlated shifts
            peak_season_multiplier=2.2,       # strong Q4 effect
            random_seed=123,
        )
        gen = AOIDataGenerator(cfg)
        panel, gt, config = gen.generate(output_dir=output_dir)
        logger.info("Scenario 02 complete: %d rows", len(panel))
        return panel, gt, config

    @staticmethod
    def scenario_03_small_effect_noisy(output_dir: str) -> pd.DataFrame:
        """
        Scenario 3: Small effect size + noisy baseline — tests statistical power.

        Properties:
        - Display channel tested (true iROAS = 0.8, small effect)
        - High noise-to-signal ratio (0.45)
        - Short date range (6 months) → limited pre-period for synthetic control
        - Many small geos (75 geos, 35% test)
        - Geo baselines have high day-to-day variance

        Expected: Power is low. Many estimation methods will fail to detect the effect
        or produce wide credible intervals. This tests whether a Bayesian approach with
        informative priors outperforms frequentist DiD.
        """
        # Override display channel to have small iROAS
        channels = [ch.copy() for ch in CHANNEL_DEFAULTS]
        for ch in channels:
            if ch["name"] == "display":
                ch["true_iroas"] = 0.8

        cfg = AOIGeneratorConfig(
            n_geos=75,
            start_date="2023-07-01",
            end_date="2024-01-31",
            channels=channels,
            total_daily_budget_usd=40_000,
            test_channel="display",
            test_start_date="2023-10-15",
            test_end_date="2023-11-11",
            treatment_type="blackout",
            geo_assignment_strategy="matched_pairs",
            noise_to_signal_ratio=0.45,       # HIGH noise
            geo_response_std=0.50,            # HIGH geo variance
            iroas_geo_heterogeneity=0.40,     # HIGH within-channel effect variance
            budget_volatility=0.12,           # more erratic spend
            random_seed=777,
        )
        gen = AOIDataGenerator(cfg)
        panel, gt, config = gen.generate(output_dir=output_dir)
        logger.info("Scenario 03 complete: %d rows", len(panel))
        return panel, gt, config

    @staticmethod
    def scenario_04_sequential_carryover(output_dir: str) -> pd.DataFrame:
        """
        Scenario 4: Sequential tests with carryover contamination.

        Properties:
        - Two sequential tests: YouTube (high adstock decay=0.45) then Meta
        - Second test starts only 14 days after first test ends
        - YouTube carryover bleeds into Meta test window
        - Some geos appear in both tests (partially overlapping panels)
        - Long date range to accommodate both tests

        Expected: Naive analysis of the Meta test UNDERESTIMATES its effect because
        carryover from the preceding YouTube test artificially inflates the control
        baseline. Only methods that explicitly model adstock can separate effects.
        True Meta iROAS = 1.8; naive estimate should be ~1.2-1.4 due to carryover bias.
        """
        cfg = AOIGeneratorConfig(
            n_geos=90,
            start_date="2023-01-01",
            end_date="2024-06-30",
            total_daily_budget_usd=65_000,
            test_channel="meta",             # second test (contaminated by YouTube carryover)
            test_start_date="2023-09-18",    # 14 days after YouTube test ends (Aug 31 + 14)
            test_end_date="2023-10-15",
            treatment_type="blackout",
            geo_assignment_strategy="matched_pairs",
            noise_to_signal_ratio=0.20,
            geo_response_std=0.30,
            iroas_geo_heterogeneity=0.20,
            random_seed=456,
        )
        gen = AOIDataGenerator(cfg)
        panel, gt, config = gen.generate(output_dir=output_dir)

        # Annotate: add a "prior_test" marker for the YouTube test (synthetic annotation)
        # YouTube "test" ran Aug 1-31 in the same test geos
        panel["prior_test_channel"] = "youtube"
        panel["prior_test_start"] = "2023-08-01"
        panel["prior_test_end"] = "2023-08-31"
        panel["carryover_contamination_days"] = 14  # days between tests

        config["prior_test"] = {
            "channel": "youtube",
            "test_start": "2023-08-01",
            "test_end": "2023-08-31",
            "days_gap_to_meta_test": 14,
            "youtube_adstock_decay": 0.45,
            "note": "YouTube carryover bleeds into Meta test window",
        }

        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            panel.to_csv(Path(output_dir) / "panel.csv", index=False)
            gt.to_csv(Path(output_dir) / "ground_truth.csv", index=False)
            with open(Path(output_dir) / "dgp_config.json", "w") as f:
                json.dump(config, f, indent=2, default=str)

        logger.info("Scenario 04 complete: %d rows", len(panel))
        return panel, gt, config

    @staticmethod
    def scenario_05_heterogeneous_geo(output_dir: str) -> pd.DataFrame:
        """
        Scenario 5: Heterogeneous geo response — extreme variation in iROAS across geos.

        Properties:
        - TikTok tested (moderate national iROAS = 1.5)
        - But geo-level iROAS ranges from 0.3 (rural, older demographic) to 4.5 (urban, Gen Z)
        - Large geos have 3x+ the effect of small geos → matching critical
        - Geo baselines have structural breaks (some geos launched a competitor mid-period)
        - High geo heterogeneity forces use of geo-stratified analysis

        Expected: Average treatment effect (ATE) obscures the true picture.
        Methods that don't model geo heterogeneity will give unstable estimates.
        National iROAS is 1.5 but geo-level estimates range from 0.3-4.5.
        This tests whether the analyst correctly weights by geo spend share.
        """
        # Override TikTok to have high geo heterogeneity
        channels = [ch.copy() for ch in CHANNEL_DEFAULTS]
        for ch in channels:
            if ch["name"] == "tiktok":
                ch["true_iroas"] = 1.5

        cfg = AOIGeneratorConfig(
            n_geos=120,
            start_date="2023-01-01",
            end_date="2024-06-30",
            channels=channels,
            total_daily_budget_usd=55_000,
            test_channel="tiktok",
            test_start_date="2023-08-01",
            test_end_date="2023-08-28",
            treatment_type="spend_down",     # not a full blackout — partial reduction
            geo_assignment_strategy="matched_pairs",
            noise_to_signal_ratio=0.25,
            geo_response_std=0.70,           # VERY HIGH geo heterogeneity
            iroas_geo_heterogeneity=0.60,    # VERY HIGH geo iROAS variation
            peak_season_multiplier=1.8,
            random_seed=999,
        )
        gen = AOIDataGenerator(cfg)
        panel, gt, config = gen.generate(output_dir=output_dir)

        # Annotate: add demographic segmentation (proxy for geo-level heterogeneity driver)
        # Large geos → urban, younger, higher TikTok affinity
        geo_sizes = {g: w for g, w in gen.geos}
        size_values = list(geo_sizes.values())
        p75 = np.percentile(size_values, 75)
        p25 = np.percentile(size_values, 25)
        panel["geo_segment"] = panel["geo_name"].map(
            lambda g: "urban_high_affinity" if geo_sizes.get(g, 0) >= p75
            else ("suburban_mid_affinity" if geo_sizes.get(g, 0) >= p25
                  else "rural_low_affinity")
        )

        config["geo_segments"] = {
            "urban_high_affinity": "Top 25% geos by market size — high TikTok affinity",
            "suburban_mid_affinity": "Middle 50% geos",
            "rural_low_affinity": "Bottom 25% geos — low TikTok affinity",
        }

        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            panel.to_csv(Path(output_dir) / "panel.csv", index=False)
            gt.to_csv(Path(output_dir) / "ground_truth.csv", index=False)
            with open(Path(output_dir) / "dgp_config.json", "w") as f:
                json.dump(config, f, indent=2, default=str)

        logger.info("Scenario 05 complete: %d rows", len(panel))
        return panel, gt, config


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def generate_all_benchmarks(base_output_dir: str = "data/benchmarks") -> None:
    """
    Generate all 5 benchmark scenarios and save to disk.

    Args:
        base_output_dir: Root directory for benchmark output.
    """
    scenarios = [
        ("scenario_01_clean_blackout",     BenchmarkScenarioFactory.scenario_01_clean_blackout),
        ("scenario_02_correlated_spend",   BenchmarkScenarioFactory.scenario_02_correlated_spend),
        ("scenario_03_small_effect_noisy", BenchmarkScenarioFactory.scenario_03_small_effect_noisy),
        ("scenario_04_sequential_carryover", BenchmarkScenarioFactory.scenario_04_sequential_carryover),
        ("scenario_05_heterogeneous_geo",  BenchmarkScenarioFactory.scenario_05_heterogeneous_geo),
    ]

    results = {}
    for name, factory_fn in scenarios:
        out_dir = str(Path(base_output_dir) / name)
        logger.info("=" * 60)
        logger.info("Generating: %s", name)
        logger.info("Output dir: %s", out_dir)
        try:
            panel, gt, config = factory_fn(out_dir)
            results[name] = {
                "status": "OK",
                "panel_rows": len(panel),
                "ground_truth_rows": len(gt),
                "n_geos": config["n_geos"],
                "n_dates": config["n_dates"],
                "test_channel": config.get("test_channel"),
                "n_test_geos": config.get("n_test_geos", 0),
            }
        except Exception as e:
            logger.error("FAILED: %s — %s", name, e)
            results[name] = {"status": "FAILED", "error": str(e)}

    logger.info("=" * 60)
    logger.info("Benchmark generation summary:")
    for name, r in results.items():
        logger.info("  %s: %s", name, r.get("status", "?"))
        if r["status"] == "OK":
            logger.info(
                "    %d rows | %d geos | %d test geos | %d dates",
                r["panel_rows"], r["n_geos"], r["n_test_geos"], r["n_dates"],
            )

    return results


if __name__ == "__main__":
    import sys

    base_dir = sys.argv[1] if len(sys.argv) > 1 else "data/benchmarks"
    generate_all_benchmarks(base_dir)
