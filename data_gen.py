"""
data_gen.py
-----------
Generates a synthetic, realistic house price dataset with complex,
non-linear relationships — mimicking real-world market dynamics.
"""

import numpy as np
import pandas as pd
from pathlib import Path

def generate_dataset(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic house price dataset.

    Features engineered to reflect real-world housing dynamics:
    - Non-linear price scaling with square footage
    - Location premium (distance to city center penalty)
    - Environmental quality premium
    - Neighborhood rating multiplier
    - Age-based depreciation with renovation bonus
    - Interaction effects between features

    Args:
        n_samples: Number of records to generate.
        seed: Random seed for reproducibility.

    Returns:
        pd.DataFrame with features and target column `price`.
    """
    rng = np.random.default_rng(seed)

    # ── Core structural features ──────────────────────────────────────────────
    sqft              = rng.integers(500, 5000, n_samples).astype(float)
    num_bedrooms      = rng.integers(1, 7, n_samples).astype(float)
    num_bathrooms     = np.clip(rng.integers(1, 5, n_samples) + rng.random(n_samples) * 0.5, 1, 5)
    garage_spaces     = rng.integers(0, 4, n_samples).astype(float)
    floors            = rng.integers(1, 4, n_samples).astype(float)
    has_pool          = rng.integers(0, 2, n_samples).astype(float)
    has_basement      = rng.integers(0, 2, n_samples).astype(float)

    # ── Age & renovation ─────────────────────────────────────────────────────
    house_age         = rng.integers(0, 80, n_samples).astype(float)
    years_since_reno  = np.where(
        rng.random(n_samples) > 0.4,
        rng.integers(0, house_age.astype(int) + 1, n_samples),
        house_age
    ).astype(float)

    # ── Location features ─────────────────────────────────────────────────────
    dist_to_center    = rng.uniform(0.5, 40.0, n_samples)           # km
    dist_to_school    = rng.uniform(0.1, 10.0, n_samples)           # km
    dist_to_hospital  = rng.uniform(0.5, 20.0, n_samples)           # km

    # ── Environmental & quality scores ────────────────────────────────────────
    air_quality       = rng.uniform(30, 100, n_samples)             # AQI-like index (higher = better)
    noise_level       = rng.uniform(30, 90, n_samples)              # dB
    green_space_pct   = rng.uniform(0, 50, n_samples)               # % of nearby land
    neighborhood_rating = rng.uniform(1, 10, n_samples)             # composite score

    # ── Market features ───────────────────────────────────────────────────────
    crime_rate        = rng.uniform(1, 100, n_samples)              # incidents per 1k residents
    school_rating     = rng.uniform(1, 10, n_samples)               # district quality
    walkability_score = rng.uniform(0, 100, n_samples)

    # ── Price model (non-linear with interaction terms) ───────────────────────
    base_price = (
        50_000
        + 85 * sqft + 0.008 * sqft**2                               # size premium (convex)
        + 12_000 * num_bedrooms
        + 18_000 * num_bathrooms
        + 8_000  * garage_spaces
        + 6_000  * floors
        + 25_000 * has_pool
        + 10_000 * has_basement
        - 900    * house_age                                         # age depreciation
        + 400    * (house_age - years_since_reno)                    # renovation premium
        - 4_500  * dist_to_center                                    # distance penalty
        - 2_000  * dist_to_school
        - 800    * dist_to_hospital
        + 1_200  * air_quality
        - 800    * noise_level
        + 500    * green_space_pct
        + 15_000 * neighborhood_rating
        - 400    * crime_rate
        + 2_500  * school_rating
        + 300    * walkability_score
        # ── Interaction effects ───────────────────────────────────────────────
        + 10 * sqft * neighborhood_rating                           # size × quality
        - 20 * dist_to_center * crime_rate                          # location × crime
        + 5_000 * has_pool * (sqft > 2500)                          # pool value only in large homes
    )

    # Multiplicative neighborhood prestige factor
    prestige_factor = 1 + 0.03 * neighborhood_rating
    price = base_price * prestige_factor

    # Add realistic market noise (~8%)
    noise = rng.normal(0, 0.08, n_samples)
    price = price * (1 + noise)

    # Floor at $50,000 — no negative/implausible prices
    price = np.clip(price, 50_000, None)

    df = pd.DataFrame({
        "sqft":               sqft,
        "num_bedrooms":       num_bedrooms,
        "num_bathrooms":      num_bathrooms.round(1),
        "garage_spaces":      garage_spaces,
        "floors":             floors,
        "has_pool":           has_pool,
        "has_basement":       has_basement,
        "house_age":          house_age,
        "years_since_reno":   years_since_reno,
        "dist_to_center":     dist_to_center.round(2),
        "dist_to_school":     dist_to_school.round(2),
        "dist_to_hospital":   dist_to_hospital.round(2),
        "air_quality":        air_quality.round(1),
        "noise_level":        noise_level.round(1),
        "green_space_pct":    green_space_pct.round(1),
        "neighborhood_rating": neighborhood_rating.round(1),
        "crime_rate":         crime_rate.round(1),
        "school_rating":      school_rating.round(1),
        "walkability_score":  walkability_score.round(1),
        "price":              price.round(0),
    })

    return df


if __name__ == "__main__":
    output_path = Path("data/house_prices.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_dataset(n_samples=5000)
    df.to_csv(output_path, index=False)

    print(f"✅ Dataset generated: {output_path}")
    print(f"   Shape  : {df.shape}")
    print(f"   Price  : ${df['price'].min():,.0f} – ${df['price'].max():,.0f}")
    print(f"   Avg    : ${df['price'].mean():,.0f}")
