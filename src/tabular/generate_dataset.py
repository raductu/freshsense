"""Generate the structured shelf-life dataset (owner: Daphné).

No public dataset pairs *household* storage conditions with the remaining
shelf life of individual items, so FreshSense builds a simulated dataset
from a temperature-dependent decay model (Q10 / Arrhenius-style kinetics,
see Labuza [refs in blog]) plus realistic noise.

    rate        = Q10^((T - T_opt)/10) * chill * humidity * packaging * bruise
    total_life  = life_opt * (1 - 0.45 * ripeness) / rate
    remaining   = max(0, total_life - days_since_purchase) * LogNormal(0, 0.12)

The CNN freshness probability is simulated as a noisy, lagging function of
the fraction of life left, so that the regression model can later consume
the real CNN output at inference time.

Usage:
    python -m src.tabular.generate_dataset --n 6000 --out data/processed/shelf_life_dataset.csv

If you collect real observations (e.g. a fridge diary), save them with the
same columns and pass --real-csv to train_regression.py instead.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .food_profiles import FOOD_PROFILES, PACKAGING_RATE, STORAGE_LOCATIONS

COLUMNS = [
    "food_type", "storage_location", "storage_temp_c", "humidity_pct",
    "packaging", "ripeness_at_purchase", "bruised", "days_since_purchase",
    "visual_freshness_score", "remaining_shelf_life_days",
]


def decay_rate(food: str, temp: float, rh: float, packaging: str, bruised: int) -> float:
    p = FOOD_PROFILES[food]
    rate = p["q10"] ** ((temp - p["t_opt"]) / 10.0)
    if p["chill_below"] is not None and temp < p["chill_below"]:
        rate *= 1.0 + 0.15 * (p["chill_below"] - temp)  # chilling injury
    rate *= 1.0 + 0.02 * min(abs(rh - p["rh_opt"]), 40)  # humidity stress
    rate *= PACKAGING_RATE[packaging]
    rate *= 1.5 if bruised else 1.0
    return rate


def generate(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    foods = list(FOOD_PROFILES)
    locs = list(STORAGE_LOCATIONS)
    packs = list(PACKAGING_RATE)
    rows = []
    for _ in range(n):
        food = rng.choice(foods)
        loc = rng.choice(locs, p=[0.55, 0.20, 0.25])
        lo, hi = STORAGE_LOCATIONS[loc]
        temp = float(rng.uniform(lo, hi))
        rh = float(np.clip(rng.normal(85 if loc == "fridge" else 55, 12), 25, 99))
        pack = rng.choice(packs, p=[0.5, 0.35, 0.15])
        ripeness = float(rng.beta(2, 2))
        bruised = int(rng.random() < 0.15)

        rate = decay_rate(food, temp, rh, pack, bruised)
        total_life = FOOD_PROFILES[food]["life_opt"] * (1 - 0.45 * ripeness) / rate
        days = float(rng.uniform(0, 1.15 * total_life))
        remaining = max(0.0, total_life - days) * float(rng.lognormal(0, 0.12))

        frac_left = max(0.0, 1 - days / total_life)
        visual = float(np.clip(frac_left ** 0.6 + rng.normal(0, 0.08), 0, 1))

        rows.append([food, loc, round(temp, 1), round(rh, 1), pack, round(ripeness, 3),
                     bruised, round(days, 2), round(visual, 3), round(remaining, 2)])
    return pd.DataFrame(rows, columns=COLUMNS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/processed/shelf_life_dataset.csv")
    args = ap.parse_args()
    df = generate(args.n, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} rows -> {args.out}")
    print(df.describe(include="all").T.to_string())


if __name__ == "__main__":
    main()
