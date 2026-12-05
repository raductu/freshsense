"""Remaining shelf-life estimation (Radu, wraps Daphné's regression model)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.tabular.food_profiles import FOOD_PROFILES, STORAGE_LOCATIONS

ROOT = Path(__file__).resolve().parents[2]


class ShelfLifeService:
    def __init__(self, path: Path = ROOT / "models" / "shelf_life_best.joblib"):
        self.bundle, self.mode = None, "rule-based"
        if path.exists():
            import joblib
            self.bundle = joblib.load(path)
            self.mode = f"{self.bundle['name']} ({self.bundle.get('data_kind', 'simulated')} data)"

    def predict(self, food: str, p_fresh: float, storage_location: str = "fridge",
                storage_temp_c: float | None = None, humidity_pct: float | None = None,
                packaging: str = "open", days_since_purchase: float = 1.0,
                ripeness_at_purchase: float = 0.5, bruised: bool = False) -> float:
        if storage_temp_c is None:
            lo, hi = STORAGE_LOCATIONS.get(storage_location, (4.0, 4.0)); storage_temp_c = (lo + hi) / 2
        if humidity_pct is None:
            humidity_pct = 85.0 if storage_location == "fridge" else 55.0
        if food not in FOOD_PROFILES:      # unknown food: fall back to a conservative guess
            return round(max(0.0, 5.0 * p_fresh), 1)
        row = {"food_type": food, "storage_location": storage_location, "packaging": packaging,
               "storage_temp_c": storage_temp_c, "humidity_pct": humidity_pct,
               "ripeness_at_purchase": ripeness_at_purchase, "bruised": int(bruised),
               "days_since_purchase": days_since_purchase, "visual_freshness_score": p_fresh}
        if self.bundle is not None:
            pred = float(self.bundle["pipeline"].predict(pd.DataFrame([row])[self.bundle["features"]])[0])
        else:
            from src.tabular.generate_dataset import decay_rate
            rate = decay_rate(food, storage_temp_c, humidity_pct, packaging, int(bruised))
            pred = FOOD_PROFILES[food]["life_opt"] * (1 - 0.45 * ripeness_at_purchase) / rate - days_since_purchase
        return round(max(0.0, pred), 1)
