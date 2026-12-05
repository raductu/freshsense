"""Storage profiles for each food type (owner: Daphné).

The numbers below are APPROXIMATE reference values, loosely inspired by
post-harvest storage guidelines (e.g. USDA Agriculture Handbook 66) and
common household guidance. They are used to *simulate* a structured
shelf-life dataset; they are not authoritative food-safety values.

Fields
------
t_opt        optimal storage temperature (degC)
life_opt     approximate shelf life at t_opt for produce bought ripe-ready (days)
q10          rate increase for every +10 degC above t_opt (Q10 model)
rh_opt       optimal relative humidity (%)
chill_below  temperature under which chilling injury accelerates decay (degC),
             None if the food is not chilling-sensitive
"""

FOOD_PROFILES = {
    "apple":       {"t_opt": 2.0,  "life_opt": 45.0, "q10": 2.0, "rh_opt": 92, "chill_below": None},
    "banana":      {"t_opt": 14.0, "life_opt": 10.0, "q10": 2.2, "rh_opt": 90, "chill_below": 12.0},
    "orange":      {"t_opt": 5.0,  "life_opt": 35.0, "q10": 2.0, "rh_opt": 90, "chill_below": None},
    "tomato":      {"t_opt": 12.0, "life_opt": 12.0, "q10": 2.2, "rh_opt": 90, "chill_below": 10.0},
    "strawberry":  {"t_opt": 1.0,  "life_opt": 7.0,  "q10": 3.0, "rh_opt": 92, "chill_below": None},
    "lettuce":     {"t_opt": 1.0,  "life_opt": 14.0, "q10": 2.8, "rh_opt": 97, "chill_below": None},
    "bell_pepper": {"t_opt": 8.0,  "life_opt": 18.0, "q10": 2.2, "rh_opt": 92, "chill_below": 7.0},
    "cucumber":    {"t_opt": 11.0, "life_opt": 12.0, "q10": 2.2, "rh_opt": 92, "chill_below": 10.0},
}

# Typical household storage locations and their temperature ranges (degC)
STORAGE_LOCATIONS = {
    "fridge":  (2.0, 7.0),
    "pantry":  (15.0, 22.0),
    "counter": (20.0, 28.0),
}

PACKAGING_RATE = {"open": 1.00, "bag": 0.85, "sealed_container": 0.75}

FOODS = list(FOOD_PROFILES)
