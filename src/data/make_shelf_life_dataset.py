"""Generation du jeu tabulaire SYNTHETIQUE de duree de vie (partie 3, Regression).

POURQUOI SYNTHETIQUE ?
Nous n'avons trouve aucun jeu public, ouvert et telechargeable, qui associe pour les
memes fruits : image + temperature + humidite + duree de vie restante mesuree en jours
(recherche du 2 dec. 2026, detail dans docs/donnees_note_clara.md). Les donnees ci-dessous
sont donc SIMULEES a partir de deux sources publiques citees, plus des hypotheses
explicitement signalees "HYPOTHESE".

SOURCES
[S1] USDA FSIS, "FoodKeeper Data", donnees ouvertes (CC0 1.0), version 128 du
     6 sept. 2018, https://catalog.data.gov/dataset/fsis-foodkeeper-data
     -> durees de conservation au refrigerateur (min/max) par fruit,
        recopiees dans data/reference/foodkeeper_produce.csv.
[S2] USDA FSIS, "Refrigeration and Food Safety" : "Refrigerators should be set to
     maintain a temperature of 40 °F or below."
     https://www.fsis.usda.gov/food-safety/safe-food-handling-and-preparation/food-safety-basics/refrigeration
     -> on associe les durees FoodKeeper "refrigerateur" a T_ref = 40 °F = 4,44 °C.
[S3] Kader A. A., Rolle R. S. (2004), "The role of post-harvest management in assuring
     the quality and safety of horticultural produce", FAO Agricultural Services
     Bulletin 152, Rome, ISBN 92-5-105137-2, section 3.2 et tableau 1,
     https://www.fao.org/4/y5431e/y5431e04.htm
     -> Q10 supposes : 3,0 (0-10 °C), 2,5 (10-20 °C), 2,0 (20-30 °C), 1,5 (30-40 °C),
        pour un produit NON sensible au froid ; plage d'HR conseillee pour les fruits :
        85 a 95 %.

MODELE
  L(T)          = duree de vie relative a T, calculee avec les Q10 de [S3]
                  (Q10 constant dans chaque tranche de 10 °C, L(0 °C) = 100).
  D_ref         ~ Uniforme(min_days, max_days) de FoodKeeper (refrigerateur) [S1]
  D_total(T,HR) = D_ref * L(T) / L(4,44 °C) * h(HR) * bruit
  h(HR)         HYPOTHESE : 1 dans [85, 95] % ([S3]) ; decroit lineairement en dehors
                (0,70 a 40 % d'HR, 0,90 a 100 % d'HR). [S3] decrit l'effet de l'HR
                seulement qualitativement : ces coefficients ne sont PAS sources.
  bruit         HYPOTHESE : log-normal, sigma = 0,10 (variabilite variete/maturite).
  jours_ecoules ~ Uniforme(0, 1,2 * D_total)
  CIBLE  remaining_days = max(0, D_total - jours_ecoules)
  p_fresh       HYPOTHESE : simule la probabilite "frais" que sortirait le CNN de la
                partie 2 : clip(remaining/D_total + N(0, 0,15), 0, 1).

LIMITES (a dire a l'oral)
* Temperature et HR supposees constantes pendant tout le stockage.
* Les Q10 de [S3] valent pour un produit non sensible au froid ; banane, goyave et
  agrumes sont sensibles au froid (dommages en dessous d'un certain seuil) : le modele
  ne represente pas ce phenomene.
* Pour banane et goyave, FoodKeeper donne la duree au refrigerateur d'un fruit DEJA MUR.
* Jujube : absent de FoodKeeper -> exclu de la regression (on ne sait pas).
* Conversion des unites FoodKeeper : 1 semaine = 7 j, 1 mois = 30 j (convention).

Usage :
    python src/data/make_shelf_life_dataset.py --n 20000 --out data/shelf_life_synthetic.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
REF_CSV = REPO / "data" / "reference" / "foodkeeper_produce.csv"

T_REF_C = (40 - 32) * 5 / 9  # 40 °F [S2] = 4,444 °C
# [S3] tableau 1 : (borne basse, borne haute, Q10)
Q10_BANDS = [(0.0, 10.0, 3.0), (10.0, 20.0, 2.5), (20.0, 30.0, 2.0), (30.0, 40.0, 1.5)]
RH_OPT = (85.0, 95.0)  # [S3]

# --- HYPOTHESES (non sourcees, modifiables) ---
RH_FACTOR_AT_40 = 0.70
RH_FACTOR_AT_100 = 0.90
NOISE_SIGMA = 0.10
P_FRESH_SIGMA = 0.15
T_RANGE = (0.0, 30.0)
RH_RANGE = (40.0, 100.0)


def relative_life(temp_c: np.ndarray) -> np.ndarray:
    """Duree de vie relative (100 a 0 °C) avec les Q10 par tranche de [S3]."""
    t = np.clip(np.asarray(temp_c, dtype=float), 0.0, 40.0)
    out = np.full_like(t, 100.0)
    for lo, hi, q10 in Q10_BANDS:
        span = np.clip(t - lo, 0.0, hi - lo)
        out = out / q10 ** (span / 10.0)
    return out


def humidity_factor(rh: np.ndarray) -> np.ndarray:
    """HYPOTHESE : 1 dans la plage FAO 85-95 %, lineaire en dehors."""
    rh = np.asarray(rh, dtype=float)
    lo, hi = RH_OPT
    f = np.ones_like(rh)
    below = rh < lo
    f[below] = 1 - (1 - RH_FACTOR_AT_40) * (lo - rh[below]) / (lo - 40.0)
    above = rh > hi
    f[above] = 1 - (1 - RH_FACTOR_AT_100) * (rh[above] - hi) / (100.0 - hi)
    return np.clip(f, 0.05, 1.0)


def load_reference() -> dict[str, tuple[float, float]]:
    ref = {}
    with open(REF_CSV, newline="") as f:
        for row in csv.DictReader(f):
            if row["storage"] == "refrigerator" and row["min_days"]:
                ref[row["fruit"]] = (float(row["min_days"]), float(row["max_days"]))
    return ref


def generate(n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    ref = load_reference()
    fruits = sorted(ref)
    fruit = rng.choice(fruits, size=n)
    temp = rng.uniform(*T_RANGE, size=n)
    rh = rng.uniform(*RH_RANGE, size=n)
    lo = np.array([ref[f][0] for f in fruit])
    hi = np.array([ref[f][1] for f in fruit])
    d_ref = rng.uniform(lo, hi)
    noise = rng.lognormal(0.0, NOISE_SIGMA, size=n)
    d_total = d_ref * relative_life(temp) / relative_life(np.array([T_REF_C]))[0] * humidity_factor(rh) * noise
    elapsed = rng.uniform(0, 1.2 * d_total)
    remaining = np.maximum(0.0, d_total - elapsed)
    p_fresh = np.clip(remaining / d_total + rng.normal(0, P_FRESH_SIGMA, size=n), 0, 1)
    u = rng.random(n)
    split = np.where(u < 0.70, "train", np.where(u < 0.85, "val", "test"))

    return [
        {
            "fruit": fruit[i],
            "temperature_c": round(float(temp[i]), 2),
            "humidity_pct": round(float(rh[i]), 1),
            "days_elapsed": round(float(elapsed[i]), 2),
            "p_fresh": round(float(p_fresh[i]), 3),
            "is_spoiled": int(remaining[i] <= 0),
            "remaining_days": round(float(remaining[i]), 2),
            "total_shelf_life_days": round(float(d_total[i]), 2),
            "split": split[i],
            "synthetic": 1,
        }
        for i in range(n)
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=REPO / "data" / "shelf_life_synthetic.csv")
    args = ap.parse_args()

    rows = generate(args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} lignes SYNTHETIQUES ecrites dans {args.out}")
    print(f"T_ref = {T_REF_C:.2f} °C ; L(T_ref) = {relative_life(np.array([T_REF_C]))[0]:.1f}")
    for t in (0, 4.44, 10, 20, 30):
        print(f"  facteur duree de vie a {t:5.2f} °C vs refrigerateur : "
              f"{relative_life(np.array([t]))[0] / relative_life(np.array([T_REF_C]))[0]:.3f}")


if __name__ == "__main__":
    main()
