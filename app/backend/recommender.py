"""Consume-first prioritisation and recipe suggestions (owner: Radu)."""
from __future__ import annotations

import json
from pathlib import Path

RECIPES = json.loads((Path(__file__).parent / "recipes.json").read_text())


def urgency(item: dict) -> dict:
    d = item["remaining_days"]
    if item["freshness"] == "spoiled" and d < 0.5:
        return {"level": "discard", "label": "Check / discard", "rank": 0}
    if d <= 1:
        return {"level": "today", "label": "Eat today", "rank": 1}
    if d <= 3:
        return {"level": "soon", "label": "Eat within 3 days", "rank": 2}
    return {"level": "ok", "label": "Fresh", "rank": 3}


def prioritise(items: list[dict]) -> list[dict]:
    """Sort: urgency bucket first, then fewest remaining days, then lowest P(fresh)."""
    for it in items:
        it["urgency"] = urgency(it)
    return sorted(items, key=lambda i: (i["urgency"]["rank"], i["remaining_days"], i["p_fresh"]))


def suggest_recipes(items: list[dict], k: int = 5) -> list[dict]:
    """Score = sum of urgency weights of the inventory items a recipe uses.

    Items that must be eaten soon weigh more, so recipes that rescue them rank first.
    Spoiled items are excluded (we never recommend cooking them).
    """
    weight = {"today": 3.0, "soon": 2.0, "ok": 1.0}
    have: dict[str, float] = {}
    for it in prioritise(items):
        lvl = it["urgency"]["level"]
        if lvl in weight:
            have[it["food"]] = max(have.get(it["food"], 0), weight[lvl])
    scored = []
    for r in RECIPES:
        used = [i for i in r["ingredients"] if i in have]
        if not used:
            continue
        score = sum(have[i] for i in used) + 0.5 * len(used) / len(r["ingredients"])
        scored.append({**r, "uses": used, "missing": [i for i in r["ingredients"] if i not in have],
                       "score": round(score, 2)})
    return sorted(scored, key=lambda r: -r["score"])[:k]
