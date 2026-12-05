"""FreshSense API (owner: Radu).

Run from the repository root:
    pip install -r app/backend/requirements.txt
    uvicorn app.backend.main:app --reload --port 8000
Docs: http://localhost:8000/docs     UI (after `npm run build`): http://localhost:8000
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.tabular.food_profiles import FOODS, PACKAGING_RATE, STORAGE_LOCATIONS

from .recommender import prioritise, suggest_recipes
from .shelf_life_service import ShelfLifeService
from .vision_service import VisionService

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "app" / "backend" / "inventory.json"   # tiny JSON "database" (git-ignored)

app = FastAPI(title="FreshSense API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

vision = VisionService()
shelf = ShelfLifeService()


def load_items() -> list[dict]:
    return json.loads(STORE.read_text()) if STORE.exists() else []


def save_items(items: list[dict]) -> None:
    STORE.write_text(json.dumps(items, indent=2))


@app.get("/api/health")
def health():
    return {"status": "ok", "vision_mode": vision.mode, "shelf_life_mode": shelf.mode,
            "foods": FOODS, "storage_locations": list(STORAGE_LOCATIONS), "packaging": list(PACKAGING_RATE)}


@app.post("/api/analyze")
async def analyze(image: UploadFile = File(...),
                  storage_location: str = Form("fridge"),
                  packaging: str = Form("open"),
                  days_since_purchase: float = Form(1.0),
                  storage_temp_c: Optional[float] = Form(None),
                  humidity_pct: Optional[float] = Form(None),
                  food_override: Optional[str] = Form(None),
                  add_to_inventory: bool = Form(True)):
    if storage_location not in STORAGE_LOCATIONS or packaging not in PACKAGING_RATE:
        raise HTTPException(422, "unknown storage_location or packaging")
    data = await image.read()
    if not data:
        raise HTTPException(400, "empty image")
    try:
        v = vision.predict(data)
    except Exception as e:
        raise HTTPException(400, f"could not read image: {e}")
    food = food_override or v["food"]
    days = shelf.predict(food, v["p_fresh"], storage_location, storage_temp_c, humidity_pct,
                         packaging, days_since_purchase)
    item = {"id": uuid.uuid4().hex[:8], "name": image.filename or food, "food": food,
            "freshness": v["freshness"], "confidence": round(v["confidence"], 3),
            "p_fresh": round(v["p_fresh"], 3), "remaining_days": days,
            "storage_location": storage_location, "packaging": packaging,
            "days_since_purchase": days_since_purchase, "vision_mode": vision.mode,
            "shelf_life_mode": shelf.mode, "added_at": datetime.now(timezone.utc).isoformat()}
    if add_to_inventory:
        items = load_items(); items.append(item); save_items(items)
    return prioritise([item])[0]


@app.get("/api/inventory")
def inventory():
    return prioritise(load_items())


@app.delete("/api/inventory/{item_id}")
def delete_item(item_id: str):
    items = load_items()
    keep = [i for i in items if i["id"] != item_id]
    if len(keep) == len(items):
        raise HTTPException(404, "not found")
    save_items(keep)
    return {"deleted": item_id}


@app.delete("/api/inventory")
def clear_inventory():
    save_items([])
    return {"cleared": True}


@app.post("/api/inventory/demo")
def seed_demo():
    """Add a few example items (no image) so the priority list and recipes can be shown."""
    examples = [("banana", 0.35, "counter", 5), ("tomato", 0.8, "counter", 1), ("apple", 0.95, "fridge", 4),
                ("strawberry", 0.6, "fridge", 3), ("orange", 0.9, "pantry", 2), ("cucumber", 0.75, "fridge", 6)]
    items = load_items()
    for food, pf, loc, d in examples:
        items.append({"id": uuid.uuid4().hex[:8], "name": f"{food} (demo)", "food": food,
                      "freshness": "fresh" if pf >= 0.5 else "spoiled", "confidence": round(max(pf, 1 - pf), 3),
                      "p_fresh": pf, "remaining_days": shelf.predict(food, pf, loc, days_since_purchase=d),
                      "storage_location": loc, "packaging": "open", "days_since_purchase": d,
                      "vision_mode": "demo-seed", "shelf_life_mode": shelf.mode,
                      "added_at": datetime.now(timezone.utc).isoformat()})
    save_items(items)
    return prioritise(items)


@app.get("/api/recipes")
def recipes(k: int = 5):
    return suggest_recipes(load_items(), k)


# Serve the built React app (app/frontend/dist) on "/" when it exists
_dist = ROOT / "app" / "frontend" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="frontend")
