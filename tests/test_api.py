"""API tests: python -m pytest tests -q   (run from repo root)"""
import io

from fastapi.testclient import TestClient
from PIL import Image

import app.backend.main as m


def _img(rgb):
    b = io.BytesIO(); Image.new("RGB", (120, 120), rgb).save(b, "PNG"); return b.getvalue()


def test_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "STORE", tmp_path / "inv.json")
    c = TestClient(m.app)
    assert c.get("/api/health").json()["status"] == "ok"
    r = c.post("/api/analyze", files={"image": ("banana.png", _img((235, 210, 50)), "image/png")},
               data={"storage_location": "counter", "days_since_purchase": "2"})
    assert r.status_code == 200, r.text
    it = r.json()
    assert it["food"] == "banana" and it["freshness"] == "fresh" and it["remaining_days"] >= 0
    r = c.post("/api/analyze", files={"image": ("old.png", _img((70, 45, 20)), "image/png")},
               data={"food_override": "banana", "storage_location": "counter", "days_since_purchase": "8"})
    assert r.json()["freshness"] == "spoiled"
    c.post("/api/inventory/demo")
    inv = c.get("/api/inventory").json()
    ranks = [i["urgency"]["rank"] for i in inv]
    assert ranks == sorted(ranks)
    recs = c.get("/api/recipes").json()
    assert recs and all(r["uses"] for r in recs)
    assert c.delete(f"/api/inventory/{inv[0]['id']}").status_code == 200
