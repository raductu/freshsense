# Final submission checklist - deadline **Wednesday 9 December 2026**
(LMS upload of the final blog PDF + printed copy for the oral presentation)

All commands run from the repository root.

## 0. Setup (once, ~10 min)
```bash
git clone https://github.com/daphne-gt/freshsense.git && cd freshsense
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-ml.txt -r app/backend/requirements.txt pypdf playwright
python -m playwright install chromium
```

## 1. Clara - real CNN run (by Dec 7, ~45 min on Colab GPU)  ⚠ required
- [ ] Open `notebooks/clara_cnn_training_colab.ipynb` in Google Colab (GPU runtime), run all cells.
      (Local alternative: see `data/README.md` + `python -m src.vision.train/evaluate` for both archs.)
- [ ] Copy back `results/cnn_metrics_*.json`, `results/history_*.json`, `models/freshness_mobilenetv2.keras`
      and `models/freshness_mobilenetv2_classes.json`.
- [ ] `python -m src.vision.plots && python scripts/update_blog.py`
      → Table IV must now show a green **MEASURED** badge, and Fig. 2–4 have no SAMPLE watermark.
- [ ] Re-read Section IV-A and the Fig. 2/4 captions (marked `<!-- VERIFY -->` in index.html):
      adjust the wording if the real results differ (e.g. which fruit is hardest).
- [ ] Check Table I counts against the downloaded dataset.

## 2. Daphné - regression (done, re-run optional)
- [x] Results already measured: `results/regression_metrics.json`, Fig. 5–7, `models/shelf_life_best.joblib`.
- [ ] Optional re-run: `python -m src.tabular.generate_dataset && python -m src.tabular.train_regression && python scripts/update_blog.py`
      (if the best model changes, adjust the hard-coded "XGBoost" wording in Section IV-B / VI).

## 3. Radu - app screenshots (after step 1)
```bash
cd app/frontend && npm install && npm run build && cd ../..
uvicorn app.backend.main:app --port 8000          # open http://localhost:8000
```
- [ ] Banner "Demo mode" must be **gone** (the trained CNN is loaded from `models/`).
- [ ] Upload a real fresh and a real rotten fruit photo, click "Load demo items", take a full-window screenshot.
- [ ] Save it as `assets/figures/app_screenshot_dev.png` (overwrite) and edit the Fig. 8 caption
      (remove "development screenshot … demo heuristic mode").
- [ ] `python -m pytest tests -q` passes.

## 4. Sygne - metadata, video link, PDF
- [ ] Fill `docs/members.json` (surnames, departments, emails; check university name) →
      `python scripts/update_blog.py` → output must say **"No placeholders left."**
- [ ] Record the video with `docs/VIDEO_SCRIPT.md` (< 10 min), upload to YouTube as **Unlisted**.
- [ ] `python scripts/update_blog.py --video https://youtu.be/XXXXXXXXXXX`
- [ ] Export the PDF: `python scripts/export_pdf.py --png` → `FreshSense_Final_Blog.pdf` must report **≥ 4 pages**
      (currently 8). Open it and check: two columns, no yellow boxes, no SAMPLE badges, figures readable.
      Manual alternative: open `index.html` in Chrome → Ctrl/Cmd+P → Save as PDF, A4, Margins Default,
      Scale 100, **Background graphics on**.
- [ ] Publish the blog: GitHub repo → Settings → Pages → Deploy from branch `main` / root
      → blog at `https://daphne-gt.github.io/freshsense/`.

## 5. Commit & submit (Dec 8 evening at the latest)
```bash
git add -A && git commit -m "Final results, screenshots, metadata and video link" && git push
```
- [ ] Upload `FreshSense_Final_Blog.pdf` to LMS (name it e.g. `ITE351_FreshSense_Final.pdf`).
- [ ] Print one copy (A4, double-sided OK, colour preferred for the figures).
- [ ] Dec 9: oral presentation, Building 304, Room 214 - check the time slot in the course spreadsheet;
      bring the printed copy and a laptop with the app running (backup: the video).
