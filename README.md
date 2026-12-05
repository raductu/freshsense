# FreshSense
Predictive Food Spoilage Detection and Smart Consumption Optimization — ITE351 AI & Applications group project
(Clara, Daphné, Radu, Sygne).

- **Blog (IEEE two-column):** `index.html` + `style.css` → GitHub Pages / PDF via `scripts/export_pdf.py`
- **Final steps before Dec 9:** [`docs/SUBMISSION_CHECKLIST.md`](docs/SUBMISSION_CHECKLIST.md)
- **Video script:** [`docs/VIDEO_SCRIPT.md`](docs/VIDEO_SCRIPT.md)

## Repository layout
| Path | Owner | What |
|------|-------|------|
| `src/vision/` | Clara | MobileNetV2 / EfficientNetB0 transfer learning: `train.py`, `evaluate.py` (accuracy, precision, recall, F1, confusion matrix), `plots.py`, `predict.py` |
| `notebooks/clara_cnn_training_colab.ipynb` | Clara | One-click GPU run on Colab |
| `src/tabular/` | Daphné | Simulated shelf-life dataset (`generate_dataset.py`) and RF / GB / XGBoost comparison (`train_regression.py`: MAE, RMSE, R²) |
| `app/backend/` | Radu | FastAPI: `/api/analyze`, `/api/inventory`, `/api/recipes`; priority sorting + recipe recommender |
| `app/frontend/` | Radu | React (Vite) UI: upload → freshness → days left → consume-first list → recipes |
| `index.html`, `style.css`, `scripts/update_blog.py`, `scripts/export_pdf.py` | Sygne | Blog, auto-injection of results/metadata/video, PDF export |
| `results/` | all | Metrics JSON (`results/sample/` = illustrative CNN values, used only until the real run exists) |
| `assets/figures/` | all | Figures used in the blog |
| `models/` | all | `shelf_life_best.joblib` (trained); CNN `.keras` files are git-ignored (large) |

## Status of the numbers in the blog
| Part | Status |
|------|--------|
| Shelf-life regression (Table V, Fig. 5–7) | **Measured** — real run, on the *simulated* dataset (documented in Section II-B) |
| CNN (Table IV, Fig. 2–4) | **SAMPLE placeholders** (red badge + watermark) until Clara's training run; then `python scripts/update_blog.py` |
| App screenshot (Fig. 8) | Real screenshot of the app in demo-heuristic mode; replace once the CNN is loaded |

## Quick start
```bash
pip install -r requirements-ml.txt -r app/backend/requirements.txt

# Daphné - regression
python -m src.tabular.generate_dataset
python -m src.tabular.train_regression

# Clara - CNN (needs the Kaggle dataset, see data/README.md; GPU recommended)
python -m src.vision.train --arch mobilenetv2 --data-dir data/raw/fruits
python -m src.vision.evaluate --arch mobilenetv2 --data-dir data/raw/fruits
python -m src.vision.plots
# CPU smoke test of the whole CNN pipeline without downloads:
python scripts/make_smoke_dataset.py /tmp/smoke && python -m src.vision.train --data-dir /tmp/smoke --img-size 96 --epochs 1 --fine-tune-epochs 0 --no-pretrained --model-dir /tmp/m --results-dir /tmp/r

# Radu - app
cd app/frontend && npm install && npm run build && cd ../..
uvicorn app.backend.main:app --port 8000      # http://localhost:8000  (API docs: /docs)
python -m pytest tests -q

# Sygne - blog
python scripts/update_blog.py [--video https://youtu.be/...]
python scripts/export_pdf.py                  # FreshSense_Final_Blog.pdf (A4, 2 columns)
```
