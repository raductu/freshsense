# freshsense
Predictive Food Spoilage Detection and Smart Consumption Optimization

## Partie 1 — Données

| Fichier | Rôle |
|---|---|
| `src/data/download_images.py` | Télécharge les 3 200 images originales (Sultana et al., Mendeley Data 2022, CC BY 4.0) et vérifie le SHA-256 |
| `src/data/prepare_images.py` | Split stratifié 70/15/15, redimensionnement 224×224, `manifest.csv`, `stats.json` |
| `src/data/load_images.py` | Chargement Keras + normalisation selon le réseau + augmentation (train seulement) |
| `src/data/make_shelf_life_dataset.py` | Génère `data/shelf_life_synthetic.csv` (**données synthétiques**, sources citées dans le script) |
| `data/reference/` | Valeurs USDA FoodKeeper et Q10 FAO utilisées, avec identifiants |
| `notebooks/01_donnees_colab.ipynb` | Tout exécuter sur Colab / Kaggle |
| `docs/donnees_note_clara.md` | Explications, sources, limites, questions d'oral |
| `docs/blog_section_II.md` | Texte proposé pour la section II du blog |

Les images (`data/raw/`, `data/processed/`) ne sont pas versionnées : elles se régénèrent avec les scripts.
