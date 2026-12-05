# Data

## 1. Images (Clara) - not stored in git (~1 GB)
Kalluri, S. R. (2018) *Fruits fresh and rotten for classification* - Kaggle `sriramr/fruits-fresh-and-rotten-for-classification`, Zenodo doi:10.5281/zenodo.4788774.

```bash
kaggle datasets download -d sriramr/fruits-fresh-and-rotten-for-classification -p data/raw
unzip -q data/raw/fruits-fresh-and-rotten-for-classification.zip -d data/raw/fruits_zip
# pass the folder that contains train/ and test/ to --data-dir
```
Expected: 6 class folders (`freshapples ... rottenoranges`) in `train/` and `test/`.
If the per-class counts differ from Table I of the blog, update Table I (the evaluate script prints n_test).

## 2. Structured shelf-life data (Daphné) - `data/processed/shelf_life_dataset.csv`
**Simulated** with `python -m src.tabular.generate_dataset` (Q10 kinetic model + noise; see the
docstring and `src/tabular/food_profiles.py`). Real observations with the same columns can be used with
`python -m src.tabular.train_regression --data my_log.csv --data-kind real`.
