# Predicting Steam Game User Ratings (ML Final Project)

Predicts a game's positive-review share from its metadata (price, genres, tags,
platforms, release year, etc.) using the Steam Games Dataset (Kaggle).

## How to run
1. Download `games.csv` from Kaggle (link in data/README.md) into `data/`
2. `pip install -r requirements.txt`
3. Run `notebooks/01_eda.ipynb`, then `notebooks/02_model.ipynb`

## Structure
- `data/`: dataset not tracked
- `src/pipeline.py`: loading and feature engineering
- `notebooks/`: EDA and modeling
- `figures/`: saved plots and result tables