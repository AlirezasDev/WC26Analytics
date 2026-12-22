# WC26Analytics

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Ensemble](https://img.shields.io/badge/Models-LightGBM%20%7C%20CatBoost%20%7C%20RandomForest-informational.svg)]()
[![Accuracy](https://img.shields.io/badge/Eval%20Accuracy-59.72%25-success.svg)]()

A football match prediction and betting-odds engine targeting the 2026 World Cup and Top-5 European leagues. Combines dynamic Elo ratings, Dixon-Coles bivariate Poisson goal modeling, squad valuations, and a tree-based soft-voting ensemble (`LightGBM`, `CatBoost`, `RandomForest`).

## Overview & Architecture

```text
Historical Match & Squad Data
        │
        ▼
src/data_loader.py ──► src/elo_poisson.py (Dynamic Elo + Dixon-Coles Poisson)
        │                      │
        ▼                      ▼
src/player_profiler.py ──► src/feature_engineering.py
                               │
                               ▼
                    src/models.py (LightGBM + CatBoost + RandomForest)
                               │
                               ▼
              src/match_intelligence.py & src/wc26_engine.py (50+ Markets & Odds)
```

- **Data & Profiling (`src/data_loader.py`, `src/player_profiler.py`):** Normalizes team/player records, squad valuations, live rosters, injuries, and form blending.
- **Statistical Priors (`src/elo_poisson.py`):** Computes time-decayed dynamic Elo ratings and bivariate Poisson scoreline distributions.
- **Modeling (`src/models.py`):** Trains calibrated 3-way (Win / Draw / Loss) classifiers and exports metrics/curves to `artifacts/`.
- **Match Intelligence (`src/match_intelligence.py`, `src/wc26_engine.py`):** Generates match probabilities, fair odds, and analytical markets across group-stage and league fixtures.

## Key Features

- 3-way probabilistic match forecasting (Win / Draw / Loss) with calibrated log-loss and Brier score tracking.
- Modular feature pipeline separating Elo/Poisson ratings, player/squad profiling, and tree-ensemble training.
- Exported evaluation artifacts (`artifacts/evaluation_metrics.json`, ROC/PR curves, feature importances, and batch predictions).
- Exploratory notebook (`main.ipynb`) comparing Gradient Boosting, Random Forest, and XGBoost baselines on temporal train/test splits.

## Tech Stack

- **Core:** Python 3.10+, `pandas>=2.0.0`, `numpy>=1.24.0`, `scipy>=1.10.0`
- **ML:** `scikit-learn>=1.3.0`, `lightgbm>=4.0.0`, `catboost>=1.2.0`, `joblib>=1.3.0`
- **Visualization:** `matplotlib>=3.7.0`, `seaborn>=0.12.0`

## Quickstart

```bash
git clone https://github.com/AlirezasDev/WC26Analytics.git
cd WC26Analytics
pip install -r requirements.txt

# Run the main prediction engine wrapper
python wc26_random_forest.py
```

To explore the baseline experiments interactively, open `main.ipynb` in Jupyter.

## Project Structure

```text
WC26Analytics/
├── src/
│   ├── config.py                # Paths, constants, and model hyperparameters
│   ├── data_loader.py           # Dataset loading and name normalization
│   ├── elo_poisson.py           # Dynamic Elo & Dixon-Coles Poisson modeling
│   ├── player_profiler.py       # Squad valuation & player availability features
│   ├── feature_engineering.py   # Feature matrix construction
│   ├── models.py                # Ensemble training, calibration & serialization
│   ├── match_intelligence.py    # Analytical markets & in-play conditioning
│   └── wc26_engine.py           # End-to-end prediction & simulation engine
├── artifacts/                   # Saved evaluation JSONs, curves, and CSV outputs
├── wc26_random_forest.py        # Root entry-point wrapper
├── main.ipynb                   # Exploratory analysis and baseline benchmarks
├── PROJECT_DOCUMENTATION.md     # Detailed mathematical formulations
└── requirements.txt
```

## Evaluation Results

Metrics verified directly from `artifacts/evaluation_metrics.json`:

| Metric | Value |
|---|---|
| 3-Way Accuracy | `59.72%` |
| Log Loss | `0.8747` |
| Brier Score | `0.5234` |
| Macro OvR ROC-AUC | `0.7112` |
| Win F1 / Loss F1 / Draw F1 | `0.7013` / `0.7500` / `0.0741` |

Visual evaluation curves are stored in `artifacts/roc_curve.png`, `artifacts/pr_curve.png`, and `artifacts/feature_importances.png`.

<!-- TODO: Embed key sample prediction outputs or interactive dashboard link if deployed -->

## License & Contact

- **License:** See repository `LICENSE` file (if present); otherwise all rights reserved for educational/portfolio viewing.
- **Author:** [Alireza Sepehri](https://github.com/AlirezasDev) · [LinkedIn](https://www.linkedin.com/in/alsep/) · [alsep.ir](https://alsep.ir)
