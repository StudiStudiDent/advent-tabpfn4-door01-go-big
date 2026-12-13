# Advent of TabPFN-4 — Door 1: Go Big

**Track A: Bigger is Better**  
Dataset: BTS Airline On-Time Performance (US flight delays, 2018–2022)

## What we tested

TabPFN-4 handles up to 10 million training rows. We wanted to know what that actually buys you on a real dataset with complex interactions: carrier, route, hour, season, weather cascades.

Learning curve across 10k / 100k / 500k / 2M / 10M rows, compared against XGBoost and LightGBM at each size. We also ran Autofit on a 100k sample to find the best features before scaling.

Autofit session `7cb102` found that year recovery (from month + day index) and OOF-encoded carrier×hour interactions added 4.1% ROC AUC over baseline. COVID 2020 had a 9.6% delay rate vs 17–18% in other years — the year signal alone was worth more than most feature engineering.

## How to run

```bash
pip install tabpfn-client xgboost lightgbm scikit-learn pandas
python 01_download.py          # downloads BTS data via Kaggle or direct URL
python 02_build_features.py    # feature engineering
python 03_learning_curve.py    # benchmark at 5 training sizes
python 04_autofit_run.py       # Autofit on 100k sample
```

Needs `TABPFN_TOKEN` set, or run `autofit login` first.

## Results

Best single model (Autofit): ROC AUC 0.7353 at 100k rows (+4.1% vs plain TabPFN).  
Full learning curve results in `results/learning_curve.csv` after running `03_learning_curve.py`.
