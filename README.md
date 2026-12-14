# Advent of TabPFN-4 — Door 1: Go Big

**Track A: Bigger is Better**  
Dataset: BTS Airline On-Time Performance (US flight delays, 2018–2021 training / 2022+ test)

## What we tested

How does TabPFN-4 scale on a real-world flight delay dataset with complex non-linear interactions: carrier, route, hour, season, weather cascades?

Learning curve across 10k / 100k rows for TabPFN-4, up to 2M rows for XGBoost and LightGBM. We also ran Autofit on a 100k sample to find the best features automatically.

Autofit (20 experiments, session `7cb102`) found that **year recovery** is the main driver: Month + DayOfMonth + DayOfWeek pin down the exact calendar date, so the model can recover the year. COVID 2020 had a 9.6% delay rate vs 17–19% in other years — the year signal alone was worth more than all other feature engineering combined. Additional gains came from hub-size counts (airport/route/carrier traffic) and schedule padding (actual vs. median elapsed time per route).

**Note:** year recovery only works within the 2018–2021 training range. On data from 2022+, the year cannot be inferred from Month/Day/DoW and the ~+0.031 AUC gain largely disappears.

## How to run

```bash
pip install tabpfn-client xgboost lightgbm scikit-learn pandas matplotlib huggingface-hub
export TABPFN_TOKEN=<your_token>
python 01_download.py          # downloads + splits data from HuggingFace (Zenodo-ML/US-Domestic-Flight-Arrival-Delay-2018-2024)
python 03_learning_curve.py    # learning curve: TabPFN-4 vs XGBoost vs LightGBM
python 04_autofit_run.py       # Autofit on 100k sample (requires Autofit plugin, not on PyPI)
```

## Results

### Learning curve (ROC AUC, binary: arrived ≥15 min late)

| Model | 10k | 100k | 500k | 2M |
|-------|-----|------|------|-----|
| TabPFN-4 | **0.6346** | **0.6475** | — | — |
| XGBoost | 0.6025 | 0.6378 | 0.6502 | 0.6534 |
| LightGBM | 0.5937 | 0.6309 | 0.6500 | 0.6529 |

TabPFN-4 leads at 10k and 100k (token budget reached). Tree methods surpass TabPFN-4 at 500k+ (XGBoost 0.6502 vs TabPFN-4 0.6475 at 100k) and continue scaling to 2M.

### Autofit (100k rows, 20 experiments)

| Model | ROC AUC | vs. Baseline (relative) |
|-------|---------|-------------|
| Baseline (plain TabPFN-4) | 0.7063 | — |
| Best experiment (017 `schedule_padding`) | 0.7370 | +4.4% (+0.031 AUC) |
| Ensemble (7 experiments) | **0.7379** | **+4.5% (+0.032 AUC)** |

The Autofit baseline (0.7063) is higher than the learning curve's 100k result (0.6475) for two reasons: Autofit used the full 36-feature set including all weather variables (the learning curve used 9 features), and Autofit's score is cross-validated on in-distribution 2018–2021 data while the learning curve scores on the held-out 2022+ test set (where year recovery doesn't transfer).

Full results: `results/learning_curve_results.csv` and `results/learning_curve_plot.png`.
