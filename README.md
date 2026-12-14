# Advent of TabPFN-4 — Door 1: Go Big

**Track A: Bigger is Better**  
Dataset: BTS Airline On-Time Performance (US flight delays, 2018–2021 training / 2022+ test)

## Setup

TabPFN-4 scaling on the BTS Airline On-Time Performance dataset was benchmarked across training sizes from 10k to 300k rows. XGBoost and LightGBM were run at all sizes up to 2M as reference baselines. The task is binary classification (ArrDel15: flight arrived ≥15 min late), scored by ROC-AUC on a held-out 2022+ test set.

9 features: Month, DayofMonth, DayOfWeek, Reporting_Airline, Origin, Dest, CRSDepTime, CRSElapsedTime, Distance. TabPFN-4 token budget constrains the row × feature product; at 9 features, the limit falls at approximately 400k rows.

Autofit (TabPFN-4 `v4_default`, automated feature engineering, session `7cb102`) was run separately on a 100k sample with the full 36-feature set including weather variables.

Autofit discovered that **year recovery** is the main feature engineering lever: Month + DayofMonth + DayOfWeek together pin down the exact calendar date within 2018–2021 (1,461 unique combinations), allowing the model to infer the year. COVID 2020 had a 9.6% delay rate vs. 17–19% in other years — the year signal alone was worth more than all other feature engineering combined. Additional gains came from hub-size counts (airport/route/carrier traffic) and schedule padding (actual vs. median elapsed time per route).

**Note on year recovery:** The signal only works within the 2018–2021 training range. On 2022+ test data, the same date combinations map to different years, so the inferred year is wrong and the gain does not transfer.

## Results

### Learning curve (ROC-AUC, test set: 2022+)

| Model | 10k | 100k | 300k | 500k | 2M |
|-------|-----|------|------|------|----|
| TabPFN-4 | **0.6346** | **0.6475** | **0.6509** | — | — |
| XGBoost | 0.6025 | 0.6378 | — | 0.6502 | 0.6534 |
| LightGBM | 0.5937 | 0.6309 | — | 0.6500 | 0.6529 |

TabPFN-4 leads across all tested sizes (10k–300k). At 300k, TabPFN-4 (0.6509) still outperforms XGBoost at 500k (0.6502). XGBoost overtakes at 2M (0.6534). TabPFN-4 token budget is reached at approximately 400k rows with 9 features.

### Autofit on 100k (cross-validated on 2018–2021)

| Model | ROC-AUC | vs. Baseline (relative) |
|-------|---------|-------------------------|
| Baseline (plain TabPFN-4) | 0.7063 | — |
| Best experiment (017 `schedule_padding`) | 0.7370 | +4.4% (+0.031 AUC) |
| Ensemble (7 experiments) | **0.7379** | **+4.5% (+0.032 AUC)** |

The Autofit baseline (0.7063) is higher than the learning curve's 100k result (0.6475) for two reasons: Autofit used the full 36-feature set including all weather variables, and its score is cross-validated on in-distribution 2018–2021 data while the learning curve scores on the held-out 2022+ test set (where year recovery does not transfer).

Full results: `results/learning_curve_results.csv` and `results/learning_curve_plot.png`.

## How to run

```bash
pip install tabpfn-client xgboost lightgbm scikit-learn pandas matplotlib huggingface-hub
export TABPFN_TOKEN=<your_token>
python 01_download.py          # downloads + splits data from HuggingFace (Zenodo-ML/US-Domestic-Flight-Arrival-Delay-2018-2024)
python 03_learning_curve.py    # learning curve: TabPFN-4 vs XGBoost vs LightGBM
python 03b_extend_tabpfn.py    # TabPFN-4 at 300k rows (appends to results CSV)
python 04_autofit_run.py       # Autofit on 100k sample (requires Autofit plugin, not on PyPI)
```
