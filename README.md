# Advent of TabPFN-4 — Door 1: Go Big

**Track: "Get the most out of it"**  

Dataset: BTS Airline On-Time Performance (US flight delays, 2018–2021 training / 2022+ test)

## Setup

TabPFN-4 scaling on the BTS Airline On-Time Performance dataset was benchmarked across training sizes from 10k to 300k rows. XGBoost and LightGBM were run at all sizes up to 2M as reference baselines. The task is binary classification (ArrDel15: flight arrived ≥15 min late), scored by ROC-AUC on a held-out 2022+ test set.

9 features: Month, DayofMonth, DayOfWeek, Reporting_Airline, Origin, Dest, CRSDepTime, CRSElapsedTime, Distance. TabPFN-4 token budget constrains the row × feature product; at 9 features, the limit falls at approximately 400k rows.

Autofit (TabPFN-4 `v4_default`, automated feature engineering, session `7cb102`) was run separately on a 100k sample with the full 36-feature set including weather variables.

Autofit discovered that **year recovery** is the main feature engineering lever: Month + DayofMonth + DayOfWeek together pin down the exact calendar date within 2018–2021 (1,461 unique combinations, confirmed empirically in the training set). COVID 2020 had a 9.6% delay rate vs. 17–19% in other years — the year signal alone was worth more than all other feature engineering combined. Additional gains came from hub-size counts (airport/route/carrier traffic) and schedule padding (actual vs. median elapsed time per route). Year recovery drove the largest single-feature gain; experiment 017 (`schedule_padding`) is the best-scoring complete pipeline in the session.

**Note on year recovery:** The signal only works within the 2018–2021 training range. On 2022+ test data, the same date combinations map to different years, so the inferred year is wrong and the gain does not transfer.

## Results

### Learning curve (ROC-AUC, test set: 2022+)

| Model | 10k | 50k | 100k | 300k | 500k | 2M |
|-------|-----|-----|------|------|------|----|
| TabPFN-4 | **0.6346** | — | **0.6475** | **0.6509** | — | — |
| XGBoost | 0.6025 | — | 0.6378 | — | 0.6502 | 0.6534 |
| LightGBM | 0.5937 | — | 0.6309 | — | 0.6500 | 0.6529 |
| SAP-RPT-1.6 | 0.5237 | 0.6583 | 0.6436 | — | — | — |

TabPFN-4 leads both tree methods at 10k and 100k (direct comparison). At 300k, TabPFN-4 (0.6509) is comparable to XGBoost at 500k (0.6502), competitive with tree methods up to its token budget ceiling. XGBoost first surpasses TabPFN-4's 300k result between 500k and 2M rows.

SAP-RPT-1.6 uses pure in-context learning with no training step: the context window holds labeled examples and the model predicts query rows directly. RPT reaches 0.6583 at a 50k-row context, outperforming TabPFN-4 at 300k and roughly matching XGBoost at 500k. RPT's curve is non-monotonic: it dips at 2048 (0.5989) and recovers from 5k onward, possibly due to per-class reweighting at exact context boundaries. At 10k rows the two models are within 0.004 AUC (TabPFN-4: 0.6346, RPT: 0.6436).


### Autofit on 100k (cross-validated on 2018–2021)

| Model | ROC-AUC | vs. Baseline (relative) |
|-------|---------|-------------------------|
| Baseline (plain TabPFN-4) | 0.7063 | — |
| Best experiment (017 `schedule_padding`) | 0.7370 | +4.4% (+0.031 AUC) |
| Ensemble (7 experiments) | **0.7379** | **+4.5% (+0.032 AUC)** |

The Autofit baseline (0.7063) is higher than the learning curve's 100k result (0.6475) for three reasons: Autofit used the full 36-feature set including all weather variables; its score is cross-validated on in-distribution 2018–2021 data while the learning curve scores on the held-out 2022+ test set; and year recovery contributes to the CV baseline score but cannot transfer to 2022+.

Full results: `results/learning_curve_results.csv` and `results/learning_curve_plot.png`.

## How to run

Step 4 requires the Autofit Claude Code plugin (not on PyPI) and starts a **new** session — it will not reproduce session `7cb102`'s scores. To reproduce the exact CV results, use `autofit retrain 7cb102` instead.

```bash
pip install tabpfn-client xgboost lightgbm scikit-learn pandas matplotlib huggingface-hub requests
export TABPFN_TOKEN=<your_token>
export ANTHROPIC_API_KEY=<your_key>          # required for step 4
export SAP_RPT_TOKEN=<your_rpt_token>        # required for step 5
python 01_download.py                        # downloads + splits data from HuggingFace (Zenodo-ML/US-Domestic-Flight-Arrival-Delay-2018-2024)
python 03_learning_curve.py                  # TabPFN-4 up to 100k + tree methods up to 2M
python 03b_extend_tabpfn.py                  # TabPFN-4 at 300k rows (appends to results CSV)
python 04_autofit_run.py                     # starts new Autofit session; or: autofit retrain 7cb102
python 05_rpt_benchmark.py                   # SAP RPT 1.6 in-context learning benchmark
```
