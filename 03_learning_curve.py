"""
Learning curve benchmark: TabPFN-4 vs XGBoost vs LightGBM
on US flight delay data at 5 training sizes.

Target: ARR_DELAY (minutes, regression), metric: MAE

Usage:
    python 03_learning_curve.py                     # full run
    python 03_learning_curve.py --quick             # 3 sizes, skip LightGBM
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

TRAIN_SIZES = [10_000, 100_000, 500_000, 2_000_000, 10_000_000]
QUICK_SIZES = [10_000, 100_000, 500_000]

TARGET = "ARR_DELAY"

FEATURE_COLS = [
    "Month", "DayofMonth", "DayOfWeek",
    "Reporting_Airline",
    "Origin", "Dest",
    "CRSDepTime",
    "CRSElapsedTime",
    "Distance",
]


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df[df[TARGET].notna()].copy()
    df[TARGET] = df[TARGET].clip(-60, 600)
    available = [c for c in FEATURE_COLS if c in df.columns]
    return df[available + [TARGET]]


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))


def run_tabpfn4(X_train, y_train, X_test):
    from tabpfn import TabPFNRegressor  # type: ignore
    model = TabPFNRegressor(device="cpu")
    model.fit(X_train, y_train)
    return model.predict(X_test)


def run_xgboost(X_train, y_train, X_test):
    import xgboost as xgb  # type: ignore
    X_tr, X_te = X_train.copy(), X_test.copy()
    for c in X_tr.select_dtypes("object").columns:
        X_tr[c] = X_tr[c].astype("category")
        X_te[c] = X_te[c].astype("category")
    model = xgb.XGBRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        enable_categorical=True, tree_method="hist", n_jobs=-1, random_state=42,
    )
    model.fit(X_tr, y_train)
    return model.predict(X_te)


def run_lightgbm(X_train, y_train, X_test):
    import lightgbm as lgb  # type: ignore
    X_tr, X_te = X_train.copy(), X_test.copy()
    for c in X_tr.select_dtypes("object").columns:
        X_tr[c] = X_tr[c].astype("category")
        X_te[c] = X_te[c].astype("category")
    model = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.05, num_leaves=63,
        n_jobs=-1, random_state=42, verbose=-1,
    )
    model.fit(X_tr, y_train)
    return model.predict(X_te)


MODELS = {"TabPFN-4": run_tabpfn4, "XGBoost": run_xgboost, "LightGBM": run_lightgbm}


def benchmark(train_df, test_df, sizes, models):
    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET].values
    if len(X_test) > 50_000:
        idx = np.random.default_rng(0).choice(len(X_test), 50_000, replace=False)
        X_test, y_test = X_test.iloc[idx], y_test[idx]

    rows = []
    for size in sizes:
        if size > len(train_df):
            print(f"  Skipping {size:,} (only {len(train_df):,} available)")
            continue
        subset = train_df.sample(n=size, random_state=42)
        X_tr, y_tr = subset.drop(columns=[TARGET]), subset[TARGET].values

        for name, fn in models.items():
            if name == "TabPFN-4" and size > 10_000_000:
                continue
            print(f"  {name} @ {size:,} rows...")
            t0 = time.time()
            try:
                preds = fn(X_tr, y_tr, X_test)
                score = mae(y_test, preds)
                elapsed = time.time() - t0
                print(f"    MAE={score:.2f} min  t={elapsed:.1f}s")
            except Exception as e:
                score, elapsed = float("nan"), time.time() - t0
                print(f"    ERROR: {e}")
            rows.append({"model": name, "train_size": size, "mae": score, "elapsed_s": elapsed})
    return pd.DataFrame(rows)


def plot_results(df):
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        return
    colors = {"TabPFN-4": "#e63946", "XGBoost": "#457b9d", "LightGBM": "#2a9d8f"}
    fig, ax = plt.subplots(figsize=(9, 5))
    for model, grp in df.groupby("model"):
        grp = grp.sort_values("train_size")
        ax.plot(grp["train_size"], grp["mae"], marker="o", label=model, color=colors.get(model))
    ax.set_xscale("log")
    ax.set_xlabel("Training rows")
    ax.set_ylabel("MAE (minutes)")
    ax.set_title("US Flight Delay — Learning Curve\nTabPFN-4 vs XGBoost vs LightGBM")
    ax.legend()
    ax.grid(True, alpha=0.3)
    out = RESULTS_DIR / "learning_curve_plot.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved → {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="3 sizes, skip LightGBM")
    args = parser.parse_args()

    train_path = DATA_DIR / "flights_train.parquet"
    test_path = DATA_DIR / "flights_test.parquet"
    if not train_path.exists():
        print("Missing data — run 01_download.py and 02_build_features.py first")
        return

    print("Loading data...")
    train_df = load_data(train_path)
    test_df = load_data(test_path)
    print(f"  Train: {len(train_df):,}  Test: {len(test_df):,}")

    sizes = QUICK_SIZES if args.quick else TRAIN_SIZES
    models = {k: v for k, v in MODELS.items() if not (args.quick and k == "LightGBM")}
    results = benchmark(train_df, test_df, sizes, models)

    out = RESULTS_DIR / "learning_curve_results.csv"
    results.to_csv(out, index=False)
    print(f"\nResults → {out}")
    print(results.to_string(index=False))
    plot_results(results)


if __name__ == "__main__":
    main()
