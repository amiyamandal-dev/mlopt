"""
Updated Single-Node Speed Benchmark Matrix using LightGBM on HIGGS Dataset
- Replaces XGBoost with LightGBM (faster training, similar/high accuracy)
- Polars for loading, drops rows with -999.0
- Fixed 1% test set
- Benchmarks 1%, 3%, 6%, 9%, 12% training fractions
- Produces speed & accuracy matrix
"""

import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

warnings.filterwarnings("ignore")


def load_higgs_data(data_path: Path):
    """Load and clean Higgs data: drop rows with any -999.0"""
    print(f"Loading data from {data_path}...")

    df = pl.read_csv(
        data_path,
        has_header=False,
        new_columns=["label"] + [f"feature_{i}" for i in range(28)],
    )

    print(f"  Initially loaded {len(df):,} samples")

    feature_cols = [col for col in df.columns if col.startswith("feature_")]

    print("  Marking -999.0 as missing and dropping rows...")
    df = df.with_columns([
        pl.when(pl.col(col) == -999.0)
          .then(None)
          .otherwise(pl.col(col))
          .alias(col)
        for col in feature_cols
    ])

    initial_rows = len(df)
    df = df.drop_nulls()
    dropped_rows = initial_rows - len(df)

    print(f"  Dropped {dropped_rows:,} rows ({dropped_rows / initial_rows:.2%})")
    print(f"  Clean samples: {len(df):,}")

    # Labels are already 0 (background) / 1 (signal) — perfect for LightGBM
    df = df.with_columns(pl.col("label").cast(pl.Int8))

    return df, feature_cols


def benchmark_speed(train_sizes_frac, n_test_frac=0.01, n_repeats=3):
    """
    Run speed benchmark with LightGBM on varying training sizes.
    """
    data_path = Path("data/HIGGS.csv")
    full_df, feature_cols = load_higgs_data(data_path)
    n_total_clean = len(full_df)

    print(f"\nTotal clean samples: {n_total_clean:,}")

    # Shuffle once (reproducible)
    shuffled_df = full_df.sample(fraction=1.0, shuffle=True, seed=42)

    # Fixed test set (1% of clean data)
    n_test = int(n_test_frac * n_total_clean)
    test_df = shuffled_df.slice(0, n_test)

    X_test = test_df[feature_cols].to_numpy()
    y_test = test_df["label"].to_numpy()  # 0/1

    scaler = StandardScaler()
    scaler.fit(X_test)
    X_test_scaled = scaler.transform(X_test)

    results = []

    print("\n" + "="*80)
    print("LIGHTGBM SPEED BENCHMARK MATRIX")
    print("="*80)

    for frac in train_sizes_frac:
        n_train = int(frac * n_total_clean)
        if n_train == 0:
            continue

        print(f"\nBenchmarking with {frac:.1%} of data → {n_train:,} training samples")

        train_times = []
        accuracies = []

        for repeat in range(n_repeats):
            print(f"  Run {repeat + 1}/{n_repeats}...", end=" ")

            # Different slice per repeat to avoid overlap bias
            start_idx = n_test + (repeat * n_train) % (n_total_clean - n_test - n_train)
            train_df = shuffled_df.slice(start_idx, n_train)

            X_train = train_df[feature_cols].to_numpy()
            y_train = train_df["label"].to_numpy()

            X_train_scaled = scaler.transform(X_train)

            # LightGBM Dataset objects for faster training
            lgb_train = lgb.Dataset(X_train_scaled, label=y_train)
            lgb_valid = lgb.Dataset(X_test_scaled, label=y_test, reference=lgb_train)

            params = {
                "objective": "binary",
                "metric": "binary_logloss",
                "learning_rate": 0.1,
                "num_leaves": 255,          # Larger than XGBoost max_depth equivalent
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 5,
                "verbose": -1,
                "seed": 42 + repeat,
                "n_jobs": -1,
            }

            start_time = time.time()
            model = lgb.train(
                params,
                lgb_train,
                num_boost_round=300,
                valid_sets=[lgb_valid],
                callbacks=[lgb.early_stopping(20, verbose=False)],
            )
            train_time = time.time() - start_time

            # Predict on test set
            y_pred_prob = model.predict(X_test_scaled)
            y_pred = (y_pred_prob > 0.5).astype(int)

            acc = accuracy_score(y_test, y_pred)

            train_times.append(train_time)
            accuracies.append(acc)

            print(f"Time: {train_time:.1f}s | Acc: {acc:.4f}")

        avg_time = np.mean(train_times)
        std_time = np.std(train_times)
        avg_acc = np.mean(accuracies)
        throughput = n_train / avg_time

        results.append({
            "Train Fraction": f"{frac:.1%}",
            "Train Samples": f"{n_train:,}",
            "Avg Train Time (s)": f"{avg_time:.1f} ± {std_time:.1f}",
            "Throughput (samples/sec)": f"{throughput:,.0f}",
            "Test Accuracy": f"{avg_acc:.4f}",
        })

    results_df = pd.DataFrame(results)
    print("\n" + "="*80)
    print("FINAL LIGHTGBM SPEED & ACCURACY MATRIX")
    print("="*80)
    print(results_df.to_string(index=False))

    output_path = "output/lightgbm_speed_benchmark_matrix.csv"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)
    print(f"\nResults matrix saved to: {output_path}")

    return results_df


if __name__ == "__main__":
    train_fractions = [0.01, 0.03, 0.06, 0.09, 0.12]
    benchmark_speed(train_fractions, n_repeats=3)