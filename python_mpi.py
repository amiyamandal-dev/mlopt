"""
MPI-Distributed Speed Benchmark Matrix using LightGBM on HIGGS Dataset
- Assumes LightGBM is built and installed with MPI support (pip install lightgbm --config-settings=cmake.define.USE_MPI=ON)
- Uses LightGBM's native data-parallel distributed training via MPI
- Polars for efficient loading
- Drops rows with any -999.0
- Fixed global 1% test set (distributed)
- Benchmarks varying train fractions: 1%, 3%, 6%, 9%, 12%
- Only rank 0 prints/saves the matrix
"""

import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pandas as pd
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from mpi4py import MPI

warnings.filterwarnings("ignore")

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def load_and_clean_data(data_path: Path) -> tuple[pl.DataFrame, list[str]]:
    if rank == 0:
        print(f"Loading and cleaning data from {data_path}...")

    df = pl.read_csv(
        data_path,
        has_header=False,
        new_columns=["label"] + [f"feature_{i}" for i in range(28)],
    )

    if rank == 0:
        print(f"  Total rows loaded: {len(df):,}")

    feature_cols = [c for c in df.columns if c.startswith("feature_")]

    df = df.with_columns([
        pl.when(pl.col(c) == -999.0).then(None).otherwise(pl.col(c)).alias(c)
        for c in feature_cols
    ])

    initial = len(df)
    df = df.drop_nulls()
    dropped = initial - len(df)

    if rank == 0:
        print(f"  Dropped {dropped:,} rows with missing values ({dropped/initial:.2%})")
        print(f"  Clean samples: {len(df):,}")

    return df, feature_cols


def distributed_lightgbm_benchmark(train_fractions=[0.01, 0.03, 0.06, 0.09, 0.12], n_repeats=3):
    data_path = Path("data/HIGGS.csv")

    if rank == 0:
        print("=" * 80)
        print(f"LIGHTGBM MPI DISTRIBUTED SPEED BENCHMARK ({size} ranks)")
        print("=" * 80)

    full_df, feature_cols = load_and_clean_data(data_path)
    n_total_clean = len(full_df)

    shuffled_df = full_df.sample(fraction=1.0, shuffle=True, seed=42)

    n_test_global = int(0.01 * n_total_clean)
    test_df_global = shuffled_df.slice(0, n_test_global)

    # Partition test data
    samples_per_rank = n_test_global // size
    remainder = n_test_global % size
    if rank < remainder:
        local_test_size = samples_per_rank + 1
        test_start = rank * (samples_per_rank + 1)
    else:
        local_test_size = samples_per_rank
        test_start = rank * samples_per_rank + remainder

    test_df_local = test_df_global.slice(test_start, local_test_size)

    X_test_local = test_df_local[feature_cols].to_numpy()
    y_test_local = test_df_local["label"].to_numpy().astype(np.int32)

    # StandardScaler broadcast
    if rank == 0:
        scaler = StandardScaler()
        scaler.fit(X_test_local)
        mean = scaler.mean_
        scale = scaler.scale_
    else:
        mean = np.zeros(len(feature_cols))
        scale = np.ones(len(feature_cols))

    mean = comm.bcast(mean, root=0)
    scale = comm.bcast(scale, root=0)

    scaler_local = StandardScaler()
    scaler_local.mean_ = mean
    scaler_local.scale_ = scale

    X_test_scaled_local = scaler_local.transform(X_test_local)

    # LightGBM Dataset for validation (local portion)
    lgb_test_local = lgb.Dataset(X_test_scaled_local, label=y_test_local, free_raw_data=False)

    results = []

    if rank == 0:
        print("\nStarting distributed LightGBM benchmarks...\n")

    for frac in train_fractions:
        n_train_global = int(frac * n_total_clean)
        if n_train_global < size:
            if rank == 0:
                print(f"Skipping {frac:.1%} (too small for {size} ranks)")
            continue

        if rank == 0:
            print(f"Benchmarking {frac:.1%} → {n_train_global:,} global train samples")

        train_times = []
        accuracies = []

        for repeat in range(n_repeats):
            if rank == 0:
                print(f"  Repeat {repeat + 1}/{n_repeats}...", end=" ")

            offset = n_test_global + (repeat * n_train_global) % (n_total_clean - n_test_global)
            train_df_global = shuffled_df.slice(offset, n_train_global)

            # Partition train data
            samples_per_rank = n_train_global // size
            remainder = n_train_global % size
            if rank < remainder:
                local_train_size = samples_per_rank + 1
                train_start = rank * (samples_per_rank + 1)
            else:
                local_train_size = samples_per_rank
                train_start = rank * samples_per_rank + remainder

            train_df_local = train_df_global.slice(train_start, local_train_size)

            X_train_local = train_df_local[feature_cols].to_numpy()
            y_train_local = train_df_local["label"].to_numpy().astype(np.int32)

            X_train_scaled_local = scaler_local.transform(X_train_local)

            # Local train Dataset (reference=None for distributed)
            lgb_train_local = lgb.Dataset(X_train_scaled_local, label=y_train_local, free_raw_data=False)

            params = {
                "objective": "binary",
                "metric": "binary_logloss",
                "learning_rate": 0.1,
                "num_leaves": 255,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 5,
                "verbose": -1,
                "tree_learner": "data",  # Explicit data parallel
            }

            start_time = time.time()
            bst = lgb.train(
                params,
                lgb_train_local,
                num_boost_round=300,
                valid_sets=[lgb_train_local, lgb_test_local],
                valid_names=["train", "valid"],
                callbacks=[lgb.early_stopping(20, verbose=False)],
            )
            train_time = time.time() - start_time

            # Prediction on local test portion
            pred_local = (bst.predict(X_test_scaled_local) > 0.5).astype(np.int32)

            correct_local = np.sum(pred_local == y_test_local)
            total_local = len(y_test_local)

            correct_global = comm.allreduce(correct_local, op=MPI.SUM)
            total_global = comm.allreduce(total_local, op=MPI.SUM)
            train_time_global = comm.allreduce(train_time, op=MPI.MAX)

            global_acc = correct_global / total_global if total_global > 0 else 0.0

            if rank == 0:
                train_times.append(train_time_global)
                accuracies.append(global_acc)
                print(f"Time: {train_time_global:.1f}s | Test Acc: {global_acc:.4f}")

        if rank == 0:
            avg_time = np.mean(train_times)
            std_time = np.std(train_times)
            avg_acc = np.mean(accuracies)
            throughput = n_train_global / avg_time

            results.append({
                "Ranks": size,
                "Train Fraction": f"{frac:.1%}",
                "Train Samples": f"{n_train_global:,}",
                "Avg Train Time (s)": f"{avg_time:.1f} ± {std_time:.1f}",
                "Throughput (samples/sec)": f"{throughput:,.0f}",
                "Test Accuracy": f"{avg_acc:.4f}",
            })

    if rank == 0:
        results_df = pd.DataFrame(results)
        print("\n" + "="*80)
        print("FINAL LIGHTGBM MPI DISTRIBUTED SPEED & ACCURACY MATRIX")
        print("="*80)
        print(results_df.to_string(index=False))

        output_path = f"output/lightgbm_mpi_speed_matrix_{size}ranks.csv"
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(output_path, index=False)
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    distributed_lightgbm_benchmark(train_fractions=[0.01, 0.03, 0.06, 0.09, 0.12], n_repeats=3)