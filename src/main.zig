const std = @import("std");
const mpi_ml_algo = @import("mpi_ml_algo");
const lgbm = mpi_ml_algo.lightgbm;
const data_utils = mpi_ml_algo.data_utils;
const benchmark = mpi_ml_algo.benchmark;

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    std.debug.print("=" ** 80 ++ "\n", .{});
    std.debug.print("LIGHTGBM MULTI-THREADED SPEED BENCHMARK (Zig Implementation)\n", .{});
    std.debug.print("=" ** 80 ++ "\n\n", .{});

    // Configuration
    const data_path = "data/HIGGS.csv";
    const test_fraction = 0.01;
    const train_fractions = [_]f64{ 0.01, 0.03, 0.06, 0.09, 0.12 };
    const n_repeats: usize = 3;
    const n_threads: usize = 1; // Sequential training (each uses all CPU cores via num_threads=-1)

    std.debug.print("Configuration:\n", .{});
    std.debug.print("  Dataset: {s}\n", .{data_path});
    std.debug.print("  Test set: {d:.1}%\n", .{test_fraction * 100.0});
    std.debug.print("  Training fractions: ", .{});
    for (train_fractions, 0..) |frac, i| {
        std.debug.print("{d:.1}%", .{frac * 100.0});
        if (i < train_fractions.len - 1) std.debug.print(", ", .{});
    }
    std.debug.print("\n", .{});
    std.debug.print("  Repeats per fraction: {d}\n", .{n_repeats});
    std.debug.print("  Parallel threads: {d}\n\n", .{n_threads});

    // Load data
    std.debug.print("Loading HIGGS dataset from {s}...\n", .{data_path});
    var full_data = data_utils.loadHiggsData(allocator, data_path) catch |err| {
        std.debug.print("Failed to load data: {}\n", .{err});
        std.debug.print("Make sure {s} exists in the data directory.\n", .{data_path});
        return err;
    };
    defer full_data.deinit();

    std.debug.print("Loaded {d} clean samples with {d} features\n\n", .{
        full_data.n_samples,
        full_data.n_features,
    });

    // Shuffle data
    std.debug.print("Shuffling data (seed=42)...\n", .{});
    full_data.shuffle(42);

    // Split test set
    const n_test = @as(usize, @intFromFloat(test_fraction * @as(f64, @floatFromInt(full_data.n_samples))));
    std.debug.print("Creating fixed test set: {d} samples\n", .{n_test});

    const test_slice = full_data.slice(0, n_test);

    // Allocate separate test data for StandardScaler
    const test_features = try allocator.alloc(f32, n_test * full_data.n_features);
    defer allocator.free(test_features);
    @memcpy(test_features, test_slice.features);

    const test_labels = try allocator.alloc(f32, n_test);
    defer allocator.free(test_labels);
    @memcpy(test_labels, test_slice.labels);

    // Fit StandardScaler on test set
    std.debug.print("Fitting StandardScaler on test set...\n", .{});
    var scaler = try data_utils.StandardScaler.init(allocator, full_data.n_features);
    defer scaler.deinit();

    scaler.fit(test_features, n_test);

    // Transform test data
    scaler.transform(test_features, n_test);

    // Create test data structure
    const test_data = data_utils.HiggsData{
        .features = test_features,
        .labels = test_labels,
        .n_samples = n_test,
        .n_features = full_data.n_features,
        .allocator = allocator,
    };

    // Scale all training data
    std.debug.print("Scaling full dataset...\n", .{});
    scaler.transform(full_data.features, full_data.n_samples);

    std.debug.print("\n" ++ "=" ** 80 ++ "\n", .{});
    std.debug.print("RUNNING BENCHMARKS\n", .{});
    std.debug.print("=" ** 80 ++ "\n", .{});

    // Run benchmarks for each fraction
    var results = try allocator.alloc(benchmark.BenchmarkResult, train_fractions.len);
    defer allocator.free(results);

    for (train_fractions, 0..) |frac, i| {
        const config = benchmark.BenchmarkConfig{
            .train_fraction = frac,
            .n_repeats = n_repeats,
            .num_boost_round = 300,
            .early_stopping_rounds = 20,
            .learning_rate = 0.1,
            .num_leaves = 255,
            .n_threads = n_threads,
        };

        results[i] = try benchmark.runBenchmark(
            allocator,
            config,
            &full_data,
            &test_data,
        );
    }

    // Print results table
    std.debug.print("\n" ++ "=" ** 80 ++ "\n", .{});
    std.debug.print("FINAL LIGHTGBM MULTI-THREADED SPEED & ACCURACY MATRIX\n", .{});
    std.debug.print("=" ** 80 ++ "\n", .{});
    std.debug.print("{s:>15} {s:>15} {s:>20} {s:>20} {s:>15}\n", .{
        "Train Fraction",
        "Train Samples",
        "Avg Time (s)",
        "Throughput (s/s)",
        "Test Accuracy",
    });
    std.debug.print("-" ** 80 ++ "\n", .{});

    for (results) |result| {
        std.debug.print("{d:>14.1}% {d:>15} {d:>12.1} ± {d:>4.1} {d:>20.0} {d:>15.4}\n", .{
            result.train_fraction * 100.0,
            result.n_train_samples,
            result.avg_train_time_sec,
            result.std_train_time_sec,
            result.throughput_samples_per_sec,
            result.avg_test_accuracy,
        });
    }

    // Save to CSV
    const output_path = "output/lightgbm_zig_benchmark_matrix.csv";
    std.debug.print("\nSaving results to {s}...\n", .{output_path});

    // Create output directory if it doesn't exist
    std.fs.cwd().makePath("output") catch {};

    try benchmark.saveResultsToCSV(allocator, results, output_path);

    std.debug.print("\n" ++ "=" ** 80 ++ "\n", .{});
    std.debug.print("BENCHMARK COMPLETE\n", .{});
    std.debug.print("=" ** 80 ++ "\n", .{});
    std.debug.print("Results saved to: {s}\n", .{output_path});
    std.debug.print("\nFor MPI distributed training, run with:\n", .{});
    std.debug.print("  mpirun -n 4 ./zig-out/bin/mpi_ml_algo\n", .{});
}
