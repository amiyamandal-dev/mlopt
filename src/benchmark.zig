/// Multi-threaded LightGBM benchmark framework
const std = @import("std");
const lgbm = @import("lightgbm.zig");
const data_utils = @import("data_utils.zig");

pub const BenchmarkConfig = struct {
    train_fraction: f64,
    n_repeats: usize = 3,
    num_boost_round: i32 = 300,
    early_stopping_rounds: i32 = 20,
    learning_rate: f64 = 0.1,
    num_leaves: i32 = 255,
    n_threads: usize = 8,
};

pub const BenchmarkResult = struct {
    train_fraction: f64,
    n_train_samples: usize,
    avg_train_time_sec: f64,
    std_train_time_sec: f64,
    throughput_samples_per_sec: f64,
    avg_test_accuracy: f64,
    std_test_accuracy: f64,
};

const TrainingTask = struct {
    config: BenchmarkConfig,
    train_features: []f32,
    train_labels: []f32,
    test_features: []f32,
    test_labels: []f32,
    n_train: usize,
    n_test: usize,
    n_features: usize,
    repeat_idx: usize,
    allocator: std.mem.Allocator,
    params_buffer: [512]u8, // Store params buffer in task to keep it alive

    // Results
    train_time: f64 = 0.0,
    test_accuracy: f64 = 0.0,
    error_occurred: bool = false,
};

fn runSingleTraining(task: *TrainingTask) void {
    const timer = std.time.Timer.start() catch {
        task.error_occurred = true;
        return;
    };
    var t = timer;

    // Create LightGBM parameters
    // Note: num_threads=-1 uses all available cores (same as Python n_jobs=-1)
    const params = std.fmt.bufPrint(&task.params_buffer,
        \\objective=binary
        \\metric=binary_logloss
        \\learning_rate={d:.3}
        \\num_leaves={d}
        \\feature_fraction=0.8
        \\bagging_fraction=0.8
        \\bagging_freq=5
        \\verbose=-1
        \\seed={d}
        \\num_threads=-1
    , .{
        task.config.learning_rate,
        task.config.num_leaves,
        42 + task.repeat_idx,
    }) catch {
        task.error_occurred = true;
        return;
    };

    // Create dataset
    var dataset = lgbm.Dataset.fromMat(
        task.train_features,
        @intCast(task.n_train),
        @intCast(task.n_features),
        params,
    ) catch {
        std.debug.print("Failed to create dataset for repeat {d}\n", .{task.repeat_idx});
        task.error_occurred = true;
        return;
    };
    defer dataset.deinit();

    dataset.setLabel(task.train_labels) catch {
        std.debug.print("Failed to set labels for repeat {d}\n", .{task.repeat_idx});
        task.error_occurred = true;
        return;
    };

    // Create booster
    var booster = lgbm.Booster.init(dataset, params) catch {
        std.debug.print("Failed to create booster for repeat {d}\n", .{task.repeat_idx});
        task.error_occurred = true;
        return;
    };
    defer booster.deinit();

    // Training loop
    const start_time = t.read();
    var iter: i32 = 0;

    while (iter < task.config.num_boost_round) : (iter += 1) {
        const is_finished = booster.updateOneIter() catch {
            std.debug.print("Training failed at iteration {d}\n", .{iter});
            task.error_occurred = true;
            return;
        };

        if (is_finished) break;
    }

    const train_time_ns = t.read() - start_time;
    task.train_time = @as(f64, @floatFromInt(train_time_ns)) / 1_000_000_000.0;

    // Make predictions
    const predictions = booster.predictForMat(
        task.test_features,
        @intCast(task.n_test),
        @intCast(task.n_features),
        lgbm.PREDICT_NORMAL,
        task.allocator,
    ) catch {
        std.debug.print("Prediction failed for repeat {d}\n", .{task.repeat_idx});
        task.error_occurred = true;
        return;
    };
    defer task.allocator.free(predictions);

    // Calculate accuracy
    task.test_accuracy = data_utils.calculateAccuracy(predictions, task.test_labels);
}

pub fn runBenchmark(
    allocator: std.mem.Allocator,
    config: BenchmarkConfig,
    full_data: *const data_utils.HiggsData,
    test_data: *const data_utils.HiggsData,
) !BenchmarkResult {
    const n_train = @as(usize, @intFromFloat(config.train_fraction * @as(f64, @floatFromInt(full_data.n_samples))));

    std.debug.print("\nBenchmarking {d:.1}% of data → {d} training samples\n", .{
        config.train_fraction * 100.0,
        n_train,
    });

    // Prepare arrays for results
    var train_times = try allocator.alloc(f64, config.n_repeats);
    defer allocator.free(train_times);

    var accuracies = try allocator.alloc(f64, config.n_repeats);
    defer allocator.free(accuracies);

    // Prepare training tasks
    var tasks = try allocator.alloc(TrainingTask, config.n_repeats);
    defer allocator.free(tasks);

    // Allocate separate data for each thread
    for (0..config.n_repeats) |repeat| {
        // Calculate offset for this repeat
        const test_size = test_data.n_samples;
        const start_idx = test_size + (repeat * n_train) % (full_data.n_samples - test_size - n_train);

        // Allocate and copy training data
        const train_features = try allocator.alloc(f32, n_train * full_data.n_features);
        const train_labels = try allocator.alloc(f32, n_train);

        const src_features_start = start_idx * full_data.n_features;
        const src_features_end = src_features_start + n_train * full_data.n_features;
        @memcpy(train_features, full_data.features[src_features_start..src_features_end]);
        @memcpy(train_labels, full_data.labels[start_idx .. start_idx + n_train]);

        // Share test data (read-only)
        tasks[repeat] = TrainingTask{
            .config = config,
            .train_features = train_features,
            .train_labels = train_labels,
            .test_features = test_data.features,
            .test_labels = test_data.labels,
            .n_train = n_train,
            .n_test = test_data.n_samples,
            .n_features = full_data.n_features,
            .repeat_idx = repeat,
            .allocator = allocator,
            .params_buffer = undefined,
        };
    }

    // Clean up task allocations
    defer {
        for (tasks) |task| {
            allocator.free(task.train_features);
            allocator.free(task.train_labels);
        }
    }

    // Run training tasks
    if (config.n_threads == 1) {
        // Sequential execution (each training uses all CPU cores)
        for (tasks) |*task| {
            runSingleTraining(task);
        }
    } else {
        // Parallel execution using thread pool
        var thread_pool: std.Thread.Pool = undefined;
        try thread_pool.init(.{ .allocator = allocator, .n_jobs = @intCast(config.n_threads) });
        defer thread_pool.deinit();

        var wait_group: std.Thread.WaitGroup = undefined;
        wait_group.reset();

        for (tasks) |*task| {
            thread_pool.spawnWg(&wait_group, runSingleTraining, .{task});
        }

        thread_pool.waitAndWork(&wait_group);
    }

    // Collect results
    for (tasks, 0..) |task, i| {
        if (task.error_occurred) {
            std.debug.print("  Run {d}/{d}: ERROR\n", .{ i + 1, config.n_repeats });
            train_times[i] = 0.0;
            accuracies[i] = 0.0;
        } else {
            std.debug.print("  Run {d}/{d}: Time: {d:.1}s | Acc: {d:.4}\n", .{
                i + 1,
                config.n_repeats,
                task.train_time,
                task.test_accuracy,
            });
            train_times[i] = task.train_time;
            accuracies[i] = task.test_accuracy;
        }
    }

    // Calculate statistics
    const avg_time = blk: {
        var sum: f64 = 0.0;
        for (train_times) |t| sum += t;
        break :blk sum / @as(f64, @floatFromInt(train_times.len));
    };

    const std_time = blk: {
        var sum_sq: f64 = 0.0;
        for (train_times) |t| {
            const diff = t - avg_time;
            sum_sq += diff * diff;
        }
        break :blk @sqrt(sum_sq / @as(f64, @floatFromInt(train_times.len)));
    };

    const avg_acc = blk: {
        var sum: f64 = 0.0;
        for (accuracies) |a| sum += a;
        break :blk sum / @as(f64, @floatFromInt(accuracies.len));
    };

    const std_acc = blk: {
        var sum_sq: f64 = 0.0;
        for (accuracies) |a| {
            const diff = a - avg_acc;
            sum_sq += diff * diff;
        }
        break :blk @sqrt(sum_sq / @as(f64, @floatFromInt(accuracies.len)));
    };

    const throughput = @as(f64, @floatFromInt(n_train)) / avg_time;

    return BenchmarkResult{
        .train_fraction = config.train_fraction,
        .n_train_samples = n_train,
        .avg_train_time_sec = avg_time,
        .std_train_time_sec = std_time,
        .throughput_samples_per_sec = throughput,
        .avg_test_accuracy = avg_acc,
        .std_test_accuracy = std_acc,
    };
}

pub fn saveResultsToCSV(
    _: std.mem.Allocator,
    results: []const BenchmarkResult,
    filepath: []const u8,
) !void {
    const file = try std.fs.cwd().createFile(filepath, .{});
    defer file.close();

    var buffer: [4096]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buffer);

    // Write header
    try fbs.writer().writeAll("Train Fraction,Train Samples,Avg Train Time (s),Throughput (samples/sec),Test Accuracy\n");
    try file.writeAll(fbs.getWritten());
    fbs.reset();

    // Write data
    for (results) |result| {
        fbs.reset();
        try fbs.writer().print("{d:.1}%,{d},{d:.1} ± {d:.1},{d:.0},{d:.4}\n", .{
            result.train_fraction * 100.0,
            result.n_train_samples,
            result.avg_train_time_sec,
            result.std_train_time_sec,
            result.throughput_samples_per_sec,
            result.avg_test_accuracy,
        });
        try file.writeAll(fbs.getWritten());
    }
}
