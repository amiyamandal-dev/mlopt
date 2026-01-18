/// Data utilities for loading and preprocessing HIGGS dataset
const std = @import("std");

pub const DataLoadError = error{
    FileNotFound,
    InvalidFormat,
    OutOfMemory,
    ParseError,
};

/// HIGGS dataset structure
pub const HiggsData = struct {
    features: []f32, // Row-major: [n_samples][n_features]
    labels: []f32,
    n_samples: usize,
    n_features: usize,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *HiggsData) void {
        self.allocator.free(self.features);
        self.allocator.free(self.labels);
    }

    /// Shuffle data in-place with seed
    pub fn shuffle(self: *HiggsData, seed: u64) void {
        var prng = std.Random.DefaultPrng.init(seed);
        const random = prng.random();

        var i: usize = self.n_samples - 1;
        while (i > 0) : (i -= 1) {
            const j = random.intRangeLessThan(usize, 0, i + 1);

            // Swap labels
            const temp_label = self.labels[i];
            self.labels[i] = self.labels[j];
            self.labels[j] = temp_label;

            // Swap feature rows
            for (0..self.n_features) |feat| {
                const idx_i = i * self.n_features + feat;
                const idx_j = j * self.n_features + feat;
                const temp_feat = self.features[idx_i];
                self.features[idx_i] = self.features[idx_j];
                self.features[idx_j] = temp_feat;
            }
        }
    }

    /// Get a slice of data (returns view, no allocation)
    pub fn slice(self: *const HiggsData, start: usize, count: usize) HiggsData {
        const end = @min(start + count, self.n_samples);
        const actual_count = end - start;

        const features_start = start * self.n_features;
        const features_end = end * self.n_features;

        return HiggsData{
            .features = self.features[features_start..features_end],
            .labels = self.labels[start..end],
            .n_samples = actual_count,
            .n_features = self.n_features,
            .allocator = self.allocator,
        };
    }
};

/// Load HIGGS CSV data, filtering out rows with -999.0
pub fn loadHiggsData(allocator: std.mem.Allocator, filepath: []const u8) !HiggsData {
    const file = std.fs.cwd().openFile(filepath, .{}) catch |err| {
        std.debug.print("Error opening file {s}: {}\n", .{ filepath, err });
        return DataLoadError.FileNotFound;
    };
    defer file.close();

    const file_size = try file.getEndPos();
    const buffer = try allocator.alloc(u8, file_size);
    defer allocator.free(buffer);

    _ = try file.readAll(buffer);

    // HIGGS has 1 label + 28 features = 29 columns
    const n_features: usize = 28;

    // First pass: count valid rows
    var line_iter = std.mem.splitScalar(u8, buffer, '\n');
    var n_valid_rows: usize = 0;
    var total_rows: usize = 0;

    while (line_iter.next()) |line| {
        if (line.len == 0) continue;
        total_rows += 1;

        // Check if line contains -999.0
        var valid = true;
        var col_iter = std.mem.splitScalar(u8, line, ',');
        var col_idx: usize = 0;
        while (col_iter.next()) |col| : (col_idx += 1) {
            if (col_idx == 0) continue; // Skip label column

            const val = std.fmt.parseFloat(f32, std.mem.trim(u8, col, " \t\r")) catch {
                valid = false;
                break;
            };

            if (@abs(val - (-999.0)) < 0.001) {
                valid = false;
                break;
            }
        }

        if (valid) n_valid_rows += 1;
    }

    std.debug.print("Total rows: {d}, Valid rows: {d} ({d:.2}% dropped)\n", .{
        total_rows,
        n_valid_rows,
        @as(f32, @floatFromInt(total_rows - n_valid_rows)) / @as(f32, @floatFromInt(total_rows)) * 100.0,
    });

    // Allocate arrays for valid data
    const features = try allocator.alloc(f32, n_valid_rows * n_features);
    errdefer allocator.free(features);

    const labels = try allocator.alloc(f32, n_valid_rows);
    errdefer allocator.free(labels);

    // Second pass: load valid rows
    line_iter = std.mem.splitScalar(u8, buffer, '\n');
    var row_idx: usize = 0;

    while (line_iter.next()) |line| {
        if (line.len == 0) continue;

        var temp_label: f32 = 0.0;
        var temp_features: [28]f32 = undefined;
        var valid = true;

        var col_iter = std.mem.splitScalar(u8, line, ',');
        var col_idx: usize = 0;

        while (col_iter.next()) |col| : (col_idx += 1) {
            const val = std.fmt.parseFloat(f32, std.mem.trim(u8, col, " \t\r")) catch {
                valid = false;
                break;
            };

            if (col_idx == 0) {
                temp_label = val;
            } else {
                if (@abs(val - (-999.0)) < 0.001) {
                    valid = false;
                    break;
                }
                temp_features[col_idx - 1] = val;
            }
        }

        if (valid and col_idx == 29) {
            labels[row_idx] = temp_label;
            @memcpy(features[row_idx * n_features .. (row_idx + 1) * n_features], &temp_features);
            row_idx += 1;
        }
    }

    return HiggsData{
        .features = features,
        .labels = labels,
        .n_samples = n_valid_rows,
        .n_features = n_features,
        .allocator = allocator,
    };
}

/// StandardScaler for feature normalization
pub const StandardScaler = struct {
    mean: []f64,
    std: []f64,
    n_features: usize,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, n_features: usize) !StandardScaler {
        const mean = try allocator.alloc(f64, n_features);
        errdefer allocator.free(mean);

        const std_dev = try allocator.alloc(f64, n_features);
        errdefer allocator.free(std_dev);

        return StandardScaler{
            .mean = mean,
            .std = std_dev,
            .n_features = n_features,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *StandardScaler) void {
        self.allocator.free(self.mean);
        self.allocator.free(self.std);
    }

    /// Fit scaler to data
    pub fn fit(self: *StandardScaler, data: []const f32, n_samples: usize) void {
        // Calculate means
        @memset(self.mean, 0.0);
        for (0..n_samples) |i| {
            for (0..self.n_features) |j| {
                self.mean[j] += @as(f64, data[i * self.n_features + j]);
            }
        }
        for (0..self.n_features) |j| {
            self.mean[j] /= @as(f64, @floatFromInt(n_samples));
        }

        // Calculate standard deviations
        @memset(self.std, 0.0);
        for (0..n_samples) |i| {
            for (0..self.n_features) |j| {
                const val = @as(f64, data[i * self.n_features + j]);
                const diff = val - self.mean[j];
                self.std[j] += diff * diff;
            }
        }
        for (0..self.n_features) |j| {
            self.std[j] = @sqrt(self.std[j] / @as(f64, @floatFromInt(n_samples)));
            // Prevent division by zero
            if (self.std[j] < 1e-10) {
                self.std[j] = 1.0;
            }
        }
    }

    /// Transform data in-place
    pub fn transform(self: *const StandardScaler, data: []f32, n_samples: usize) void {
        for (0..n_samples) |i| {
            for (0..self.n_features) |j| {
                const idx = i * self.n_features + j;
                const val = @as(f64, data[idx]);
                data[idx] = @floatCast((val - self.mean[j]) / self.std[j]);
            }
        }
    }
};

/// Calculate accuracy
pub fn calculateAccuracy(predictions: []const f64, labels: []const f32) f64 {
    var correct: usize = 0;
    for (predictions, labels) |pred, label| {
        const pred_label: f32 = if (pred > 0.5) 1.0 else 0.0;
        if (pred_label == label) {
            correct += 1;
        }
    }
    return @as(f64, @floatFromInt(correct)) / @as(f64, @floatFromInt(predictions.len));
}
