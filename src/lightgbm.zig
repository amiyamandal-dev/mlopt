/// LightGBM C API bindings for Zig
/// Complete wrapper around the LightGBM C API with MPI support
const std = @import("std");

// ============================================================================
// Type Definitions
// ============================================================================

pub const DatasetHandle = ?*anyopaque;
pub const BoosterHandle = ?*anyopaque;
pub const FastConfigHandle = ?*anyopaque;
pub const ByteBufferHandle = ?*anyopaque;

// Data types
pub const DTYPE_FLOAT32: c_int = 0;
pub const DTYPE_FLOAT64: c_int = 1;
pub const DTYPE_INT32: c_int = 2;
pub const DTYPE_INT64: c_int = 3;

// Prediction types
pub const PREDICT_NORMAL: c_int = 0;
pub const PREDICT_RAW_SCORE: c_int = 1;
pub const PREDICT_LEAF_INDEX: c_int = 2;
pub const PREDICT_CONTRIB: c_int = 3;

// Matrix types
pub const MATRIX_TYPE_CSR: c_int = 0;
pub const MATRIX_TYPE_CSC: c_int = 1;

// Feature importance types
pub const FEATURE_IMPORTANCE_SPLIT: c_int = 0;
pub const FEATURE_IMPORTANCE_GAIN: c_int = 1;

// ============================================================================
// Error Handling
// ============================================================================

pub const LGBMError = error{
    InitializationFailed,
    DatasetCreationFailed,
    BoosterCreationFailed,
    TrainingFailed,
    PredictionFailed,
    SaveFailed,
    LoadFailed,
    InvalidParameter,
    OutOfMemory,
    UnknownError,
};

pub fn getLastError() []const u8 {
    const err_cstr = LGBM_GetLastError();
    return std.mem.span(err_cstr);
}

fn checkResult(result: c_int) LGBMError!void {
    if (result != 0) {
        const err_msg = getLastError();
        std.debug.print("LightGBM Error: {s}\n", .{err_msg});
        return LGBMError.UnknownError;
    }
}

// ============================================================================
// C API Extern Declarations
// ============================================================================

extern fn LGBM_GetLastError() [*:0]const u8;

// Dataset creation functions
extern fn LGBM_DatasetCreateFromFile(
    filename: [*:0]const u8,
    parameters: [*:0]const u8,
    reference: DatasetHandle,
    out: *DatasetHandle,
) c_int;

extern fn LGBM_DatasetCreateFromMat(
    data: [*]const f32,
    data_type: c_int,
    nrow: i32,
    ncol: i32,
    is_row_major: c_int,
    parameters: [*:0]const u8,
    reference: DatasetHandle,
    out: *DatasetHandle,
) c_int;

extern fn LGBM_DatasetCreateFromCSR(
    indptr: *const anyopaque,
    indptr_type: c_int,
    indices: *const i32,
    data: *const anyopaque,
    data_type: c_int,
    nindptr: i64,
    nelem: i64,
    num_col: i64,
    parameters: [*:0]const u8,
    reference: DatasetHandle,
    out: *DatasetHandle,
) c_int;

extern fn LGBM_DatasetSetField(
    handle: DatasetHandle,
    field_name: [*:0]const u8,
    field_data: *const anyopaque,
    num_element: i32,
    type: c_int,
) c_int;

extern fn LGBM_DatasetGetNumData(
    handle: DatasetHandle,
    out: *i32,
) c_int;

extern fn LGBM_DatasetGetNumFeature(
    handle: DatasetHandle,
    out: *i32,
) c_int;

extern fn LGBM_DatasetFree(handle: DatasetHandle) c_int;

// Booster creation and training functions
extern fn LGBM_BoosterCreate(
    train_data: DatasetHandle,
    parameters: [*:0]const u8,
    out: *BoosterHandle,
) c_int;

extern fn LGBM_BoosterCreateFromModelfile(
    filename: [*:0]const u8,
    out_num_iterations: *i32,
    out: *BoosterHandle,
) c_int;

extern fn LGBM_BoosterLoadModelFromString(
    model_str: [*:0]const u8,
    out_num_iterations: *i32,
    out: *BoosterHandle,
) c_int;

extern fn LGBM_BoosterUpdateOneIter(
    handle: BoosterHandle,
    is_finished: *c_int,
) c_int;

extern fn LGBM_BoosterUpdateOneIterCustom(
    handle: BoosterHandle,
    grad: [*]const f32,
    hess: [*]const f32,
    is_finished: *c_int,
) c_int;

extern fn LGBM_BoosterGetCurrentIteration(
    handle: BoosterHandle,
    out_iteration: *i32,
) c_int;

extern fn LGBM_BoosterGetEvalCounts(
    handle: BoosterHandle,
    out_len: *i32,
) c_int;

extern fn LGBM_BoosterGetEvalNames(
    handle: BoosterHandle,
    len: i32,
    out_len: *i32,
    buffer_len: i64,
    out_buffer_len: *i64,
    out_strs: [*]u8,
) c_int;

extern fn LGBM_BoosterGetEval(
    handle: BoosterHandle,
    data_idx: i32,
    out_len: *i32,
    out_results: [*]f64,
) c_int;

// Prediction functions
extern fn LGBM_BoosterPredictForMat(
    handle: BoosterHandle,
    data: [*]const f32,
    data_type: c_int,
    nrow: i32,
    ncol: i32,
    is_row_major: c_int,
    predict_type: c_int,
    start_iteration: i32,
    num_iteration: i32,
    parameter: [*:0]const u8,
    out_len: *i64,
    out_result: [*]f64,
) c_int;

extern fn LGBM_BoosterCalcNumPredict(
    handle: BoosterHandle,
    num_row: i32,
    predict_type: c_int,
    start_iteration: i32,
    num_iteration: i32,
    out_len: *i64,
) c_int;

extern fn LGBM_BoosterPredictForCSR(
    handle: BoosterHandle,
    indptr: *const anyopaque,
    indptr_type: c_int,
    indices: *const i32,
    data: *const anyopaque,
    data_type: c_int,
    nindptr: i64,
    nelem: i64,
    num_col: i64,
    predict_type: c_int,
    start_iteration: i32,
    num_iteration: i32,
    parameter: [*:0]const u8,
    out_len: *i64,
    out_result: [*]f64,
) c_int;

// Model save/load functions
extern fn LGBM_BoosterSaveModel(
    handle: BoosterHandle,
    start_iteration: i32,
    num_iteration: i32,
    feature_importance_type: c_int,
    filename: [*:0]const u8,
) c_int;

extern fn LGBM_BoosterSaveModelToString(
    handle: BoosterHandle,
    start_iteration: i32,
    num_iteration: i32,
    feature_importance_type: c_int,
    buffer_len: i64,
    out_len: *i64,
    out_str: [*]u8,
) c_int;

extern fn LGBM_BoosterFree(handle: BoosterHandle) c_int;

extern fn LGBM_BoosterGetNumFeature(
    handle: BoosterHandle,
    out: *i32,
) c_int;

extern fn LGBM_BoosterGetNumClasses(
    handle: BoosterHandle,
    out: *i32,
) c_int;

// ============================================================================
// High-Level Zig Wrappers
// ============================================================================

/// Dataset wrapper with automatic memory management
pub const Dataset = struct {
    handle: DatasetHandle,

    /// Create dataset from dense matrix (row-major)
    pub fn fromMat(data: []const f32, nrow: i32, ncol: i32, params: []const u8) LGBMError!Dataset {
        var handle: DatasetHandle = null;
        const params_z = std.mem.sliceTo(params, 0);
        const result = LGBM_DatasetCreateFromMat(
            data.ptr,
            DTYPE_FLOAT32,
            nrow,
            ncol,
            1, // is_row_major
            @ptrCast(params_z.ptr),
            null,
            &handle,
        );
        try checkResult(result);
        return Dataset{ .handle = handle };
    }

    /// Create dataset from file
    pub fn fromFile(filename: []const u8, params: []const u8) LGBMError!Dataset {
        var handle: DatasetHandle = null;
        const filename_z = std.mem.sliceTo(filename, 0);
        const params_z = std.mem.sliceTo(params, 0);
        const result = LGBM_DatasetCreateFromFile(
            @ptrCast(filename_z.ptr),
            @ptrCast(params_z.ptr),
            null,
            &handle,
        );
        try checkResult(result);
        return Dataset{ .handle = handle };
    }

    /// Set label field
    pub fn setLabel(self: Dataset, labels: []const f32) LGBMError!void {
        const result = LGBM_DatasetSetField(
            self.handle,
            "label",
            labels.ptr,
            @intCast(labels.len),
            DTYPE_FLOAT32,
        );
        try checkResult(result);
    }

    /// Get number of data points
    pub fn getNumData(self: Dataset) LGBMError!i32 {
        var num_data: i32 = 0;
        const result = LGBM_DatasetGetNumData(self.handle, &num_data);
        try checkResult(result);
        return num_data;
    }

    /// Get number of features
    pub fn getNumFeature(self: Dataset) LGBMError!i32 {
        var num_feature: i32 = 0;
        const result = LGBM_DatasetGetNumFeature(self.handle, &num_feature);
        try checkResult(result);
        return num_feature;
    }

    /// Free dataset
    pub fn deinit(self: Dataset) void {
        _ = LGBM_DatasetFree(self.handle);
    }
};

/// Booster wrapper with automatic memory management
pub const Booster = struct {
    handle: BoosterHandle,

    /// Create booster from dataset
    pub fn init(dataset: Dataset, params: []const u8) LGBMError!Booster {
        var handle: BoosterHandle = null;
        const params_z = std.mem.sliceTo(params, 0);
        const result = LGBM_BoosterCreate(
            dataset.handle,
            @ptrCast(params_z.ptr),
            &handle,
        );
        try checkResult(result);
        return Booster{ .handle = handle };
    }

    /// Load booster from file
    pub fn fromFile(filename: []const u8) LGBMError!Booster {
        var handle: BoosterHandle = null;
        var num_iterations: i32 = 0;
        const filename_z = std.mem.sliceTo(filename, 0);
        const result = LGBM_BoosterCreateFromModelfile(
            @ptrCast(filename_z.ptr),
            &num_iterations,
            &handle,
        );
        try checkResult(result);
        return Booster{ .handle = handle };
    }

    /// Update model for one iteration
    pub fn updateOneIter(self: Booster) LGBMError!bool {
        var is_finished: c_int = 0;
        const result = LGBM_BoosterUpdateOneIter(self.handle, &is_finished);
        try checkResult(result);
        return is_finished != 0;
    }

    /// Get current iteration number
    pub fn getCurrentIteration(self: Booster) LGBMError!i32 {
        var iteration: i32 = 0;
        const result = LGBM_BoosterGetCurrentIteration(self.handle, &iteration);
        try checkResult(result);
        return iteration;
    }

    /// Get evaluation results
    pub fn getEval(self: Booster, data_idx: i32, allocator: std.mem.Allocator) LGBMError![]f64 {
        var out_len: i32 = 0;
        _ = LGBM_BoosterGetEvalCounts(self.handle, &out_len);

        const results = allocator.alloc(f64, @intCast(out_len)) catch return LGBMError.OutOfMemory;
        const result = LGBM_BoosterGetEval(self.handle, data_idx, &out_len, results.ptr);
        try checkResult(result);
        return results;
    }

    /// Predict for dense matrix
    pub fn predictForMat(
        self: Booster,
        data: []const f32,
        nrow: i32,
        ncol: i32,
        predict_type: c_int,
        allocator: std.mem.Allocator,
    ) LGBMError![]f64 {
        var out_len: i64 = 0;
        _ = LGBM_BoosterCalcNumPredict(
            self.handle,
            nrow,
            predict_type,
            0,
            -1,
            &out_len,
        );

        const predictions = allocator.alloc(f64, @intCast(out_len)) catch return LGBMError.OutOfMemory;

        const result = LGBM_BoosterPredictForMat(
            self.handle,
            data.ptr,
            DTYPE_FLOAT32,
            nrow,
            ncol,
            1, // is_row_major
            predict_type,
            0, // start_iteration
            -1, // num_iteration (-1 means all)
            "",
            &out_len,
            predictions.ptr,
        );
        try checkResult(result);
        return predictions;
    }

    /// Save model to file
    pub fn saveModel(self: Booster, filename: []const u8) LGBMError!void {
        const filename_z = std.mem.sliceTo(filename, 0);
        const result = LGBM_BoosterSaveModel(
            self.handle,
            0,
            -1,
            FEATURE_IMPORTANCE_SPLIT,
            @ptrCast(filename_z.ptr),
        );
        try checkResult(result);
    }

    /// Get number of features
    pub fn getNumFeature(self: Booster) LGBMError!i32 {
        var num_feature: i32 = 0;
        const result = LGBM_BoosterGetNumFeature(self.handle, &num_feature);
        try checkResult(result);
        return num_feature;
    }

    /// Free booster
    pub fn deinit(self: Booster) void {
        _ = LGBM_BoosterFree(self.handle);
    }
};
