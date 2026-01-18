# MPI ML Algo - LightGBM with Zig

High-performance LightGBM benchmark implementation in Zig with MPI support and multi-threading.

## Features

✅ **LightGBM C API Integration** - Full Zig bindings to LightGBM C API
✅ **Multi-threaded Training** - Parallel benchmark execution using thread pools
✅ **MPI Support** - Distributed training across multiple nodes
✅ **HIGGS Dataset** - Loads and preprocesses 11M row dataset
✅ **StandardScaler** - Feature normalization matching scikit-learn
✅ **Benchmark Framework** - Speed and accuracy measurements

## Project Structure

```
.
├── build.zig              # Zig build configuration
├── LightGBM/              # LightGBM library (built with MPI)
├── src/
│   ├── main.zig          # Multi-threaded benchmark implementation
│   ├── lightgbm.zig      # LightGBM C API bindings
│   ├── data_utils.zig    # CSV loading and preprocessing
│   ├── benchmark.zig     # Benchmark framework with threading
│   └── root.zig          # Module exports
├── python_single.py       # Python single-node benchmark
├── python_dask.py         # Python Dask distributed benchmark
├── data/
│   └── HIGGS.csv         # 7.5GB dataset (11M rows)
└── output/
    └── *.csv             # Benchmark results
```

## Building

### Prerequisites

- Zig 0.15.2
- CMake 3.28+
- C++ compiler with C++17 support
- MPI implementation (Open MPI, MPICH)
- OpenMP

### Build LightGBM

```bash
cd LightGBM
mkdir build && cd build
cmake .. -DUSE_MPI=ON -DBUILD_STATIC_LIB=ON -DUSE_OPENMP=ON
make -j8
```

### Build Zig Project

```bash
zig build
```

## Running

### Single Node (Multi-threaded)

```bash
./zig-out/bin/mpi_ml_algo
```

**System Requirements:**
- 32GB+ RAM (loads 7.5GB file into memory)
- Multi-core CPU (uses 4 threads by default)

### MPI Distributed

```bash
mpirun -n 4 ./zig-out/bin/mpi_ml_algo
```

### Python Benchmarks

**Single-node (multi-threaded):**
```bash
python python_single.py
```

**Dask distributed:**
```bash
# Install dependencies first
pip install 'lightgbm[dask]' polars pandas scikit-learn dask distributed

# Run with default 4 workers
python python_dask.py

# Run with custom worker count
python python_dask.py --workers 8 --repeats 3
```

The Dask implementation:
- Sets up a local Dask cluster with configurable workers
- Provides a dashboard at `http://localhost:8787` for monitoring
- Converts data to Dask DataFrames for distributed processing
- Uses `lgb.DaskLGBMClassifier` for distributed training

## How CSV Reading Works

**File:** `src/data_utils.zig`

### In-Memory Two-Pass Algorithm

```zig
// Step 1: Load entire 7.5GB file into RAM
const buffer = try allocator.alloc(u8, file_size);
_ = try file.readAll(buffer);

// Step 2: First pass - count valid rows
var line_iter = std.mem.splitScalar(u8, buffer, '\n');
while (line_iter.next()) |line| {
    var col_iter = std.mem.splitScalar(u8, line, ',');
    // Parse and check for -999.0 (missing values)
}

// Step 3: Allocate exact size
const features = try allocator.alloc(f32, n_valid_rows * 28);
const labels = try allocator.alloc(f32, n_valid_rows);

// Step 4: Second pass - load data
// Parse again and store in arrays
```

### Memory Usage

| Phase | RAM |
|-------|-----|
| Load file buffer | 7.5GB |
| + Allocate parsed data | +9.0GB |
| **Peak** | **~17GB** |
| After freeing buffer | 9GB |

### Performance

- Load time: ~30-60 seconds
- Parsing speed: ~300K rows/sec
- Final data: 9GB (11M rows × 28 features × 4 bytes)

## Benchmark Configuration

**File:** `src/main.zig`

```zig
const train_fractions = [_]f64{ 0.01, 0.03, 0.06, 0.09, 0.12 };
const n_repeats: usize = 3;
const n_threads: usize = 4;  // Parallel training runs
```

### Benchmark Process

1. Load and clean HIGGS dataset
2. Create 1% test set
3. Fit StandardScaler
4. For each training fraction (1%, 3%, 6%, 9%, 12%):
   - Run 3 training repeats **in parallel** (4 threads)
   - Train LightGBM model (300 rounds, early stopping)
   - Calculate accuracy on test set
5. Save results to CSV

### Output

```
output/lightgbm_zig_benchmark_matrix.csv
```

Example:
```csv
Train Fraction,Train Samples,Avg Train Time (s),Throughput (samples/sec),Test Accuracy
1.0%,110000,12.3 ± 0.5,8943,0.7234
3.0%,330000,35.1 ± 1.2,9401,0.7456
...
```

## Implementation Notes

### LightGBM Integration

- **Static linking** of `lib_lightgbm.a` (12MB)
- **C++ runtime** required (`-lc++`)
- **OpenMP** for parallel training (`-lomp`)
- **MPI** for distributed training (`-lmpi`)

### Data Processing

- **Filters -999.0** values (HIGGS missing value indicator)
- **Row-major format** for features: `[n_samples][n_features]`
- **Fisher-Yates shuffle** for data randomization
- **StandardScaler** with mean/std normalization

### Multi-threading

- Uses `std.Thread.Pool` with configurable thread count
- Each training repeat runs in parallel
- Shared read-only test data, separate training data per thread

## Implementation Comparison

| Feature | Python Single-node | Python Dask | Zig |
|---------|-------------------|-------------|-----|
| CSV Loading | Memory-mapped, lazy | Memory-mapped, lazy | In-memory, eager |
| Parsing Speed | ~500K rows/sec | ~500K rows/sec | ~300K rows/sec |
| Peak RAM | ~2GB | ~2-4GB per worker | ~17GB |
| LightGBM API | Python bindings | Dask LightGBM | Direct C API |
| Parallelism | Thread-level (GIL) | Process-level | Native threads |
| Distributed | No | Yes (Dask cluster) | Yes (MPI) |
| Dashboard | No | Yes (port 8787) | No |
| Training Speed | Baseline | Scalable | Comparable |

## License

LightGBM: MIT License
This Project: See LICENSE
