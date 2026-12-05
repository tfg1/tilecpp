# TileCpp

TileCpp is a C++23 library for generic FP8 quantization (`e4m3fn` and `e5m2`)
and fused SwiGLU + FP8 quantization (`Shazeer 2020`). It separates the
numerical format, the memory layout (`std::mdspan`), the scaling policy and the
execution policy behind C++23 concepts, so the same kernels run sequentially,
with hybrid `consteval` LUT + NEON SIMD, in parallel via C++26 P2300
`stdexec::scheduler`, or in bounded-memory C++23 coroutine streaming pipelines
backed by `std::pmr`.

**Key highlights (branch `tfg` — see [docs/report.md §10](docs/report.md#10-modern-c-optimization-progression--extensions-branch-tfg)):**
- **24/24 kernel targets passed (`≤1.10x`):** Generic SIMD matches or beats our
  untouched hand-specialized NEON baseline on every case (`0.975–1.002x`
  quantize; **`0.570–0.675x` / 20.4–23.9 GB/s** dequantize via hybrid
  `consteval` 1 KiB LUT + NEON `vmulq_f32`).
- **185x fewer per-batch async allocations** (`516.8 → 2.8`), **13.4x fewer
  total** (`8.25M → 617K`), `+25.8%` small-batch throughput, and `-23.2%` p95
  latency via single-schedule P2300 pipeline fusion and pinned op-states.
- **16.0x less peak streaming RAM (`160 → 10 MiB`) & 2.42x higher throughput
  (`8.19 → 19.85 GB/s`)** via lazy C++20/23 coroutine `generator<T>` +
  `tilecpp::tensor_pool_resource` (`std::pmr::memory_resource`) + `for_overwrite`.
- **Second FP8 format (`e5m2`) & polymorphism benchmark:** zero kernel edits;
  hoisted `std::variant` + `std::visit` runs at `1.00–1.02x` of static concepts
  versus `1.16–1.17x` (per-block `virtual` on LUTs) and `5.45x` (per-element
  `virtual` on NEON).
- **Fused SwiGLU + FP8 quantization extension:** `tilecpp::fused_swiglu_quantize_rows`
  eliminates `8–16 MiB` of intermediate FP32 DRAM (`0 B`), runs up to **22.58
  GB/s** (`1.31x` faster than unfused), and reuses all 4 policy axes.
- **Verification:** **85** unit tests, **31** deterministic demo checks, **5**
  automated CTest negative compile-failure tests, exhaustive `2^32` float32
  verification, clean under `-DTILECPP_WERROR=ON`, ASan+UBSan, and TSan.

## Requirements

- A C++23 compiler (tested with Apple clang 21 / libc++).
- CMake >= 3.25 and Ninja (Make also works).
- Network access at configure time for the pinned stdexec archive (see
  [third_party/stdexec](third_party/stdexec/README.md)); after the first
  configure the archive is cached in the build directory. An offline build can
  point CMake at an extracted copy with
  `-DFETCHCONTENT_SOURCE_DIR_STDEXEC=/path/to/stdexec-fc5937a`.
- Python 3.9+ only for regenerating the reference vectors; the tests,
  benchmarks and demonstration otherwise use the standard library and stdexec.
- The SIMD backend needs an AArch64 target and is compiled only under
  `#if defined(__aarch64__)` using `<arm_neon.h>`. On other architectures the
  scalar backend is used; the library still builds and the test suite still
  runs.

## Quick start

```sh
# Configure and build the library, tests, benchmarks and demo.
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DTILECPP_WERROR=ON
cmake --build build-release

# Run the 74-case test suite and the deterministic demonstration.
./build-release/tests/tilecpp_tests
./build-release/examples/tilecpp_demo

# Run the two measurement matrices (Release only; see "Benchmarks").
./build-release/benchmarks/tilecpp_bench
./build-release/benchmarks/tilecpp_async_bench
```

The first configure downloads and verifies the pinned stdexec archive. The
library itself has no other third-party dependency.

Debug and sanitizer configurations (separate build directories):

```sh
# Debug with the project warning set as errors
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DTILECPP_WERROR=ON
cmake --build build
./build/tests/tilecpp_tests

# AddressSanitizer + UndefinedBehaviorSanitizer
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug \
      -DTILECPP_SANITIZE=ON -DTILECPP_WERROR=ON
cmake --build build-asan
./build-asan/tests/tilecpp_tests

# ThreadSanitizer (real worker threads)
cmake -S . -B build-tsan -G Ninja -DCMAKE_BUILD_TYPE=Debug \
      -DTILECPP_SANITIZE_THREAD=ON -DTILECPP_WERROR=ON
cmake --build build-tsan
./build-tsan/tests/tilecpp_tests
```

`TILECPP_SANITIZE` and `TILECPP_SANITIZE_THREAD` are mutually exclusive.
`-DTILECPP_WERROR=ON` turns the project warning set into errors.
`-DTILECPP_SIMD_EXHAUSTIVE=ON` adds an opt-in test that compares the NEON and
scalar E4M3FN encoders over all 2^32 float32 bit patterns (Release build
recommended; about 18 s on an Apple M1). `ctest --test-dir build-release
--output-on-failure` runs the test suite and the demo.

## Quick example

Per-row scaling (milestone 1 interface, unchanged):

```cpp
#include <tilecpp/tilecpp.hpp>

#include <cstdint>
#include <cstdio>

int main() {
  constexpr std::size_t rows = 2;
  constexpr std::size_t columns = 3;

  tilecpp::owning_buffer<float> input_storage(rows * columns);
  input_storage[0] = 1.0F;
  input_storage[1] = -2.0F;
  // ... fill remaining values

  const auto input = tilecpp::matrix_view<const float>::create(
      input_storage.span(), rows, columns, columns);
  if (!input) {
    std::fprintf(stderr, "%s\n", tilecpp::format(input.error()).c_str());
    return 1;
  }

  tilecpp::owning_buffer<std::uint8_t> quantized_storage(rows * columns);
  const auto quantized = tilecpp::matrix_view<std::uint8_t>::create(
      quantized_storage.span(), rows, columns, columns);
  tilecpp::owning_buffer<float> scales(rows);

  const auto status = tilecpp::quantize_rows(*input, *quantized, scales.span());
  if (!status) {
    std::fprintf(stderr, "%s\n", tilecpp::format(status.error()).c_str());
    return 1;
  }
  // quantized_storage now holds one E4M3FN byte per element; scales holds
  // one per-row scale factor.
}
```

Per-block scaling (one scale per 128-column block, including a shorter trailing
block) and the NEON backend are type-level choices on the same call:

```cpp
#include <tilecpp/tilecpp.hpp>

using policy = tilecpp::per_block_scale<tilecpp::e4m3fn, 128>;
const std::size_t blocks = policy::block_count(columns);
tilecpp::owning_buffer<float> scales(rows * blocks);  // row-major

const auto status = tilecpp::quantize_rows<
    tilecpp::e4m3fn, policy, tilecpp::sequential_neon>(
    *input, *quantized, scales.span());
```

`sequential_neon` exists only on AArch64. Portable code can use
`tilecpp::vectorized_sequential`, which selects the NEON backend on AArch64 and
falls back to the scalar `sequential` policy elsewhere;
`tilecpp::native_simd_available` exposes the choice as a constant.

### Asynchronous batch

The same numerical work can run through the sender pipeline or the coroutine
task. A batch owns its input, output and scale storage; the operation keeps
that storage alive until every work unit has completed.

```cpp
#include <tilecpp/tilecpp.hpp>

#include <stop_token>
#include <vector>

using namespace tilecpp;

auto start = async::batch<per_row_scale<e4m3fn>>::create(rows, columns);
if (!start) { /* handle error */ }
async::batch<per_row_scale<e4m3fn>> batch = std::move(*start);
// ... fill batch.input() ...

async::thread_pool pool(4);
async::execution_options options;
options.workers = 4;
options.unit_size = 8;                 // eight rows per work unit
options.max_batches_in_flight = 2;

std::stop_source cancellation;
std::vector<async::batch<per_row_scale<e4m3fn>>> batches;
batches.push_back(std::move(batch));

// Sender mode, or async::run_mode::coroutine / sequential.
auto report = async::run_batches<per_row_scale<e4m3fn>>(
    pool, std::move(batches), options, async::run_mode::sender,
    cancellation.get_token());

for (const auto& outcome : report.outcomes) {
  if (outcome.is_delivered()) {
    // outcome.result->quantized(), outcome.result->scales()
  } else if (outcome.is_failed()) {
    // outcome.failure->code / message
  } else {
    // stopped: cancellation was observed; no result is delivered
  }
}
```

A single batch can also be used directly: `async::quantize_batch_sender(...)`
returns a stdexec sender (success: `batch_result`, error: `tilecpp::error`,
cancellation: stopped) and `async::quantize_batch_task(...)` returns a
`stdexec::task<batch_outcome>` that composes the same three stages with
`co_await`.

## Numerical conventions (summary)

- Format: OCP/ONNX **E4M3FN** (sign 1, exponent 4 with bias 7, mantissa 3);
  largest finite value `448`; no infinities; `0x7F`/`0xFF` are NaNs.
- Encoding: round-to-nearest, ties-to-even; saturating overflows to `±448`;
  NaN and `±Inf` encode to the canonical NaN `0x7F`; signed zero is preserved.
- Decoding is exact: every finite E4M3FN value is exactly representable as a
  `float`.
- Scaling: per-row or per-block (`per_block_scale<N, Extent>`); each segment
  uses `max_abs(finite segment values) / 448`, and all-zero / all-non-finite
  segments use scale `1`. Padding and non-finite values do not influence the
  scale. Scales are stored row-major as
  `scales[row * block_count + block]`.
- The NEON backend is bit-identical to the scalar reference for encoding,
  decoding, quantization and dequantization, including subnormals, saturation,
  NaN, signed zero, trailing blocks and padded/unaligned views. It divides in
  double precision and rounds once to float, exactly like the scalar path.
- All runtime dimension, stride, storage, shape and scale errors are reported
  through `std::expected`; incompatible types and policies are rejected at
  compile time by concepts.
- Unaligned SIMD loads/stores are used deliberately: rows are views into
  caller storage with arbitrary strides, so alignment is not assumed. The
  measured penalty is within run-to-run noise (see the benchmark section).
- In the asynchronous layer, a batch owns its storage until every work unit has
  completed; inputs are immutable during execution and workers write disjoint
  output bytes and scale slots. Validation failures travel through the sender
  error channel (`tilecpp::error`), cancellation is a distinct stopped outcome,
  and a failed or cancelled batch is never delivered as a successful result.

The full specification is in [docs/design.md](docs/design.md).

## Benchmarks

Build in Release; both benchmarks print a warning when built without
optimization. They use fixed seeds and fixed sample counts, and verify that the
implementations being compared produce bit-identical results before timing.

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DTILECPP_WERROR=ON
cmake --build build-release

# Kernel matrix: generic SIMD vs hand-specialized SIMD, per-row and per-block.
./build-release/benchmarks/tilecpp_bench

# Execution matrix: sequential vs sender vs coroutine, 1-8 workers/in flight.
./build-release/benchmarks/tilecpp_async_bench
```

The complete machine-readable output of the runs quoted below is committed in
[benchmarks/results](benchmarks/results/README.md). Exact commands, method
details, the full tables and the interpretation are in
[docs/report.md](docs/report.md) and
[benchmarks/README.md](benchmarks/README.md).

### Kernel matrix

Measured on an Apple M1 MacBook Air (macOS 27, Apple clang 21.0.0, Release):
median per-element cost in ns for the generic SIMD kernel (per-row), and the
generic/specialized execution-time ratio for each scaling policy (each ratio
compares that policy's own generic and specialized costs). The proposal target
is **≤ 1.10x**.

| shape | op | generic per-row ns | ratio (per-row) | ratio (block 128) | ratio (block 512) | ratio (block 32) |
|-------|----|------------|-----------------|-------------------|-------------------|------------------|
| 128x256 | q | 0.787 | 1.047 | 1.062 | 1.045 | 1.150 |
| 128x256 | d | 0.427 | 1.073 | 1.090 | 1.068 | 1.267 |
| 256x1024 | q | 0.738 | 1.014 | 1.050 | 1.027 | 1.118 |
| 256x1024 | d | 0.405 | 1.020 | 1.070 | 1.013 | 1.258 |
| 512x4096 | q | 0.725 | 1.000 | 1.049 | 1.019 | 1.114 |
| 512x4096 | d | 0.400 | 1.005 | 1.057 | 1.013 | 1.248 |

Per-row scaling (the baseline the specialized implementation was written for)
meets the target in all six cases, and so do block extents 128 and 512. Extent
32 misses: a few nanoseconds of generic per-block validation and bookkeeping
are not amortized over 32 elements (up to 1.27x for dequantization). This is a
real, reproducible property of the granularity, not noise, and it is why
`per_block_scale` defaults to extent 128. The generic SIMD kernel is about 15x
faster than the scalar reference for quantization and 11x for dequantization.
p95 per-element cost is within about 4% of the median in every case; the
p95/spread columns and the alignment experiment are in the full tables.

### Execution matrix

The same per-row E4M3FN quantization, unit size 8, four batches in flight, and
the NEON backend. Throughput in GB/s:

| shape | sequential | sender w=1 | w=2 | w=4 | w=8 |
|-------|------------|------------|-----|-----|-----|
| 128x256 (32K) | 6.11 | 5.73 | 8.59 | 10.37 | 7.62 |
| 256x1024 (262K) | 6.70 | 6.58 | 12.30 | 20.37 | 20.38 |
| 512x4096 (2.1M) | 6.82 | 6.81 | 13.34 | 24.23 | 25.85 |

One worker is at best break-even with sequential. Two workers already win on
every shape (1.41–1.96x); four workers reach 1.70–3.55x; eight workers add only
7% on the largest shape, nothing on the medium one and hurt the small one,
because the machine has four performance and four efficiency cores and the
memory system, not arithmetic, is the limit.

The coroutine task is within the proposal's 10% throughput target of the sender
pipeline on large workloads (median coroutine/sender ratio 1.000 and 0.998 over
32 large cases in two runs; the individual noisy cases are discussed honestly
in the report). On the smallest 32K workload it is 9–14% slower, where the
fixed coroutine setup is comparable to the whole batch.

Peak tracked heap is dominated by the eight pre-created batch payloads (1.25,
10.01 and 80.02 MiB for the three shapes; measured 1.40–1.56, 11.03–11.25 and
88.04–88.34 MiB including pipeline state and buffered results). It does not
depend on the in-flight limit, because the runner constructs every operation up
front. Allocations per batch scale with the number of work units: at unit size
1/8/32 on the large shape the sender needs 516.8/68.8/20.8 allocations per
batch; the coroutine adds 23 in every case.

## Demonstration

`examples/tilecpp_demo` is deterministic (fixed inputs, no timing) and shows
the four behaviours the proposal promises: a delivered batch with its result, a
failed batch with an error and no result, a cancelled batch with a distinct
stopped outcome and no result, and a delivered result that remains valid after
its batch and run report are gone. It exits non-zero if any of its 29 checks
fails, and is registered with CTest.

```sh
cmake --build build-release --target tilecpp_demo
./build-release/examples/tilecpp_demo
```

Expected output:

```text
TileCpp demonstration: execution, errors, cancellation, lifetime
numerical policy: E4M3FN; scaling: per-row; backend: scalar reference

[1] successful execution (per-row E4M3FN quantization)
    batch 0: delivered (rows=3, columns=8, scales=3)
    batch 1: delivered (rows=3, columns=8, scales=3)
    first scale: 0.0178571437
    first row bytes (hex): 66 6e 72 76 79 7a 7c 7e
    coroutine task: delivered; bytes and scales identical to the sender pipeline: yes
    dequantization of the result is exact: yes

[2] failure: a scale policy returns an invalid scale
    batch 0: failed
    error: invalid_scale: quantize_rows: scale must be finite and positive, got -1.000000
    batch 1: failed
    => each failed batch carries an error and no result; the run itself completed normally

[3] cancellation: a stop request before submission
    batch 0: stopped
    stopped is distinct from delivered and failed; cancelled batch was never delivered as success

[4] storage lifetime: the result outlives batch and report
    the batch object and the run report are gone; the result is still readable
    checksum before/after: 8ca971c8e6f895c5 / 8ca971c8e6f895c5 (identical)

29 checks, 0 failure(s)
demo passed
```

## Repository layout

```text
include/tilecpp/       public headers (policies, backends, views, kernels)
include/tilecpp/async/ asynchronous batch, pipeline, task and thread pool
src/                   compiled library sources
tests/                 C++ test suite and committed reference vectors
tests/data/            deterministic vectors generated by the Python reference
tools/                 independent Python reference and vector generator
benchmarks/            kernel and execution-comparison benchmarks
benchmarks/results/    committed output of the milestone-4 measurement run
examples/              deterministic execution/cancellation demonstration
third_party/stdexec/   pinned dependency record and license
docs/report.md         design and measurement report (presentation-ready)
docs/design.md         architecture, numerical specification, measurements
```

### Documentation

- [docs/report.md](docs/report.md) — the design-trade-off report: problem,
  design, correctness evidence, complete measurement results, crossover and
  limits, trade-offs, course themes and future work.
- [docs/design.md](docs/design.md) — the detailed design and interface
  specification, with the measurement method and results.
- [benchmarks/README.md](benchmarks/README.md) — how to reproduce the
  benchmarks, the full method and the committed result files.
- [third_party/stdexec/README.md](third_party/stdexec/README.md) — the pinned
  commit, license and offline-build override.

## Milestones

1. Repository scaffold, scalar E4M3FN quantization with per-row scales, Python
   reference vectors and sanitizer-tested unit tests. *(merged)*
2. Per-block scaling policy, NEON SIMD backend, generic-vs-specialized
   comparison, per-block and SIMD tests. *(merged)*
3. Pinned `stdexec`, coroutine/sender batch interface, fixed-size thread pool,
   ownership and cancellation tests, and the sequential/sender/coroutine
   comparison. *(merged)*
4. Full kernel and execution measurement matrices (median/p95 cost and
   latency, throughput, tracked peak memory, allocation counts), the
   design-trade-off report and the execution/cancellation demonstration.
   *(this revision)*

## Regenerating the reference vectors

Only needed when the Python reference model or the vector format changes;
regeneration is byte-identical:

```sh
python3 tools/generate_test_vectors.py
```
