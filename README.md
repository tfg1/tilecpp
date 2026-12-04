# TileCpp

TileCpp is a C++23 library for generic FP8 quantization. It separates the
numerical format, the memory layout, the scaling policy and the execution
policy behind small concepts, so the same kernels can be reused sequentially, in
parallel, or from the coroutine/sender batch interface.

**Milestone 3 (this revision):** the asynchronous batch layer on top of
NVIDIA's pinned **stdexec** dependency: an owning `batch` type, a stdexec
**sender pipeline**, a sender-aware **coroutine task** that `co_await`s the same
three stages (`prepare`, `quantize`, `deliver`), a fixed-size CPU **thread
pool** with configurable worker count, a configurable **limit on batches in
flight**, and whole-row or whole-block scheduling granularity. The synchronous
kernels from milestones 1–2 are reused unchanged and remain the correctness
reference. Buffer ownership, immutable inputs, disjoint writes, asynchronous
error reporting and cooperative cancellation are covered by dedicated tests,
including sanitizer runs with real threads. The milestone-3 benchmark compares
sequential, sender and coroutine execution on identical numerical work.

The earlier milestones delivered the scalar E4M3FN core with per-row scales
(milestone 1) and the per-block scaling policy plus a bit-exact NEON backend
(milestone 2). The scalar backend remains the correctness reference, and other
architectures fall back to it.

## Requirements

- A C++23 compiler (tested with Apple clang 21 / libc++).
- CMake >= 3.25 and Ninja (Make also works).
- Network access at configure time for the pinned stdexec archive (see
  [third_party/stdexec](third_party/stdexec/README.md)); after the first
  configure the archive is cached in the build directory. An offline build can
  point CMake at an extracted copy with
  `-DFETCHCONTENT_SOURCE_DIR_STDEXEC=/path/to/stdexec-fc5937a`.
- Python 3.9+ only for regenerating the reference vectors; the tests and
  benchmarks otherwise use the standard library and stdexec.
- The SIMD backend needs an AArch64 target and is compiled only under
  `#if defined(__aarch64__)` using `<arm_neon.h>`. On other architectures the
  scalar backend is used; the library still builds and the test suite still
  runs.

## Build and test

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DTILECPP_WERROR=ON
cmake --build build
./build/tests/tilecpp_tests
# or, when ctest is on PATH:
ctest --test-dir build --output-on-failure
```

The first configure downloads and verifies the pinned stdexec archive. The
library itself has no other third-party dependency.

Sanitizer configurations (separate build directories):

```sh
# AddressSanitizer + UndefinedBehaviorSanitizer
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug \
      -DTILECPP_SANITIZE=ON -DTILECPP_WERROR=ON
cmake --build build-asan
./build-asan/tests/tilecpp_tests

# ThreadSanitizer, meaningful now that batches run on worker threads
cmake -S . -B build-tsan -G Ninja -DCMAKE_BUILD_TYPE=Debug \
      -DTILECPP_SANITIZE_THREAD=ON -DTILECPP_WERROR=ON
cmake --build build-tsan
./build-tsan/tests/tilecpp_tests
```

`TILECPP_SANITIZE` and `TILECPP_SANITIZE_THREAD` are mutually exclusive.
`-DTILECPP_WERROR=ON` turns the project warning set into errors.
`-DTILECPP_SIMD_EXHAUSTIVE=ON` adds an opt-in test that compares the NEON and
scalar E4M3FN encoders over all 2^32 float32 bit patterns (Release build
recommended; about 18 s on an Apple M1).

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

## Benchmarking

Build in Release for both benchmarks; they print a warning when built without
optimization:

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DTILECPP_WERROR=ON
cmake --build build-release

# Milestone 2: generic SIMD vs hand-specialized SIMD kernel
./build-release/benchmarks/tilecpp_bench

# Milestone 3: sequential vs sender vs coroutine execution
./build-release/benchmarks/tilecpp_async_bench
```

### Kernel benchmark (milestone 2)

The milestone-2 measurement is a deterministic micro-benchmark comparing the
generic SIMD kernel with a benchmark-only, hand-specialized NEON
implementation (per-row scaling, contiguous rows, minimal validation). It also
reports the scalar backend as a baseline, the per-block scaling overhead and
the cost of unaligned row pointers.

Build in Release: the benchmark prints a warning when built without
optimization. It uses fixed seeds, 5 warm-up calls and 11 interleaved timed
samples per implementation; each sample runs the kernel for roughly 30 ms, and
the reported value is the median per-element cost with its p10–p90 spread and
effective throughput. Implementations are validated to produce bit-identical
outputs before timing.

Measured on an Apple M1 MacBook Air (macOS 27, Apple clang 21.0.0, Release):

| per-row case | generic/specialized quantize | generic/specialized dequantize |
|--------------|------------------------------|--------------------------------|
| 128x256      | 1.042                        | 1.064                          |
| 256x1024     | 1.024                        | 1.022                          |
| 512x4096     | 1.013                        | 1.006                          |

All cases meet the proposal target of generic within **1.10x** of specialized.
The generic SIMD kernel is about 15x faster than the scalar backend for
quantization and about 11x faster for dequantization. Per-block scaling costs
about 4% (extent 512) to 57% (extent 32) extra per element compared with
per-row, depending on how often a scale must be computed; the default extent is
128. Unaligned row pointers cost no material time (worst-case ratio 1.021
against a ~2% run-to-run spread). See
[docs/design.md](docs/design.md#11-generic-vs-specialized-measurement-milestone-2)
and [benchmarks/README.md](benchmarks/README.md) for the method, full tables
and interpretation.

### Execution comparison (milestone 3)

`tilecpp_async_bench` runs the *same* per-row E4M3FN quantization through
sequential execution, the sender pipeline and the coroutine task. It varies
matrix shape, rows per work unit, worker count and batches in flight, and
reports effective throughput, median and p95 batch latency, and heap
allocations per batch (counted with a benchmark-local global allocation
counter). Batch setup is outside the timed region; the delivered bytes and
scales are verified to be bit-identical across the three modes before timing.

Representative run on the Apple M1 development machine (Release, four batches
in flight, unit size 8 rows):

| shape    | sequential median ms | sender w=4 median ms | coroutine w=4 median ms | sender w=4 / sequential (throughput) | coroutine / sender |
|----------|----------------------|----------------------|-------------------------|--------------------------------------|---------------------|
| 128x256  | 0.027                | 0.062                | 0.060                   | 1.32                                 | 1.064               |
| 256x1024 | 0.196                | 0.252                | 0.252                   | 2.85                                 | 0.979               |
| 512x4096 | 1.540                | 1.281                | 1.316                   | 3.08                                 | 0.983               |

With a single worker the pipeline is at best break-even with sequential
(0.92–1.00x); two workers already win from 32K elements upward and reach 1.92x,
and four workers reach 3.08x on the 2.1M-element workload. The proposal's
coroutine-overhead target (within 10% of the sender pipeline for large tasks)
is met: coroutine/sender throughput was 0.983 at unit size 8 and 0.954 at unit
size 32; repeat runs spanned 0.948–1.064. The coroutine adds 23 allocations per
batch over the sender pipeline, independent of task size. Scaling from 2 to 4
workers is sublinear (12.9 → 20.7 GB/s), indicating memory-bandwidth and
dispatch limits. Method, full tables and limitations are in
[docs/design.md](docs/design.md#10-execution-comparison-milestone-3) and
[benchmarks/README.md](benchmarks/README.md).


## Repository layout

```text
include/tilecpp/       public headers (policies, backends, views, kernels)
include/tilecpp/async/ asynchronous batch, pipeline, task and thread pool
src/                   compiled library sources
tests/                 C++ test suite and committed reference vectors
tests/data/            deterministic vectors generated by the Python reference
tools/                 independent Python reference and vector generator
benchmarks/            kernel and execution-comparison benchmarks
third_party/stdexec/   pinned dependency record and license
docs/design.md         architecture, numerical specification, measurements
```

Regenerate the reference vectors (only needed when the reference model or the
vector format changes; regeneration is byte-identical):

```sh
python3 tools/generate_test_vectors.py
```

## Milestones

1. Repository scaffold, scalar E4M3FN quantization with per-row scales, Python
   reference vectors and sanitizer-tested unit tests. *(merged)*
2. Per-block scaling policy, NEON SIMD backend, generic-vs-specialized
   comparison, per-block and SIMD tests. *(merged)*
3. Pinned `stdexec`, coroutine/sender batch interface, fixed-size thread pool,
   ownership and cancellation tests, and the sequential/sender/coroutine
   comparison. *(this revision)*
4. Full benchmark matrix and measurements (throughput, p50/p95 latency, peak
   memory, allocation counts), design-trade-off report and fused SwiGLU
   stretch goal.
