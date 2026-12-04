# Benchmarks

This directory contains two deterministic benchmarks:

- the milestone-2 kernel benchmark, **generic SIMD versus a directly
  specialized SIMD implementation** (the proposal's first measurement);
- the milestone-3 execution comparison, **sequential versus sender pipeline
  versus coroutine task** on identical numerical work, varying shape, work-unit
  size, worker count and batches in flight, and reporting throughput,
  median/p95 batch latency and allocation counts.

The full milestone-4 benchmark matrix and report (peak memory, the complete
sweep, design trade-off analysis) are not part of this revision.

## Files

- `bench.cpp` — kernel benchmark driver. It measures the scalar reference
  backend, the policy-parameterized generic SIMD backend and (on AArch64) a
  hand-specialized NEON baseline. It reports per-element cost, p10–p90 spread
  and effective throughput, checks the proposal target (generic within 1.10x
  of specialized) and measures the cost of unaligned row pointers.
- `specialized_neon.hpp` — the hand-specialized baseline. It is **not part of
  the public API** and exists only to measure the cost of the generic
  structure: per-row scaling, contiguous rows, fixed 32-column chunks, minimal
  validation and no policy dispatch. It reproduces the library's documented
  rounding points exactly, so the comparison does not trade numerical rules for
  speed. `bench.cpp` verifies bit-identical outputs against the generic SIMD
  path before timing.
- `async_bench.cpp` — execution-comparison driver. It replaces the global
  allocation functions to count every heap allocation made during a run,
  measures sequential/sender/coroutine execution of the same per-row E4M3FN
  quantization, and verifies bit-identical bytes and scales before timing.

## Method

- Deterministic seeded inputs, fixed shapes and run counts.
- 5 warm-up calls, then 11 timed samples per implementation. Each sample runs
  the kernel enough times to reach roughly 30 ms.
- Implementations within a case are sampled round-robin (with a rotating start)
  so transient system noise or thermal drift affects all of them similarly.
- Reported cost is the median per-element time; `spread%` is the p10–p90 range
  as a percentage of the median.
- Throughput counts the bytes read and written by one kernel call (input,
  output and scales) divided by the median time.
- A compiler barrier (`std::atomic_signal_fence`) around each call prevents
  dead-store elimination from removing measured work.

## Running

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DTILECPP_WERROR=ON
cmake --build build-release
./build-release/benchmarks/tilecpp_bench
./build-release/benchmarks/tilecpp_async_bench
# or: cmake --build build-release --target tilecpp_bench_run
#     cmake --build build-release --target tilecpp_async_bench_run
```

Use a Release build: both executables print a warning when built without
optimization. The kernel workload fits comfortably in memory (largest shape is
512x4096 floats, about 10 MB of traffic per call). The execution comparison
uses four batches of up to 2.1M elements and needs no input files; the first
CMake configure downloads the pinned stdexec archive.

## Workload

Shapes: 128x256 (32K elements), 256x1024 (262K), 512x4096 (2.1M). Policies:
per-row (the specialized baseline's policy, so it carries the target check) and
per-block extents 32, 128 and 512. Operations: quantize and dequantize.

## Results (milestone 2)

Machine: Apple M1 MacBook Air (8 GB, 4 performance + 4 efficiency cores),
macOS 27, Apple clang 21.0.0, Release build. Medians of 11 samples, ns per
element (lower is better); one representative run.

### Per-row scaling: generic vs specialized

| shape    | op | scalar ns | generic SIMD ns | specialized ns | generic/specialized |
|----------|----|-----------|-----------------|----------------|---------------------|
| 128x256  | q  | 10.915    | 0.788           | 0.756          | 1.042               |
| 128x256  | d  | 4.508     | 0.427           | 0.401          | 1.064               |
| 256x1024 | q  | 10.710    | 0.726           | 0.709          | 1.024               |
| 256x1024 | d  | 4.356     | 0.399           | 0.391          | 1.022               |
| 512x4096 | q  | 10.696    | 0.712           | 0.703          | 1.013               |
| 512x4096 | d  | 4.357     | 0.393           | 0.391          | 1.006               |

The proposal target is **generic execution time within 1.10x of specialized**;
all six cases pass. Repeated runs produced ratios between 1.004 and
1.072, also within the target. The generic SIMD kernel is about 15x faster than
the scalar backend for quantization and about 11x faster for dequantization.

### Per-block scaling overhead (generic SIMD, 512x4096, ns/element)

| policy         | quantize | dequantize |
|----------------|----------|------------|
| per-row        | 0.712    | 0.393      |
| per-block-512  | 0.737    | 0.402      |
| per-block-128  | 0.819    | 0.421      |
| per-block-32   | 1.118    | 0.502      |

Smaller blocks pay more per element because the fixed cost of computing and
validating one scale (vectorized max + double division) is amortized over fewer
elements. This is the expected trade-off of finer-grained scaling and is why
`per_block_scale` defaults to extent 128.

### Alignment

Generic SIMD per-row quantization of the 256x1024 shape with a deliberately
misaligned input pointer:

| input float offset | misalignment | ns/element |
|--------------------|--------------|------------|
| 0                  | 0 bytes      | 0.729      |
| 1                  | 4 bytes      | 0.734      |
| 2                  | 8 bytes      | 0.742      |
| 3                  | 12 bytes     | 0.745      |

Worst-case unaligned/aligned ratio: 1.021 (second run: 1.012), i.e. within the
run-to-run noise. The library therefore keeps the unaligned-load path and does
not add an aligned owning buffer.

## Execution comparison (milestone 3)

### Method

`async_bench.cpp` compares three execution policies on the same per-row E4M3FN
quantization:

- **sequential** — the reference batch path, work units one after another;
- **sender** — one stdexec sender pipeline per batch on a fixed-size CPU
  thread pool (`exec::static_thread_pool`);
- **coroutine** — one `stdexec::task` per batch that `co_await`s the same three
  stage senders.

All modes use the best conversion backend available in the build
(`vectorized_sequential`: NEON on AArch64, the scalar reference elsewhere), so
the numerical work is identical and the comparison isolates execution overhead.
Before timing, the driver warms the CPU, the pool and both asynchronous code
paths for about 300 ms so the first case is not measured during frequency ramp.

The benchmark varies matrix shape, rows per work unit, worker count and batches
in flight:

| parameter | values |
|-----------|--------|
| shape | 128x256, 256x1024, 512x4096 |
| rows per work unit | 1, 8, 32 |
| workers | 1, 2, 4 |
| batches in flight | 1, 4 |
| batches per sample | 4 |
| warm-up / timed samples | 3 / 15 |

Before any timing the driver verifies that sequential, sender and coroutine
produce bit-identical quantized bytes and scales. Batch creation and input
filling happen before the timed region; only `run_batches` is measured. Each
timed round runs all three modes with a rotating order, so drift and thermal
effects do not systematically favour one mode.

- **Throughput** counts input (4 B), output (1 B) and scale (4 B per row) moved
  by the batches, divided by the measured wall time.
- **Batch latency** runs from operation start to terminal completion; batches
  waiting for an in-flight slot are excluded from their own latency, while wall
  time and throughput include the wait.
- **Allocations per batch** come from a benchmark-local global allocation
  replacement, so they include stdexec operation states, coroutine frames,
  pipeline nodes, the runner's slots and the kernel's per-call error slots.
  Batch construction and input filling are excluded.
- The coroutine-overhead target from the proposal (**coroutine within 10% of
  the equivalent sender pipeline for sufficiently large tasks**) is checked on
  the 512x4096 workload with unit sizes 8 and 32 and reported whether it passes
  or misses.

### Results (milestone 3)

One representative run, Release, Apple M1 MacBook Air (macOS 27, Apple clang
21.0.0, 8 hardware threads), 2026-12-04. Unit size 8 rows, four batches in
flight:

| shape    | sequential median ms | sender w=4 median ms | coroutine w=4 median ms | sender w=4 / sequential (throughput) | coroutine / sender |
|----------|----------------------|----------------------|-------------------------|--------------------------------------|---------------------|
| 128x256  | 0.027                | 0.062                | 0.060                   | 1.32                                 | 1.064               |
| 256x1024 | 0.196                | 0.252                | 0.252                   | 2.85                                 | 0.979               |
| 512x4096 | 1.540                | 1.281                | 1.316                   | 3.08                                 | 0.983               |

Coroutine-overhead target (coroutine throughput ≥ 0.91x the equivalent sender
pipeline, i.e. within 10%):

| case | coroutine/sender throughput | verdict |
|------|------------------------------|---------|
| 512x4096, unit 8, 4 workers, in flight 4 | 0.983 | pass |
| 512x4096, unit 32, 4 workers, in flight 4 | 0.954 | pass |

Repeat runs produced 0.948–1.064 on these cases. The coroutine adds 23
allocations per batch over the sender pipeline (one task frame and its await
machinery), independent of task size.

Sender throughput relative to the sequential baseline at unit size 8 / four
batches in flight:

| shape    | 1 worker | 2 workers | 4 workers |
|----------|----------|-----------|-----------|
| 128x256  | 0.92     | 1.28      | 1.32      |
| 256x1024 | 0.99     | 1.73      | 2.77      |
| 512x4096 | 1.00     | 1.92      | 3.08      |

One worker is at best break-even with sequential (scheduling/allocations
without extra parallelism); two to four workers win from 256x1024 upward, and
32K elements is the crossover region. Scaling from 2 to 4 workers is sublinear
(large case: 12.9 → 20.7 GB/s), consistent with memory-bandwidth and dispatch
limits. Work
unit size mainly controls per-batch allocations: at 512x4096 with four workers,
allocations per batch are 517.5 (unit 1), 69.5 (unit 8) and 21.5 (unit 32) for
the sender, with coroutine adding 23 in each case; throughput at that size is
flat within run-to-run noise.

Detailed tables, method notes and limitations are in
[docs/design.md](../docs/design.md#10-execution-comparison-milestone-3).


## Interpretation and limitations

The remaining generic gap is the generic machinery the specialized baseline
omits: kernel validation, one heap allocation per call for row-local error
slots, span construction and per-segment policy/backend calls. It is visible at
32K elements (quantize 1.042, dequantize 1.064) and essentially disappears at
2.1M elements (1.013, 1.006). Double-precision division is used by both
implementations, so it is not a source of difference.

The kernel numbers are single-machine, single-threaded measurements from a
laptop without CPU pinning or thermal control; ratios are more meaningful than
absolute numbers. The execution comparison adds concurrency, but it is likewise
one machine and one focused matrix: it identifies scaling and overhead trends,
not a portable performance claim. Milestone 4 will add the complete matrix,
peak-memory measurement, the design-trade-off report and the fused SwiGLU
stretch goal.
