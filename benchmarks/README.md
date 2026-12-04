# Benchmarks

This directory contains the milestone-2 micro-benchmark for the proposal's
first measurement: **generic SIMD versus a directly specialized SIMD
implementation**. The full milestone-4 benchmark harness (worker counts,
sender/coroutine comparison, p50/p95 latency, peak memory, allocation counts)
is not part of this revision.

## Files

- `bench.cpp` — deterministic benchmark driver. It measures the scalar
  reference backend, the policy-parameterized generic SIMD backend and (on
  AArch64) a hand-specialized NEON baseline. It reports per-element cost,
  p10–p90 spread and effective throughput, checks the proposal target
  (generic within 1.10x of specialized) and measures the cost of unaligned row
  pointers.
- `specialized_neon.hpp` — the hand-specialized baseline. It is **not part of
  the public API** and exists only to measure the cost of the generic
  structure: per-row scaling, contiguous rows, fixed 32-column chunks, minimal
  validation and no policy dispatch. It reproduces the library's documented
  rounding points exactly, so the comparison does not trade numerical rules for
  speed. `bench.cpp` verifies bit-identical outputs against the generic SIMD
  path before timing.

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
# or: cmake --build build-release --target tilecpp_bench_run
```

Use a Release build: the executable prints a warning when built without
optimization. The workload fits comfortably in memory (largest shape is
512x4096 floats, about 10 MB of traffic per call).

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

## Interpretation and limitations

The remaining generic gap is the generic machinery the specialized baseline
omits: kernel validation, one heap allocation per call for row-local error
slots, span construction and per-segment policy/backend calls. It is visible at
32K elements (quantize 1.042, dequantize 1.064) and essentially disappears at
2.1M elements (1.013, 1.006). Double-precision division is used by both
implementations, so it is not a source of difference.

These are single-machine, single-threaded numbers from a laptop without CPU
pinning or thermal control; ratios are more meaningful than absolute numbers.
Milestone 4 will add the larger matrix (worker counts, sender vs coroutine
pipeline, latency percentiles, peak memory, allocations) specified by the
proposal.
