# Benchmarks

This directory contains the two deterministic benchmarks behind the
milestone-4 measurement matrix:

- **`bench.cpp` — kernel matrix.** Generic SIMD versus a directly specialized
  SIMD implementation across three representative shapes, both scaling policies
  (per-row and per-block extents 32, 128 and 512) and both operations, with
  median/p95 per-element cost, spread, throughput and the proposal's 1.10x
  target check. The scalar backend is measured as the reference.
- **`async_bench.cpp` — execution matrix.** Sequential execution versus the
  sender pipeline versus the coroutine task on identical numerical work over
  matrix size, work-unit size, worker count (1, 2, 4, 8) and batches in flight
  (1, 2, 4, 8), reporting throughput, median/p95 batch latency, tracked peak
  heap memory and allocation counts.

The design and measurement report is [docs/report.md](../docs/report.md); the
committed output of the measured runs is in
[results/](results/README.md). Method notes and definitions are repeated here
so the numbers can be reproduced and interpreted without the report.

## Files

- `bench.cpp` — kernel-matrix driver. On AArch64 it also validates that the
  specialized baseline is bit-identical to the generic SIMD path for **every**
  scaling policy and shape before timing.
- `specialized_neon.hpp` — the hand-specialized NEON baseline. It is **not part
  of the public API** and exists only to measure the cost of the generic
  structure: hard-coded per-row or per-block scaling, contiguous rows, fixed
  32-column chunks, minimal validation and no policy dispatch. It reproduces
  the library's documented rounding points exactly (float64 division and
  scale, round-to-nearest-even E4M3FN encoding, float32 dequantization
  multiply), so the comparison does not trade numerical rules for speed.
- `async_bench.cpp` — execution-matrix driver. It replaces the global
  allocation functions to count every heap allocation and track live/peak heap
  during a run, measures sequential/sender/coroutine execution of the same
  per-row E4M3FN quantization, and verifies bit-identical bytes and scales
  before timing.
- `results/` — committed plain-text output of two complete runs of both
  benchmarks (run 1 is the run quoted in the report; run 2 documents
  run-to-run variance).

## Kernel matrix

### Method

- Shapes: 128x256 (32K elements), 256x1024 (262K), 512x4096 (2.1M).
- Policies: per-row, per-block extents 32, 128 and 512.
- Operations: quantize and dequantize.
- Deterministic seeded input with a representative magnitude mix (zero, ±448,
  denormals, finite values).
- 5 warm-up calls, then 21 interleaved samples per implementation; each sample
  repeats the kernel enough to run for roughly 30 ms.
- Implementations are sampled round-robin with a rotating start, so a transient
  slow period or thermal drift affects all of them similarly.
- Reported cost is the median per-element time; **p95 is the nearest-rank 95th
  percentile of the same 21 samples**; `spread%` is the p10–p90 range as a
  percentage of the median.
- Throughput is the bytes read and written by one kernel call (input, output
  and scales) divided by the median time.
- A compiler barrier (`std::atomic_signal_fence`) around each call prevents
  dead-store elimination from removing measured work.
- Before timing, all specialized/generic pairs are checked for bit-identical
  quantized bytes, scales and dequantized floats.

### Results (run 1)

Machine: Apple M1 MacBook Air (8 GB, 4 performance + 4 efficiency cores),
macOS 27, Apple clang 21.0.0, Release build. Medians of 21 samples; p95 in
parentheses; ns per element (lower is better).

Per-row scaling (the proposal's target check, **≤ 1.10x**):

| shape | op | scalar | generic | specialized | ratio | generic GB/s |
|-------|----|--------|---------|-------------|-------|--------------|
| 128x256 | q | 11.216 | 0.787 (0.819) | 0.752 (0.756) | 1.047 | 6.37 |
| 128x256 | d | 4.476 | 0.427 (0.428) | 0.398 (0.399) | 1.073 | 11.76 |
| 256x1024 | q | 11.156 | 0.738 (0.739) | 0.728 (0.729) | 1.014 | 6.78 |
| 256x1024 | d | 4.429 | 0.405 (0.406) | 0.397 (0.398) | 1.020 | 12.35 |
| 512x4096 | q | 11.163 | 0.725 (0.728) | 0.725 (0.727) | 1.000 | 6.90 |
| 512x4096 | d | 4.435 | 0.400 (0.400) | 0.398 (0.399) | 1.005 | 12.51 |

Per-block scaling, generic / specialized ratio:

| extent | shape | q ratio | d ratio | verdict |
|--------|-------|---------|---------|---------|
| 128 | 128x256 | 1.062 | 1.090 | pass |
| 128 | 256x1024 | 1.050 | 1.070 | pass |
| 128 | 512x4096 | 1.049 | 1.057 | pass |
| 512 | 128x256 | 1.045 | 1.068 | pass |
| 512 | 256x1024 | 1.027 | 1.013 | pass |
| 512 | 512x4096 | 1.019 | 1.013 | pass |
| 32 | 128x256 | 1.150 | 1.267 | miss |
| 32 | 256x1024 | 1.118 | 1.258 | miss |
| 32 | 512x4096 | 1.114 | 1.248 | miss |

Per-row and extents 128/512 meet the target; extent 32 misses because a few
nanoseconds of generic per-block work (scale validation, span construction,
error-slot bookkeeping, backend call boundary) are not amortized over only 32
elements. Dequantization has less per-element work than quantization, so the
relative cost is largest there. This is a systematic property of the
granularity, not noise, and it is why the default extent is 128.

Per-block cost relative to per-row (generic SIMD, 512x4096):

| policy | quantize | vs per-row | dequantize | vs per-row |
|--------|----------|------------|------------|------------|
| per-row | 0.725 | — | 0.400 | — |
| per-block-512 | 0.750 | +3.4% | 0.404 | +1.0% |
| per-block-128 | 0.836 | +15.3% | 0.424 | +6.0% |
| per-block-32 | 1.134 | +56.4% | 0.509 | +27.2% |

### Alignment

Generic SIMD per-row quantization of 256x1024 with a deliberately misaligned
input pointer: 0.739 ns/element at offset 0, 0.744 at every misaligned offset
(worst-case ratio 1.007). The library therefore keeps the unaligned-load path
and does not add an aligned owning buffer.

## Execution matrix

### Method

`async_bench.cpp` compares three execution policies on the same per-row E4M3FN
quantization:

- **sequential** — the reference batch path, work units one after another;
- **sender** — one stdexec sender pipeline per batch on a fixed-size CPU
  thread pool (`exec::static_thread_pool`);
- **coroutine** — one `stdexec::task` per batch that `co_await`s the same three
  stage senders.

All modes use the best conversion backend in the build
(`vectorized_sequential`: NEON on AArch64, the scalar reference elsewhere), so
the numerical work is identical and the comparison isolates execution overhead.
The driver warms the CPU, the pool and both asynchronous code paths for about
300 ms before the first case, and verifies bit-identical outputs before timing.

The matrix:

| parameter | values |
|-----------|--------|
| shape | 128x256, 256x1024, 512x4096 |
| rows per work unit | 1, 8, 32 |
| workers | 1, 2, 4, 8 |
| batches in flight | 1, 2, 4, 8 |
| batches per sample | 8 |
| warm-up / timed samples | 3 / 15 per case |
| case rows | 36 sequential baselines + 288 asynchronous cases |

Each timed round runs all three modes with a rotating order, so drift and
thermal effects do not systematically favour one mode. Batch creation and input
filling happen before the timed region; only `run_batches` is measured.

Definitions:

- **Throughput** counts input (4 B), output (1 B) and scale (4 B per row) moved
  by the submitted batches, divided by measured wall time.
- **Batch latency** runs from operation start to terminal completion; time
  spent waiting for an in-flight slot is excluded from that batch's latency but
  included in wall time and throughput.
- **Allocations per batch** come from a benchmark-local global allocation
  replacement, so they include stdexec operation states, coroutine frames,
  pipeline nodes, per-unit error slots and report vectors. Batch construction
  and input filling are excluded.
- **Peak heap** is the peak tracked live heap during the run, including the
  pre-created batch storage (the operation owns it) and excluding thread stacks
  and the loader. Process peak RSS is printed separately.
- **spread%** is the p10–p90 range of the per-sample throughput relative to the
  median throughput, i.e. run-to-run noise inside a case.
- The coroutine-overhead target (coroutine within 10% of the sender pipeline
  for sufficiently large tasks) is evaluated on 512x4096, unit sizes 8 and 32,
  across all worker counts and in-flight limits (32 cases per run).

### Results (run 1)

Release, Apple M1 MacBook Air (macOS 27, Apple clang 21.0.0), 8 hardware
threads. Unit size 8, four batches in flight, sender throughput in GB/s:

| shape | sequential | w=1 | w=2 | w=4 | w=8 |
|-------|------------|-----|-----|-----|-----|
| 128x256 | 6.11 | 5.73 | 8.59 | 10.37 | 7.62 |
| 256x1024 | 6.70 | 6.58 | 12.30 | 20.37 | 20.38 |
| 512x4096 | 6.82 | 6.81 | 13.34 | 24.23 | 25.85 |

p95 batch latency (ms) at unit size 8 and four batches in flight:

| shape | sequential | w=1 | w=2 | w=4 | w=8 |
|-------|------------|-----|-----|-----|-----|
| 128x256 | 0.028 | 0.113 | 0.085 | 0.084 | 0.103 |
| 256x1024 | 0.197 | 0.795 | 0.540 | 0.261 | 0.342 |
| 512x4096 | 1.586 | 6.168 | 3.939 | 2.020 | 2.115 |

Large workload, four workers, unit size 8, in-flight limit sweep:

| in flight | sender GB/s | sender median / p95 ms | coroutine GB/s |
|-----------|-------------|------------------------|----------------|
| 1 | 18.13 | 0.456 / 0.816 | 20.18 |
| 2 | 22.44 | 0.834 / 1.284 | 23.19 |
| 4 | 24.23 | 1.612 / 2.020 | 23.91 |
| 8 | 25.10 | 2.082 / 3.314 | 25.17 |

Large workload, four workers, four batches in flight, unit-size sweep:

| unit | sender GB/s | coroutine GB/s | sender allocs/batch | coroutine allocs/batch |
|------|-------------|----------------|---------------------|------------------------|
| 1 | 21.96 | 21.95 | 516.8 | 539.8 |
| 8 | 24.23 | 23.91 | 68.8 | 91.8 |
| 32 | 24.88 | 25.10 | 20.8 | 43.8 |

Parallel speedup (sender / sequential, four batches in flight):

| shape | unit | w=1 | w=2 | w=4 | w=8 |
|-------|------|-----|-----|-----|-----|
| 128x256 | 1 | 0.78 | 1.00 | 1.34 | 1.03 |
| 128x256 | 8 | 0.93 | 1.41 | 1.70 | 1.25 |
| 128x256 | 32 | 0.95 | 1.38 | 1.57 | 1.48 |
| 256x1024 | 1 | 0.93 | 1.66 | 2.76 | 2.69 |
| 256x1024 | 8 | 0.98 | 1.84 | 3.04 | 3.04 |
| 256x1024 | 32 | 0.99 | 1.85 | 2.98 | 3.07 |
| 512x4096 | 1 | 0.99 | 1.90 | 3.22 | 3.67 |
| 512x4096 | 8 | 1.00 | 1.96 | 3.55 | 3.79 |
| 512x4096 | 32 | 1.01 | 1.71 | 3.65 | 3.91 |

Parallelism starts to pay with two workers and four batches in flight: at 32K
elements, two workers give 1.41x at unit size 8 and four give 1.70x, while a
single worker is a 7% loss. The 32K workload is the crossover region because
the whole batch is about 28 µs, comparable to the fixed per-batch cost; at
262K and 2.1M elements the gain is 1.8–3.0x and 2.0–3.9x. Eight workers do not
approach an eight-way speedup: the machine has four performance and four
efficiency cores, and the single-thread NEON kernel is already close to the
memory system.

Coroutine overhead: over the 32 large-workload cases, the coroutine/sender
throughput ratio had median 1.000 (run 1) and 0.998 (run 2), with one noisy
case below 0.91 in each run, on a different case each time (the report
discusses this). The coroutine adds 23 allocations per batch over the sender
pipeline in every case. On the smallest 32K workload it is 9–14% slower, where
the fixed coroutine setup is comparable to the whole batch.

Peak tracked heap, 8-batch payload versus measured peak across the matrix:

| shape | payload MiB | measured peak MiB |
|-------|-------------|-------------------|
| 128x256 | 1.25 | 1.40–1.56 |
| 256x1024 | 10.01 | 11.03–11.25 |
| 512x4096 | 80.02 | 88.04–88.34 |

The peak is dominated by the batch storage and does not depend on the in-flight
limit: `run_batches` constructs every operation state and every batch storage
up front. Process peak RSS for the whole benchmark was 103.91 MiB.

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
optimization. The kernel workload fits comfortably in memory (the largest shape
is 512x4096 floats, about 10 MB of traffic per call). The execution matrix
pre-creates eight batches of up to 2.1M elements (about 80 MiB of payload) and
needs no input files; the first CMake configure downloads the pinned stdexec
archive.

## Limitations

These are single-machine, single-run medians from a laptop without CPU pinning
or thermal control. Ratios and trends are more meaningful than absolute
numbers; the committed run-2 output quantifies run-to-run variance. The
execution matrix uses per-row scaling and quantization; per-block scaling and
dequantization are covered by the kernel matrix. The coroutine target is
reported honestly: the median is within the target, but individual noisy cases
can fall below it. See [docs/report.md](../docs/report.md) for the full
discussion and for the future-work list.
