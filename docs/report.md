# TileCpp: Design and Measurement Report

**Generic FP8 quantization with coroutines and the C++26 sender/receiver model**

This report is the deliverable of milestone 4 of TileCpp. It describes the
design, gathers the correctness evidence and presents the complete measurement
matrix promised by the project proposal: kernel performance (generic SIMD
versus a directly specialized implementation), execution overhead (sequential
versus a sender pipeline versus a coroutine task), numerical accuracy, peak
memory and allocation behaviour, the workload crossover where parallelism pays
off, and the trade-offs those measurements imply.

The library, tests, benchmarks and the demonstration program are in this
repository; `docs/design.md` is the detailed interface and semantics reference,
and `benchmarks/README.md` documents how to reproduce every number here.

---

## 1. Problem statement

FP8 formats such as E4M3FN reduce the memory traffic of neural-network
inference and training, but using them well requires three largely independent
decisions:

1. **the numerical rule** — how a float is encoded, decoded, rounded and
   saturated;
2. **the memory layout** — who owns the storage, how rows and blocks are
   addressed, whether padded strides are allowed;
3. **the execution policy** — scalar or SIMD, sequential or concurrent, and how
   a batch of work is composed and cancelled.

TileCpp separates these axes behind small concepts, so one numerical kernel can
run sequentially, in parallel or from an asynchronous interface without being
rewritten. The central design question of the proposal is whether this
separation can provide safe, composable concurrency while staying close to a
directly specialized implementation.

The proposal set three concrete targets, which this report checks:

| # | target | result |
|---|--------|--------|
| 1 | generic SIMD execution within **1.10x** of directly specialized SIMD | met for per-row and per-block extents 128/512; **missed for extent 32** (up to 1.27x), explained in §5.1 |
| 2 | coroutine composition within **10%** of the equivalent sender pipeline for sufficiently large tasks | met in aggregate on 512x4096 (median ratio 1.000 / 0.998 in two runs; individual noisy cases are discussed in §5.3) |
| 3 | measure throughput, median/p95 latency, peak memory and allocation counts over the full matrix | reported in §5.2–§5.4 and in the committed raw outputs under `benchmarks/results/` |

---

## 2. Design

### 2.1 Ownership versus views

`owning_buffer<T>` is the only type that owns memory: a movable RAII array with
a span interface. `matrix_view<T>` is a validated, non-owning handle to
`(pointer, rows, columns, stride)`. A view can only be built through
`matrix_view::create`, which rejects a stride smaller than the logical width,
size overflow and insufficient storage with `std::expected`. Algorithms receive
views, so they cannot accidentally read or write padding and cannot outlive
their storage by construction. `matrix_view<const T>` is the read-only form;
mutable-to-const conversion is implicit, the reverse is rejected.

This split is what makes the asynchronous layer's lifetime rule expressible:
a batch owns its input, output and scale storage; work units are views into
that storage; a delivered result shares ownership of the same storage.

### 2.2 Numerical policy: E4M3FN

The numerical policy is a type providing `storage_type`, `encode`, `decode`,
`max_finite` and `name`. TileCpp ships the OCP/ONNX **E4M3FN** format: one sign
bit, four exponent bits with bias 7, three mantissa bits, largest finite value
448, no infinities and two NaN encodings (`0x7F`, `0xFF`).

The encoding rule is total and explicitly specified:

- NaN and ±Inf encode to the canonical NaN `0x7F`; signed zero is preserved;
- finite magnitudes above 448 saturate to ±448;
- everything else rounds to nearest, ties to even on the exact input value;
- below the normal range the rule rounds on the `2^-9` subnormal grid, and
  values below half the smallest subnormal become signed zero.

Decoding is exact for every finite E4M3FN value. Quantization divides by the
scale in double precision and rounds once to float before the E4M3 rounding
point; dequantization multiplies the exactly decoded value by the scale with a
single float rounding. The Python reference mirrors those rounding points so
the committed vectors are bit-reproducible.

### 2.3 Scaling policies

Both built-in policies share one segment rule:

```text
max_abs = max |x| over finite values of the segment (padding excluded)
scale   = max_abs / 448, or 1 when max_abs is zero
```

`per_row_scale` applies the rule to a whole row; `per_block_scale<Numerical,
Extent>` applies it to segments of a compile-time `Extent` (default 128), with
the trailing segment shorter. Scales are stored row-major as
`scales[row * block_count + block]`. A custom policy can supply a different
rule without touching the kernel, but the kernel validates that every produced
scale is finite and positive (`invalid_scale`).

The extent is a template parameter so the number of scales per row is part of
the policy's static contract; the hot loop contains no runtime extent branch.

### 2.4 Backends and dispatch

A conversion backend implements three operations:

```text
segment_scale<Numerical, ScalePolicy>(segment)   -> float
quantize_block<Numerical>(source, destination, scale)
dequantize_block<Numerical>(source, destination, scale)
```

`scalar_backend` is the portable reference. On AArch64, `neon_backend` is a
hand-written NEON implementation with the same rounding points: float64
division for normalization, round-to-nearest-even mantissa increments for the
E4M3 encoding, exact bit construction for decoding, and a vectorized max
reduction for the built-in scale rule. The backend is selected at compile time
through the execution-policy type (`sequential` versus `sequential_neon`, with
`vectorized_sequential` choosing per architecture); there is no runtime CPU
dispatch and no indirect call in the kernel. Other architectures build and test
the scalar reference path.

The SIMD backend is differential-tested against the scalar reference over all
shapes, strides, block extents and tails used by the kernels, and an opt-in
exhaustive test compares the two encoders over all 2^32 float32 bit patterns.

### 2.5 Asynchronous model

The batch layer adds one execution axis on top of the synchronous kernels. A
move-only `batch<ScalePolicy>` owns an input matrix, an output byte matrix and
a scale buffer. It is submitted to one of three modes:

```text
sequential   the same work units, one after another (reference path)
sender       one stdexec sender pipeline per batch:
             schedule -> prepare -> bulk(par) quantize -> deliver
coroutine    one stdexec::task<batch_outcome> per batch that co_awaits
             the same three stage senders
```

The work units are complete rows (`unit_size` rows per unit) or complete scale
blocks (`unit_size` blocks per unit); each unit contains disjoint output bytes
and scale slots, so workers need no locks in the kernels. `stdexec::bulk` is
the join point: the deliver stage cannot run while a child unit still touches
the batch.

`async::thread_pool` wraps `exec::static_thread_pool`, created with an explicit
worker count. `run_batches` constructs every batch operation up front (stdexec
operation states are not movable) and starts at most `max_batches_in_flight` at
a time, admitting the next as each completion arrives. It returns only after
every started operation has completed. Per-batch latency is measured from the
moment its operation starts to terminal completion; waiting for an in-flight
slot is visible in wall time and throughput, not in that batch's latency.
Delivered results share ownership of the storage and can outlive both the run
and the batch object.

### 2.6 Errors, cancellation and lifetime

Runtime validation uses `std::expected<T, tilecpp::error>`, with machine
readable codes for invalid dimensions, strides, storage, scales and unsupported
inputs. In the asynchronous layer the transport changes but the values do not:

| situation | synchronous | sender pipeline | coroutine task | runner outcome |
|-----------|-------------|-----------------|----------------|----------------|
| success | value | value `batch_result` | value `batch_outcome` | `delivered` |
| validation failure | `unexpected(error)` | error channel `error` | failed value outcome | `failed` |
| cancellation | (not applicable) | stopped channel | stopped completion | `stopped` |
| worker exception | propagates | contained, becomes `error` | contained, becomes failed outcome | `failed` |

The lifetime invariants are:

1. the operation state or coroutine frame owns the batch storage from
   submission to terminal completion;
2. inputs are read through `matrix_view<const float>` only;
3. workers write disjoint output bytes and scale slots;
4. a failed or cancelled batch is never delivered as a successful result;
5. a delivered result keeps the storage alive after the run returns.

Cancellation is cooperative: the stop token is checked before scheduling, at
the start of every work unit, and once more before delivery. A unit already
running completes; the join waits for it before releasing storage. A cancelled
batch may have partially written internal buffers, but they are reachable only
through the batch that the operation owned and are discarded with the outcome.

### 2.7 Code map

```text
include/tilecpp/buffer.hpp              owning_buffer
include/tilecpp/matrix_view.hpp         validated non-owning view
include/tilecpp/fp8/                    E4M3FN policy (scalar + NEON)
include/tilecpp/quantization/           scaling policies and kernels
include/tilecpp/execution/              execution policies and backends
include/tilecpp/async/                  batch, pipeline, task, thread pool
tests/                                  74-case suite and reference vectors
tools/                                  independent Python reference/generator
benchmarks/                             kernel and execution matrices
examples/tilecpp_demo.cpp               execution/cancellation demonstration
docs/design.md                          detailed design and semantics
```

---

## 3. Correctness evidence

### 3.1 Test suite

The dependency-free C++ suite contains **74 test cases** and runs unchanged in
all verification configurations:

| configuration | command | result |
|---------------|---------|--------|
| Debug, warnings-as-errors | `-DCMAKE_BUILD_TYPE=Debug -DTILECPP_WERROR=ON` | 74/74 pass |
| Release | `-DCMAKE_BUILD_TYPE=Release -DTILECPP_WERROR=ON` | 74/74 pass |
| ASan + UBSan | `-DTILECPP_SANITIZE=ON -DTILECPP_WERROR=ON` | 74/74 pass, no sanitizer report |
| TSan (real worker threads) | `-DTILECPP_SANITIZE_THREAD=ON -DTILECPP_WERROR=ON` | 74/74 pass, zero TSan warnings |

The demo program is registered with CTest alongside the suite (2/2 tests pass
in every configuration) and passes all 29 of its checks.

### 3.2 Numerical accuracy

The evidence is committed and reproducible:

- **Decoding:** all 256 E4M3FN bit patterns are compared against the Python
  reference, which computes each value with exact rational arithmetic.
- **Encoding:** 1200 reference vectors cover every representable E4M3FN value,
  every rounding midpoint and its float32 neighbours, saturation, subnormals,
  signed zero, NaN/Inf and seeded random values.
- **Kernels:** 14 per-row and 12 per-block reference cases cover padded input
  and output strides, huge padding values, zero rows, all-non-finite blocks,
  denormal scales, saturation and trailing partial blocks; each case checks
  scale bits, quantized bytes and dequantized float bits against Python.
- **NEON versus scalar:** a differential test compares encoding, decoding,
  quantization and dequantization over shapes, block extents, padded strides,
  unaligned base offsets, empty rows and tail blocks; an opt-in exhaustive test
  (`-DTILECPP_SIMD_EXHAUSTIVE=ON`) compares the two encoders over **all 2^32
  float32 bit patterns** and passes with zero mismatches (about 18 s on the
  development machine).
- **Async execution:** sequential, sender and coroutine modes are required to
  produce bit-identical bytes and scales against the whole-matrix kernel, for
  per-row and per-block scaling, both backends, row and block granularity. The
  benchmark re-verifies this before timing every run.
- **Determinism:** `python3 tools/generate_test_vectors.py` regenerates the
  committed vectors byte-for-byte (verified with a clean working tree).

### 3.3 Concurrency semantics

Concurrency tests use real worker threads and deterministic synchronisation,
not sleeps: the in-flight window never exceeds its limit, worker use is bounded,
cancellation is requested at prepare/quantize/deliver (including while a gated
child unit is genuinely in flight), an error in one batch does not stop later
batches, failed and stopped batches expose neither a result nor partial output
through a result type, stage order is prepare → quantize → deliver, and no child
work unit survives the completion of its parent. The TSan configuration runs
these tests with zero warnings, and ASan+UBSan confirms the storage and lifetime
rules.

The demonstration program `examples/tilecpp_demo` shows the user-visible
consequences: a delivered batch with its result, a failed batch with an error
and no result, a cancelled batch with a distinct stopped outcome and no result,
and a delivered result that stays valid after its batch and run report are
destroyed.

---

## 4. Measurement method

### 4.1 Machine and build

| field | value |
|-------|-------|
| machine | Apple M1 MacBook Air, 8 GB, 8 hardware threads (4 performance + 4 efficiency cores) |
| OS | macOS 27 (Darwin 27) |
| compiler | Apple clang 21.0.0 |
| build | CMake 4.5 + Ninja, `-DCMAKE_BUILD_TYPE=Release -DTILECPP_WERROR=ON` |
| backend | `sequential_neon` (NEON) for the kernels and the async comparison |
| stdexec | pinned commit `fc5937a544db908edbde37c9aa67b8d308e6a788` |

The machine is a laptop: there is no CPU pinning and no thermal control. The
performance cores and efficiency cores are scheduled by macOS, and background
system work is not excluded. Ratios and trends are therefore more meaningful
than absolute numbers; run-to-run variance is quantified in §5.5.

### 4.2 Kernel matrix (`benchmarks/bench.cpp`)

The kernel benchmark compares three implementations on identical numerical
work, with bit-identical outputs verified before timing:

- the scalar reference backend;
- the policy-parameterized generic NEON backend;
- a hand-specialized NEON baseline that hard-codes the scaling layout,
  contiguous rows, fixed chunking and minimal validation
  (`benchmarks/specialized_neon.hpp`, not part of the public API).

Matrix: three shapes (128x256 = 32K elements, 256x1024 = 262K, 512x4096 = 2.1M)
× four scaling policies (per-row, per-block extents 32, 128, 512) × two
operations (quantize, dequantize).

Procedure: deterministic seeded input with a representative magnitude mix (zero,
±448, denormals, finite values), 5 warm-up calls, then 21 interleaved samples
per implementation; each sample repeats the kernel enough to run for roughly
30 ms. The starting implementation rotates every sample so thermal drift and
transient noise affect all implementations similarly. The reported value is the
median of the per-element costs; **p95 is the nearest-rank 95th percentile of
the same 21 samples**, `spread%` is the p10–p90 range relative to the median,
and throughput is the bytes read and written by one kernel call divided by the
median time. A compiler barrier around each call prevents dead-store
elimination. The target check compares generic and specialized median execution
times.

### 4.3 Execution matrix (`benchmarks/async_bench.cpp`)

The execution benchmark runs the same per-row E4M3FN quantization through the
three execution modes and reports throughput, median and p95 batch latency,
tracked peak heap memory and heap allocation counts.

Matrix: 3 shapes × 3 unit sizes (1, 8, 32 rows per unit) × 4 worker counts
(1, 2, 4, 8) × 4 in-flight limits (1, 2, 4, 8) × 3 modes, using per-row scaling
and the NEON backend. Sequential execution does not depend on the in-flight limit or worker count.
The table nevertheless keeps one sequential row per worker group so each block
is self-contained; those rows are identical across groups, and together with
the 288 asynchronous cases they give **324 case rows** (36 + 288).

Procedure: 8 batches per sample, 3 warm-up samples per case, 15 timed samples;
each timed round runs sequential, sender and coroutine with a rotating order.
Every mode is verified bit-identical before timing. Batch creation and input
filling are outside the timed region; only `run_batches` is measured.

Definitions:

- **throughput** = payload bytes of the submitted batches (input 4 B + output
  1 B + scale 4 B per row) divided by measured wall time;
- **batch latency** = operation start to terminal completion; time waiting for
  an in-flight slot is excluded from that batch's latency but included in wall
  time and throughput;
- **allocations per batch** = every heap allocation made during the run
  (pipeline states, coroutine frames, per-unit error slots, report vectors),
  counted by replacing the global allocation functions, divided by the number
  of batches; batch construction and input filling are excluded;
- **peak heap** = the peak tracked live heap during the run, including the
  pre-created batch storage (because the operation owns it) and excluding
  thread stacks and the loader; process peak RSS is reported separately;
- **spread%** = p10–p90 range of the per-sample throughput relative to the
  median throughput, so it reflects run-to-run noise inside a case.

The proposal's coroutine-overhead target is evaluated on the large workload
(512x4096) at unit sizes 8 and 32, across all worker counts and in-flight
limits (32 cases per run).

---

## 5. Results

All numbers below are from one representative run (2026-12-04, Release). The
complete machine-readable output of the kernel and execution matrices is
committed under [`benchmarks/results/`](../benchmarks/results/); a second run
of both benchmarks is compared in §5.5.

### 5.1 Generic versus specialized SIMD

#### Per-row scaling

Median and p95 per-element cost in ns (lower is better), generic throughput and
the generic/specialized execution-time ratio:

| shape | op | scalar ns | generic median (p95) ns | specialized median (p95) ns | generic GB/s | ratio |
|-------|----|-----------|--------------------------|------------------------------|--------------|-------|
| 128x256 | q | 11.216 | 0.787 (0.819) | 0.752 (0.756) | 6.37 | 1.047 |
| 128x256 | d | 4.476 | 0.427 (0.428) | 0.398 (0.399) | 11.76 | 1.073 |
| 256x1024 | q | 11.156 | 0.738 (0.739) | 0.728 (0.729) | 6.78 | 1.014 |
| 256x1024 | d | 4.429 | 0.405 (0.406) | 0.397 (0.398) | 12.35 | 1.020 |
| 512x4096 | q | 11.163 | 0.725 (0.728) | 0.725 (0.727) | 6.90 | 1.000 |
| 512x4096 | d | 4.435 | 0.400 (0.400) | 0.398 (0.399) | 12.51 | 1.005 |

All six per-row cases meet the proposal target of generic execution within
1.10x of specialized. The generic SIMD kernel is about 15x faster than the
scalar backend for quantization and about 11x for dequantization; the
vectorized conversion, not the policy machinery, dominates.

#### Per-block scaling

Median (p95) ns per element and generic/specialized ratio. The specialized
baseline is the same hand-written kernel with its scaling layout changed to the
matching block extent, so the comparison isolates generic structure at each
policy:

| extent | shape | op | generic median (p95) | specialized median (p95) | ratio | verdict |
|--------|-------|----|----------------------|--------------------------|-------|---------|
| 32 | 128x256 | q | 1.164 (1.170) | 1.012 (1.017) | 1.150 | miss |
| 32 | 128x256 | d | 0.518 (0.519) | 0.409 (0.410) | 1.267 | miss |
| 32 | 256x1024 | q | 1.133 (1.137) | 1.013 (1.016) | 1.118 | miss |
| 32 | 256x1024 | d | 0.512 (0.513) | 0.407 (0.407) | 1.258 | miss |
| 32 | 512x4096 | q | 1.134 (1.136) | 1.018 (1.020) | 1.114 | miss |
| 32 | 512x4096 | d | 0.509 (0.511) | 0.408 (0.409) | 1.248 | miss |
| 128 | 128x256 | q | 0.842 (0.843) | 0.793 (0.806) | 1.062 | pass |
| 128 | 128x256 | d | 0.437 (0.440) | 0.401 (0.409) | 1.090 | pass |
| 128 | 256x1024 | q | 0.833 (0.834) | 0.793 (0.795) | 1.050 | pass |
| 128 | 256x1024 | d | 0.427 (0.427) | 0.399 (0.400) | 1.070 | pass |
| 128 | 512x4096 | q | 0.836 (0.839) | 0.797 (0.800) | 1.049 | pass |
| 128 | 512x4096 | d | 0.424 (0.426) | 0.401 (0.402) | 1.057 | pass |
| 512 | 128x256 | q | 0.787 (0.790) | 0.753 (0.754) | 1.045 | pass |
| 512 | 128x256 | d | 0.426 (0.428) | 0.399 (0.400) | 1.068 | pass |
| 512 | 256x1024 | q | 0.751 (0.759) | 0.731 (0.732) | 1.027 | pass |
| 512 | 256x1024 | d | 0.403 (0.403) | 0.398 (0.399) | 1.013 | pass |
| 512 | 512x4096 | q | 0.750 (0.752) | 0.736 (0.738) | 1.019 | pass |
| 512 | 512x4096 | d | 0.404 (0.405) | 0.399 (0.400) | 1.013 | pass |

The target is met at extents 128 and 512 and missed at extent 32. This is a
real property of the measurement, not noise: the gap is systematic across
shapes and p95 tracks the median, and it has a clear explanation. The generic
kernel performs fixed per-block work that the specialized baseline omits:
runtime scale validation, `std::span` construction, error-slot bookkeeping and
a backend call boundary. The absolute cost is a few nanoseconds per block; at
extent 32 a call has only 32 elements to amortize it over, and dequantization
has less per-element work than quantization, so the relative overhead is
largest there (about +3.5 ns per 32-element block for dequantization versus
about +4.9 ns for quantization). At extent 128 and 512 the same fixed cost is
amortized and the ratio falls to 1.01–1.09. The default extent is 128 for
exactly this reason.

#### Per-block cost relative to per-row

Generic SIMD, 512x4096, ns per element:

| policy | quantize | vs per-row | dequantize | vs per-row |
|--------|----------|------------|------------|------------|
| per-row | 0.725 | — | 0.400 | — |
| per-block-512 | 0.750 | +3.4% | 0.404 | +1.0% |
| per-block-128 | 0.836 | +15.3% | 0.424 | +6.0% |
| per-block-32 | 1.134 | +56.4% | 0.509 | +27.2% |

Finer blocks buy scale precision at a per-element cost: extent 32 adds more
than 50% to quantization, extent 128 about 15%, and extent 512 is within a few
percent of per-row. This is the expected trade-off of per-block scaling.

#### Alignment

The generic SIMD kernel uses unaligned loads and stores because rows are views
into caller storage with arbitrary strides. Deliberately shifting the input by
1–3 floats on the 256x1024 per-row case costs 0.739 ns/element at offset 0 and
0.744 ns/element at every misaligned offset — a worst-case ratio of **1.007**,
inside the run-to-run noise. An aligned owning buffer would add API surface and
copies without a measured benefit.

### 5.2 Execution modes

#### Throughput scaling with workers

Sender throughput in GB/s, unit size 8, four batches in flight (the sequential
column is the same work through the reference batch path):

| shape | sequential | sender w=1 | w=2 | w=4 | w=8 |
|-------|------------|------------|-----|-----|-----|
| 128x256 (32K) | 6.11 | 5.73 | 8.59 | **10.37** | 7.62 |
| 256x1024 (262K) | 6.70 | 6.58 | 12.30 | **20.37** | 20.38 |
| 512x4096 (2.1M) | 6.82 | 6.81 | 13.34 | 24.23 | **25.85** |

A single sender worker is at best break-even with sequential (0.93–1.00x): it
pays for scheduling and per-unit work without gaining parallelism. Two workers
already win on every shape (1.41x, 1.84x, 1.96x). Four workers reach 1.70x,
3.04x and 3.55x. Eight workers — four performance plus four efficiency cores —
add a further 7% only on the largest workload, leave the medium workload
unchanged and make the smallest workload worse (7.62 GB/s versus 10.37), because
the fixed scheduling cost per batch is larger than the extra parallelism.
Efficiency cores also explain why eight workers do not approach an eight-way
speedup.

#### Latency scaling with workers

p95 batch latency in ms at unit size 8 and four batches in flight. The window
matters for the interpretation: with one worker the four batches queue behind
each other, and with more workers they share the window, so this is the
time-to-delivery under the same load for every column:

| shape | sequential | w=1 | w=2 | w=4 | w=8 |
|-------|------------|-----|-----|-----|-----|
| 128x256 | 0.028 | 0.113 | 0.085 | 0.084 | 0.103 |
| 256x1024 | 0.197 | 0.795 | 0.540 | 0.261 | 0.342 |
| 512x4096 | 1.586 | 6.168 | 3.939 | 2.020 | 2.115 |

For 32K elements the whole batch is only about 28 µs of work, so the window
and the fixed pipeline cost dominate: the p95 stays around 0.08–0.11 ms for
every worker count and eight workers are worse than four. From 262K elements
upward latency falls by roughly the worker-count ratio up to four workers
(3.0x at 262K, 3.1x at 2.1M); eight workers add latency because batches now
compete for the four efficiency cores as well. A single batch in isolation is
faster (for example 0.456 ms median at four workers on the large shape), but
its tail is noisy, which is why the loaded-window measurement is the one
reported.

#### Batches in flight

Large workload, four workers, unit size 8. Median/p95 latency grows with the
window because several batches share the same workers; throughput improves
until the window is deep enough to hide per-batch setup:

| in flight | sender GB/s | sender median / p95 ms | coroutine GB/s |
|-----------|-------------|------------------------|----------------|
| 1 | 18.13 | 0.456 / 0.816 | 20.18 |
| 2 | 22.44 | 0.834 / 1.284 | 23.19 |
| 4 | 24.23 | 1.612 / 2.020 | 23.91 |
| 8 | 25.10 | 2.082 / 3.314 | 25.17 |

One batch at a time already gives 2.66x over sequential, because one batch is
split across four workers. Going from one to four in flight adds another 34% by
overlapping the fixed per-batch cost of later batches with useful work; beyond
four the curve flattens (25.10 GB/s at eight). The latency columns are the
expected trade-off: a deeper window raises each batch's measured latency
because more batches compete for the same workers.

#### Work-unit size

Large workload, four workers, four batches in flight:

| rows per unit | sender GB/s | coroutine GB/s | sender allocs/batch | coroutine allocs/batch | sender p95 ms |
|---------------|-------------|----------------|---------------------|------------------------|---------------|
| 1 | 21.96 | 21.95 | 516.8 | 539.8 | 2.663 |
| 8 | 24.23 | 23.91 | 68.8 | 91.8 | 2.020 |
| 32 | 24.88 | 25.10 | 20.8 | 43.8 | 1.698 |

Smaller units increase parallelism but pay a kernel-call validation and
error-slot allocation per unit; at unit size 1 the large batch has 512 units
and about 517 allocations per batch. Unit size 32 amortizes that to about 21
allocations per batch and gives the best throughput and latency here. The
allocation count is the clearest evidence of the trade-off; throughput is
within a few percent across unit sizes at this shape.

#### Crossover and limits

Sender throughput relative to sequential (in-flight window 4):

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

Parallel execution starts to pay with two workers and enough batches in flight
to overlap setup: at 32K elements, two workers give 1.41x and four give 1.70x
at unit size 8, while a single worker is a 7% loss. At 262K elements the gain
is 1.84–3.04x, and at 2.1M elements 1.96–3.91x. The crossover is therefore not
a single element count: it is the point where the per-batch fixed cost is small
compared with the work and the window can hide it. At 32K elements the whole
batch takes about 28 µs, the same order as the fixed pipeline cost, so the
window and unit size matter as much as the worker count.

The scaling limits have two sources. First, the single-thread NEON kernel
sustains about 6.9 GB/s for quantization on the large shape; four workers would
reach about 27.6 GB/s if compute scaled perfectly, but the measured 24.2 GB/s
is 88% of that, consistent with memory bandwidth and dispatch pressure.
Eight workers reach only 25.9 GB/s: on this machine the four efficiency cores
and the shared memory system bound the gain. Second, fixed per-batch and
per-unit costs dominate small workloads; they are visible as the gap between
sequential and one sender worker and as the high allocation counts at unit
size 1.

### 5.3 Coroutine versus sender

Two runs of the full matrix, evaluated on 32 large-workload cases each
(512x4096, unit sizes 8 and 32, all worker counts and in-flight limits):

| run | coroutine/sender throughput min | median | max | cases below 0.91 |
|-----|---------------------------------|--------|-----|------------------|
| 1 | 0.848 | 1.000 | 1.113 | 1 |
| 2 | 0.837 | 0.998 | 1.049 | 1 |

The median is effectively 1.0: on sufficiently large tasks the coroutine task
adds no measurable throughput penalty, so the proposal target (within 10%) is
met in aggregate. The two "misses" do not reproduce on the same case: run 1's
miss was 512x4096, unit 32, two workers, four in flight (a case whose per-sample
throughput spread was 45–66% in that run); run 2's miss was unit 32, eight
workers, four in flight. Both are consistent with the noisy tail of a laptop
measurement rather than a systematic coroutine cost, and the median and the
overwhelming majority of cases are far inside the target. The coroutine also
adds 23 allocations per batch over the sender pipeline (one task frame and its
await machinery), independent of task size.

On the smallest 32K workload the coroutine is slower than the sender at four
workers (0.863x in run 1, 0.908x in run 2): the fixed coroutine setup is
comparable to the 28 µs batch. That workload is not "sufficiently large" in the
sense of the proposal target, but the result is reported rather than hidden.

### 5.4 Peak memory and allocations

The run pre-creates eight batches per sample, so the tracked peak heap is
dominated by their payload (input 4 B + output 1 B + scales 4 B per row):

| shape | 8-batch payload MiB | measured peak heap MiB (min–max over 324 rows) | overhead |
|-------|--------------------|------------------------------------------------|----------|
| 128x256 | 1.25 | 1.40 – 1.56 | 0.15–0.31 |
| 256x1024 | 10.01 | 11.03 – 11.25 | 1.02–1.24 |
| 512x4096 | 80.02 | 88.04 – 88.34 | 8.02–8.32 |

The overhead is about 10–12% of the payload and does not depend on the worker
count, in-flight limit or mode: it is the pipeline state, coroutine frames,
per-unit error slots and result/report vectors. Notably, the peak does **not**
fall when the in-flight limit is 1, because `run_batches` constructs every
batch operation and every batch storage up front and only limits how many are
started at a time. Memory therefore scales with the number of submitted
batches, not with concurrency; a streaming runner that admitted batches lazily
would reduce peak memory for large submissions (future work). Process peak RSS
for the whole benchmark was 103.91 MiB, including thread stacks and the loader.

Allocations per batch (unit size 8, four workers, four in flight):

| shape | sequential | sender | coroutine |
|-------|------------|--------|-----------|
| 128x256 | 18.2 | 20.8 | 43.8 |
| 256x1024 | 34.2 | 36.8 | 59.8 |
| 512x4096 | 66.2 | 68.8 | 91.8 |

The counts grow with the number of work units, not with the worker count: a
batch has one per-unit error-slot allocation for each unit it schedules, so
unit size 1 on the large shape costs 516.8 allocations per batch versus 20.8 at
unit size 32. The sender adds about 2.6 allocations over the sequential path;
the coroutine adds 23 more than the sender in every case.

### 5.5 Run-to-run variance

The sequential baselines are stable across the two runs: 6.11/6.12,
6.70/6.69 and 6.82/6.81 GB/s for the three shapes at unit size 8. Sender and
coroutine throughput varies more: on the large shape at four workers and four
in flight, sender throughput was 24.23/24.22 GB/s and coroutine throughput
23.91/23.58 GB/s; sender p95 latency was 2.020/1.959 ms. On the medium shape at
eight workers, sender throughput moved from 20.38 to 19.51 GB/s. The per-sample
p10–p90 spread exceeded 30% in 45 of 324 rows in run 1 and 42 of 324 in run 2,
and the noisiest row reached 91% (128x256, four workers, unit 32, in-flight
limit 2); 20 of 108 large-workload rows exceeded 20% in run 1. The noisy rows
are those where a timed sample is only a few hundred microseconds and thread
wake-up latency is a large fraction of it. This is why the report emphasises
ratios and trends, reports the spread, and does not present a single absolute
number as portable. The kernel matrix is much more stable: repeated runs
changed absolute per-element costs by less than 1% and all generic/specialized
ratios by at most 0.008.

---

## 6. Trade-offs and limitations

- **Generic structure has a measurable cost only at small granularity.** The
  per-row generic SIMD kernel is within 1.10x of the specialized baseline
  everywhere, and within 0.5% at 2.1M elements; the per-block extent-32 case
  misses because a few nanoseconds of generic per-block work are not amortized
  over 32 elements. Extent 128 is the default precisely because it stays within
  the target while being usefully fine-grained.
- **One pinned third-party dependency.** Milestones 1–2 were dependency-free.
  The asynchronous layer uses NVIDIA stdexec (Apache-2.0 with LLVM exceptions)
  pinned to an immutable commit and fetched with a SHA-256-verified archive;
  stdexec's own CMake project is not used. An offline build can point
  `FETCHCONTENT_SOURCE_DIR_STDEXEC` at an extracted copy. This is the right
  trade-off for a project whose subject is the C++26 sender/receiver model, but
  it does mean a clean configure needs network access once.
- **The asynchronous layer sits above the kernel, not inside it.** Whole work
  units are scheduled on the pool and each unit calls the sequential kernel (or
  the same backend operations). This reuses the kernels unchanged, avoids
  nested schedulers and keeps the kernel free of threading primitives. The cost
  is one validation boundary and one error-slot allocation per unit, which the
  unit-size sweep makes visible: unit size 1 is about 25x the allocation count
  of unit size 32 on the large shape. Reusing error slots per batch would
  remove most of that cost and is future work.
- **Peak memory scales with submitted batches, not with the window.** The
  runner must construct stdexec operation states up front because they are not
  movable, and each batch owns its storage from submission. The in-flight limit
  bounds concurrency, not memory. A streaming runner would bound memory by the
  window at the cost of more complex admission logic.
- **Cooperative cancellation only.** A unit already inside a kernel runs to
  completion; the parent waits for started children before releasing storage.
  This is the only safe ownership rule with the current storage model, but it
  means cancellation latency is bounded by a work unit, not by an instruction.
- **Latency definition.** Queueing behind the in-flight window is excluded from
  a batch's own latency but included in throughput and wall time. That is the
  useful metric for comparing stage overheads; it is not an end-to-end service
  time.
- **Compile-time backend selection.** NEON is chosen by the execution-policy
  type; there is no runtime CPU dispatch and no x86 backend. This keeps the
  kernel free of indirect calls and makes the differential tests exact, but a
  binary built on one architecture uses the scalar reference on another.
- **Unaligned SIMD accesses.** The kernels do not assume 16-byte alignment;
  the measured penalty is inside noise (1.007 worst case). An aligned owning
  buffer would add API surface for no measured gain.
- **Measurement scope.** The execution comparison uses per-row scaling and
  quantization; per-block scaling and dequantization are covered by the kernel
  matrix. The numerical work is identical across modes, so the execution
  comparison isolates scheduling. All measurements are single-machine,
  unpinned laptop measurements; they identify trends, not portable absolute
  performance.
- **Optional stretch goal not pursued.** The proposal's optional fused-SwiGLU
  stretch goal was not pursued; the final milestone prioritised the required
  kernel and execution matrices, the report and the demonstration.

---

## 7. Relationship to the course themes

**Error handling.** TileCpp uses `std::expected<T, tilecpp::error>` for every
fallible runtime operation, with machine-readable codes and human-readable
messages. Errors are values, not exceptions: expected failures such as bad
dimensions, strides or scales never throw and never leave partially validated
state in an ambiguous form. The asynchronous layer keeps the same values but
moves them to the sender error channel; cancellation is a separate completion
channel so "stopped" can never be mistaken for "failed" or "successful". Worker
exceptions are contained per unit and converted to errors, so a user-supplied
policy cannot terminate a pool thread. This is the course's error-handling
material applied consistently across a library boundary.

**Generic programming.** The numerical format, scaling policy, execution
policy and conversion backend are independent concepts. Statically knowable
incompatibilities are rejected by the compiler through concepts and
`requires`-clauses; runtime properties are checked once at the boundary. The
same kernel is instantiated for scalar and NEON backends and for per-row and
per-block scaling, and the Python reference is a deliberately independent
implementation rather than a translation of the C++ algorithm. Policy
parameters (block extent) are compile-time so the hot loop has no runtime
branch, and custom policies still work without modifying the kernel.

**Recent C++ and C++26.** The project compiles in C++23 mode and uses
`std::expected`, `std::span`, `std::stop_token`, `std::bit_cast`, concepts,
`constexpr` type-level policies and coroutines. The asynchronous interface uses
the C++26 sender/receiver vocabulary through NVIDIA's reference implementation:
senders, receivers, completion signatures, `bulk`, `let_value`, a sender-aware
`task` coroutine and a P2300 scheduler. Writing the same pipeline twice — once
with sender algorithms and once with `co_await` over the same stages — is a
direct demonstration of the sender/receiver model as a composition mechanism.

**Concurrency and lifetime.** Ownership is explicit: one owner per buffer,
non-owning views for algorithms, shared ownership after delivery, disjoint
writes and a join point before storage release. The concurrency tests and the
TSan configuration check the rules rather than asserting them, including
cancellation while a child is genuinely in flight.

---

## 8. Future work

The measurements point at four directions where quantization and systems concerns
meet; each has a public reference point to build against.

- **FP8 attention and KV-cache consumers (FlashMLA-style).** Production attention
  kernels already keep the KV cache in FP8/FP4. Applying
  TileCpp's numerical and scaling policies to a KV-cache quantizer, and
  dequantizing on the fly inside an attention kernel, would test per-head and
  per-block scaling and accumulation precision against a real consumer; the
  deliverable is an accuracy and decode-bandwidth comparison, not just a kernel
  micro-benchmark.
- **Runtime specialization and JIT (DeepJIT-style).** The policy choice is
  compile-time today. A runtime JIT for the numerical/layout/execution combination
  could trade setup cost for peak performance, expose the policy axis at run time 
  and keep the same public interface; the open question is where the crossover lies 
  relative to statically compiled policies.
- **Storage-side FP8 and streaming (3FS-style).** With four workers already
  memory-bandwidth-bound, the next bandwidth lever is upstream: store and stream
  FP8 tensors from a distributed file system and quantize at the
  consumer, then compare end-to-end storage-to-quantized-output bandwidth with
  storing FP32 and compressing on the node.
- **Quantized selection and sparse attention (DeepSelect-style).** Sparse-attention
  pipelines run TopK selection over logits. Feeding E4M3
  logits into a TopK kernel is an accuracy/bandwidth study where precision may
  help or hurt ranking fidelity; it also tests whether the numerical-policy
  abstraction holds for a non-elementwise consumer.

Smaller engineering follow-ups: streaming batch admission to bound peak memory by
the in-flight window; per-batch error-slot reuse; runtime CPU dispatch and an x86
SIMD backend; layout policies (column-major, tiled) behind `matrix_view`; finer
cancellation for very large units; multi-machine measurements and more
repetitions.

---

## 9. Reproducing

```sh
# Debug, warnings as errors, all 74 tests
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DTILECPP_WERROR=ON
cmake --build build
./build/tests/tilecpp_tests

# Release tests and demonstration
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DTILECPP_WERROR=ON
cmake --build build-release
./build-release/tests/tilecpp_tests
./build-release/examples/tilecpp_demo

# Sanitizers (separate build directories)
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug \
      -DTILECPP_SANITIZE=ON -DTILECPP_WERROR=ON
cmake --build build-asan && ./build-asan/tests/tilecpp_tests

cmake -S . -B build-tsan -G Ninja -DCMAKE_BUILD_TYPE=Debug \
      -DTILECPP_SANITIZE_THREAD=ON -DTILECPP_WERROR=ON
cmake --build build-tsan && ./build-tsan/tests/tilecpp_tests

# Measurement matrix (Release; takes a few minutes)
./benchmarks/run_all.sh build-release
# Or run individual benchmarks:
./build-release/benchmarks/tilecpp_bench
./build-release/benchmarks/tilecpp_async_bench
./build-release/benchmarks/tilecpp_streaming_bench
./build-release/benchmarks/tilecpp_dispatch_bench
./build-release/benchmarks/tilecpp_swiglu_bench

# Run all 85 unit tests, demo, and 5 automated negative compile-failure tests
ctest --test-dir build-release --output-on-failure

# Optional exhaustive NEON-vs-scalar encoder check over all 2^32 patterns
cmake -S . -B build-exhaustive -DCMAKE_BUILD_TYPE=Release \
      -DTILECPP_SIMD_EXHAUSTIVE=ON
cmake --build build-exhaustive -j
./build-exhaustive/tests/tilecpp_tests

# Regenerate the committed reference vectors (byte-identical)
python3 tools/generate_test_vectors.py
```

The first configure downloads the pinned stdexec archive; after that it is
cached in the build directory, and an offline build can use
`-DFETCHCONTENT_SOURCE_DIR_STDEXEC=/path/to/stdexec-fc5937a`.

---

## 10. Modern C++ Optimization Progression & Extensions (Branch `tfg`)

Starting from the Milestone 4 baseline above (re-measured on Apple M2, 4P+4E,
Apple Clang 16.0.0, Release, `-DTILECPP_WERROR=ON`), we landed a sequence of
isolated commits showing how modern C++20/23/26 features resolve every
limitation identified in §5–§7 and deliver the proposal's optional Fused SwiGLU
extension. Every commit was verified clean under Release, ASan+UBSan, and TSan,
while `benchmarks/specialized_neon.hpp` remained untouched as a fixed `1.00x`
yardstick.

### 10.1 Commit-by-Commit Cumulative Scorecard (Apple M2)

| Commit | Modern C++ Feature | Target / Metric | Baseline → After |
|---|---|---|---|
| `b307e56` | Build portability | Apple Clang 16 `<stop_token>` & `-Werror` | Build FAIL → 100% Pass |
| `2080305` | **C++23 Concepts** (`sequential_execution_policy`, `guaranteed_valid_scale_policy`) | Kernel `≤1.10x` / Async heap allocs | `7/24 MISS` → **`24/24 PASS`**; `8.25M` → `1.01M` (**8.2x fewer**) |
| `515d1c3` | **C++23 `std::mdspan`** (`layout_right` + flat `std::span<T, kExtent>`) | `per-block-32` Generic / Specialized | `1.001–1.067x` → **`0.976–0.998x`** (beats specialized!) |
| `d530665` | **C++26 P2300 Executors** (1-hop fused pipeline, pinned op array, `scheduler_execution`) | Allocs / `128x256` GB/s & p95 / `coro/send` | `516.8 → 2.8` (**185x**); `+25.8%` GB/s; `-23.2%` p95; `0.869 → 0.931x` |
| `c7ed1b4` | **C++20 `consteval` LUT & `constexpr std::bit_cast`** (1 KiB `.rodata` table) | Scalar dequantize / quantize (`2^32` verified) | `2.851 → 0.286 ns` (**10.0x faster**, beats NEON `0.370 ns`!) |
| `7437533` | **C++20/23 Coroutine `generator<T>`** + reusable K-slot streaming runner | `16x 512x4096` peak RAM / throughput | `160.1 → 10.0 MiB` (**16.0x less RAM**); `8.31 → 12.79 GB/s` (**+54%**) |
| `9777e52` | **OCP `e5m2` + 4-Way Polymorphism Benchmark** (Concepts vs `std::variant` vs `virtual`) | Extensibility & dispatch overhead | `0` kernel edits; `variant` **1.00–1.02x** vs `virtual` **1.17x (blk) / 5.45x (el)** |
| `4bcdbc7` | **Hybrid `consteval` LUT + NEON `vmulq_f32`** (`lookup_decodable_policy` concept) | Generic SIMD dequantize vs specialized NEON | **`0.210–0.251 ns` (`20.4–23.9 GB/s`) = `0.570–0.675x`** (**1.48–1.75x faster than specialized NEON!**) |
| `ce7947a` | **C++20 `for_overwrite` + `std::pmr` `tensor_pool_resource`** | `16x 512x4096` streaming (`flight=4`) | `8.19` (eager) → `13.13` (stream) → **`19.85 GB/s` (`2.42x` faster!)** |
| `c79161f` | **Fused SwiGLU + FP8 Quantization Extension** (`Shazeer 2020`, 8-wide NEON + P2300) | Unfused vs Fused (`512x4096` / `1024x4096`) | **`0.836 ms` (`22.58 GB/s`, `1.31x` faster)**, **`8–16 MiB → 0 MiB`** temp FP32 RAM |
| `2bf199e` | **Automated CTest Compile-Failure Suite** (`WILL_FAIL TRUE`) | Static concept rejection checks | **5/5 negative compile-fail targets** verified automatically by `ctest` |

### 10.2 Key Architectural Takeaways

1. **Hybrid `consteval` LUT + NEON beats hand-written SIMD bit-manipulation (`0.570x–0.675x`):** Moving the 256-entry FP8 decode table to compile time (`consteval`) and combining 1 KiB L1d lookups with 4-wide NEON `vmulq_f32` + `vst1q_f32` stores accelerated generic dequantization to **20.4–23.9 GB/s** for *both* `e4m3fn` and `e5m2` via a single `lookup_decodable_policy` concept — outrunning our untouched hand-specialized NEON baseline by **1.48x–1.75x**.
2. **Custom `std::pmr::memory_resource` unlocks multi-megabyte tensor pooling (`2.42x` faster streaming):** Standard `std::pmr::synchronized_pool_resource` caps pooled blocks near ~1 MiB, causing 8 MiB FP32 / 2 MiB FP8 tensors to hit OS `mmap`/`munmap` page faults every batch. Programming `owning_buffer<T>` against `std::pmr::memory_resource*` allowed dropping in a 50-line `tilecpp::tensor_pool_resource` with zero API changes, lifting `16x 512x4096` (`flight=4`) throughput from `8.19` → **`19.85 GB/s`** while keeping memory bounded to `O(K)`.
3. **Runtime polymorphism without an inner-loop tax (`std::variant` vs `virtual`):** Adding `tilecpp::e5m2` required zero kernel modifications and proved our `numerical_policy` concept. Hoisting `std::variant<e4m3fn, e5m2>` + `std::visit` to kernel entry delivered runtime format selection at **1.00x–1.02x** of static concepts, whereas even coarse-grained per-block `virtual` failed the `1.10x` target (`1.16–1.17x`) on fast LUT kernels (C++ forbids virtual function templates like `std::span<T, 32>`), and per-element `virtual` slowed NEON quantization by **5.45x**.
4. **Fused SwiGLU + FP8 Quantization (`Shazeer 2020`) proves 4-axis extensibility:** `tilecpp::fused_swiglu_quantize_rows` computes branchless 8-wide NEON `SiLU(gate) * up` with register-fused `max_abs_finite` directly into an L1-resident stack tile and immediately quantizes to FP8 (`e4m3fn` or `e5m2`, `per_row` or `per_block`, `sequential` / `NEON` / `scheduler_execution`). It eliminates **100% of intermediate FP32 DRAM allocations (`8–16 MiB → 0 MiB`)**, cuts DRAM traffic by **47%**, and achieves up to **22.58 GB/s** (`1.31x` faster than unfused on `512x4096 per-row`, `17.2x` faster than 1T scalar).
