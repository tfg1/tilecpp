# TileCpp design

This document records the architecture, the explicit numerical policies and the
milestone-2 measurements of TileCpp. It is the reference for the coroutine and
benchmark-harness milestones that follow.

## 1. Scope

Milestone 1 delivered a dependency-free, scalar numerical core. Milestone 2
adds:

- the per-block scaling policy, alongside the per-row policy, with configurable
  (compile-time) block extent and trailing partial blocks;
- a NEON (AArch64 Advanced SIMD) conversion backend for E4M3FN encoding,
  decoding, `quantize_rows` and `dequantize_rows`, bit-identical to the scalar
  reference and selected through the execution-policy axis;
- a deterministic micro-benchmark comparing the generic SIMD kernel with a
  directly specialized SIMD implementation, including the proposal's target
  check (generic within 1.10x of specialized);
- generated per-block reference vectors, SIMD differential tests and the
  documentation of the alignment decision.

Out of scope for this milestone: the `stdexec`/coroutine batch interface, thread
pool, cancellation and ownership work (milestone 3); the full benchmark matrix
(worker counts, sender vs coroutine, p95 latency, allocations) and report
(milestone 4); fused SwiGLU.

## 2. Layers

```text
 owning_buffer<T>          owns contiguous memory, no arithmetic
        |
 matrix_view<T>            non-owning row-major view (rows, columns, stride)
        |
 quantize_rows /           validation, row/block tiling, scale storage
 dequantize_rows
        |            |                |
 numerical policy   scaling policy   execution policy
 (e4m3fn)           (per_row_scale,  (sequential; names a conversion
                     per_block_scale) backend: scalar or NEON)
```

- **Numerical computation** lives behind a numerical-policy type: storage type,
  metadata and `encode(float) -> storage` / `decode(storage) -> float`.
- **Memory layout** lives in `matrix_view`: a pointer, a logical shape and a row
  stride. Views know nothing about numerical formats or execution.
- **Execution** lives in an execution-policy type. It schedules rows
  (`for_each_row`) and names a conversion backend through `backend`; the
  backend performs the per-segment arithmetic. The kernel contains no threading
  primitives and no architecture-specific code.
- **Scaling** lives in a scaling-policy type. The kernel tiles a row into
  `block_count` segments of at most `block_extent` elements, calls `segment
  scale` per segment and stores the scales row-major.

These axes are independent template parameters. A mismatch detectable from
types (wrong output element type, policy missing a required operation, execution
policy without a usable backend) fails to compile through concepts. Runtime
properties (shape, stride, storage, scale values) are checked with
`std::expected`.

## 3. Ownership and views

`owning_buffer<T>` is the only owner. It allocates `count` value-initialized
elements and exposes `data()`, `size()` and spans. It is movable, not copyable.

`matrix_view<T>` is a handle to caller-owned storage. It is constructed only
through the validating factory:

```cpp
auto view = matrix_view<const float>::create(storage, rows, columns, stride);
```

Validation happens once, at view creation:

- `stride >= columns` (otherwise `invalid_stride`);
- the required number of elements is `(rows - 1) * stride + columns` for a
  non-empty shape and `0` for an empty shape, with overflow detection
  (`invalid_dimensions`);
- the supplied storage is large enough (`insufficient_storage`).

A view exposes `row(r)` as a span of exactly `columns` elements. Algorithms
therefore cannot accidentally read or write padding, and the last row does not
need trailing padding storage. Empty views (`rows == 0` or `columns == 0`) are
valid and need no storage.

`T` may be const: `matrix_view<const float>` and
`matrix_view<const std::uint8_t>` are read-only views. Conversion from a
mutable view to a const view is implicit; the reverse is rejected.

Layout is contiguous, possibly padded, row-major. Adding a layout policy later
(column-major, tiled) means changing the view parameterization, not the numeric
kernels.

## 4. FP8 E4M3FN numerical policy

### 4.1 Encoding

| field    | bits | meaning                          |
|----------|------|----------------------------------|
| sign     | 1    | `0` non-negative, `1` negative   |
| exponent | 4    | bias 7                           |
| mantissa | 3    | implicit leading 1 for normals   |

- Normal encodings (`exp` in `1..15`, except the NaN pattern):
  `value = (1 + mantissa/8) * 2^(exp - 7)`.
- Subnormal encodings (`exp == 0`): `value = (mantissa/8) * 2^-6 =
  mantissa * 2^-9`.
- `0x7F` (`exp = 15`, `mantissa = 7`) is NaN; `0xFF` is the negative NaN
  encoding. There are no infinities.
- `0x7E` is `+448`, the largest finite magnitude. `0x08` is the smallest
  normal value, `2^-6`; `0x01` is the smallest subnormal, `2^-9`.

This is the OCP FP8 / ONNX `E4M3FN` variant. The `FN` suffix (finite, NaN-only)
is important: other E4M3 variants differ in bias, NaN encoding or saturation
range. The choice is recorded here because milestone 1 needed one concrete
variant.

### 4.2 Encoding rules

`e4m3fn::encode(float)` is total and follows this specification:

1. NaN and `±Inf` encode to the canonical NaN `0x7F`. Non-finite inputs have
   no finite representation, and a single canonical NaN keeps bit patterns
   deterministic.
2. `±0` preserve their sign: `0x00` and `0x80`.
3. Finite magnitudes above `448` saturate to `±448` (`0x7E`/`0xFE`). This is
   saturating conversion, not overflow to NaN.
4. Everything else uses **round-to-nearest, ties-to-even** on the exact value
   of the input `float`. The implementation splits the magnitude into its
   binary exponent and a three-bit mantissa. A tie rounds the E4M3 encoding to
   the even one. For example, the midpoint between `1.0` (`0x38`) and `1.125`
   (`0x39`) rounds to `1.0`; the midpoint between `1.125` (`0x39`) and `1.25`
   (`0x3A`) rounds to `1.25`.
5. Values below the normal range are rounded on the `2^-9` subnormal grid.
   Values below half the smallest subnormal round to signed zero.

`decode` is exact by construction: normal values are computed with `ldexp` and
exact three-bit mantissas, and subnormals are `mantissa * 2^-9`. Decoding
`0x7F`/`0xFF` yields a quiet NaN.

Quantization divides by the scale before calling `encode`. The division is
performed in double precision and rounded once to float before E4M3 rounding;
that explicit single-precision rounding point is mirrored by the Python
reference so the committed vectors are bit-reproducible. Dequantization
multiplies the decoded float by the scale, also rounded once to float.

## 5. Scaling policies

The kernel tiles each row into blocks:

```text
scales[row * block_count(columns) + block] = ScalePolicy::segment_scale(segment)
```

- `block_count(columns)` is the number of scales per row.
- `block_extent(columns)` is the maximum segment length; segments are
  `[0, extent)`, `[extent, 2*extent)`, ... with the last one truncated.
- For non-empty rows the policy must satisfy
  `block_count == ceil(columns / extent)`; the kernel validates this and
  rejects inconsistent policies with `unsupported_input`.
- A segment scale must be finite and strictly positive. The kernel validates
  this and returns `invalid_scale` otherwise.

### 5.1 Shared segment rule

Both built-in policies use the same rule for one segment:

```text
max_abs = max |x| over finite values in the segment (padding excluded)
scale   = max_abs / 448, or 1 if max_abs == 0
```

Consequences:

- Padding elements never influence a scale.
- NaN/Inf elements are encoded as NaN but do not influence the scale.
- Segments with no finite non-zero value (all zeros or all non-finite) use
  scale `1`, so zeros encode to signed zero.
- If `max_abs / 448` underflows to `0` (only possible for denormal-sized
  segments), the policy uses the smallest positive float instead of dividing by
  zero.
- Dequantization requires finite, strictly positive scales for the same
  reason.

`per_row_scale` applies the rule to the whole logical row
(`block_count == 1`, `block_extent == columns`).

### 5.2 Per-block policy

`per_block_scale<NumericalPolicy, BlockExtent>` applies the rule per segment
with a compile-time extent (default `128`). It is a drop-in scaling policy: the
kernels are generic over the policy and there is no separate block kernel.

- `block_count(columns) = 0` for empty rows and
  `1 + (columns - 1) / BlockExtent` otherwise, computed without overflow.
- A trailing partial block is a normal segment: it contains the remaining
  columns and its scale covers exactly those columns.
- Scales are stored row-major:
  `scales[row * block_count(columns) + block]`.
- `BlockExtent == 0` is rejected at compile time by `static_assert`.
- The extent is a policy template parameter rather than a runtime value: the
  kernel treats scale layout as part of the policy's static contract, which
  keeps the hot loop free of extra branching. Tests instantiate extents 1–1000.

Example (2 rows, 5 columns, extent 2): `block_count == 3`, scales are stored as
`[r0b0 r0b1 r0b2 r1b0 r1b1 r1b2]`, segments `(0,1)`, `(2,3)`, `(4)`.

### 5.3 Backend-visible reduction

The built-in policies advertise `uses_max_abs_reduction`. A conversion backend
may replace the scalar maximum with a vectorized reduction and use the same
`detail::scale_from_max_abs` formula; the NEON backend does this. Custom
scaling policies always run their own `compute`, so a custom rule is never
silently replaced.

## 6. Runtime error model

Fallible operations return `std::expected<T, tilecpp::error>`. `error` carries
an `error_code` and a message:

| code                   | meaning                                                        |
|------------------------|----------------------------------------------------------------|
| `invalid_dimensions`   | shape mismatch, scale-count mismatch, or size overflow         |
| `invalid_stride`       | stride smaller than the logical column count                   |
| `insufficient_storage` | storage shorter than `(rows-1)*stride + columns`               |
| `invalid_scale`        | a scale is not finite and strictly positive                    |
| `unsupported_input`    | a policy/layout combination this build cannot support          |

Validation order in the kernels: matching logical shapes, scaling-policy
consistency and scale-count overflow, exact scale-buffer size, then the empty
fast path. Scale values are validated while rows execute. A late failure can
leave partially written output; the returned error distinguishes that from a
successful result. Built-in quantization policies cannot produce invalid
scales, but dequantization of caller-supplied scales can fail mid-way. Row-local
error slots make the reporting data-race free for a concurrent execution
policy.

Compile-time contracts:

- `numerical_policy`: storage type, `encode`, `decode`, `max_finite`, `name`;
- `scale_policy`: `compute`, `block_count`, `block_extent`, `name`, plus a
  numerical policy providing `max_finite`;
- `execution_policy`: `for_each_row`, plus a `backend` type;
- `conversion_backend`: `segment_scale`, `quantize_block`, `dequantize_block`;
- `matrix_view` parameter types enforce const-correctness (a mutable view
  converts to a read-only view, not vice versa).

Statically knowable incompatibilities (e.g. passing a `float` output view to an
E4M3 kernel, or an execution policy without a usable backend) are rejected by
the compiler rather than deferred to runtime.

## 7. Execution policies and conversion backends

An execution policy implements:

```cpp
template <class Function>
void for_each_row(std::size_t rows, Function&& function) const;
```

The contract is: invoke `function(row)` exactly once for every row index and
return only after all invocations complete. Rows own disjoint output bytes,
scale slots and padding, so executing rows concurrently is safe at the kernel
level. This milestone ships the sequential execution policies (`sequential`
and, on AArch64, `sequential_neon`); the thread-pool policy planned for
milestone 3 implements the same contract and can be parameterized by the same
backends. Error slots are row-local for the same reason.

An execution policy also names a conversion backend:

```cpp
struct some_execution_policy {
  using backend = some_backend;   // where the segment arithmetic happens
  template <class Function>
  void for_each_row(std::size_t rows, Function&& function) const;
};
```

The backend contract is small:

```text
segment_scale<NumericalPolicy, ScalePolicy>(segment) -> float
quantize_block<NumericalPolicy>(source, destination, scale)
dequantize_block<NumericalPolicy>(source, destination, scale)
```

`scalar_backend` is the reference implementation and is available on every
architecture. `sequential` is `sequential_execution<scalar_backend>`. On
AArch64, `sequential_neon` is `sequential_execution<neon_backend>`; the alias
`vectorized_sequential` selects it on AArch64 and falls back to `sequential`
elsewhere, and `native_simd_available` exposes the choice as a constant.
Selecting SIMD is therefore a type change on the existing execution-policy
axis; `quantize_rows` and `dequantize_rows` are unchanged.

There is no runtime CPU dispatch in this milestone: the backend is chosen at
compile time, which keeps the kernel free of indirect calls and makes the
differential tests exact. A runtime-dispatch build can be added later without
changing the kernel or the backend contract.

## 8. NEON SIMD backend

The NEON code is compiled only under `#if defined(__aarch64__)` (Apple silicon
and other AArch64 targets) and uses `<arm_neon.h>` directly, with no external
dependency or vendored SIMD library. On other architectures the file
contributes nothing and the scalar backend remains the only implementation (and
the correctness reference).

### 8.1 Quantization

For each 8-float group the backend:

1. divides in float64 (`vcvt_f64_f32`, `vdivq_f64`, `vcvt_f32_f64`), exactly
   reproducing the scalar `float32(float64(value) / float64(scale))` rounding
   point;
2. encodes four lanes at a time. For magnitudes at or above the smallest normal
   E4M3FN magnitude (`2^-6`), it rounds the float32 mantissa to three bits with
   a round-to-nearest-even integer increment; a carry propagates through the
   exponent field exactly like the scalar `mantissa == 8` carry, and codes
   above `0x7E` are clamped, matching saturating conversion. For smaller
   magnitudes it rounds `magnitude * 2^9` to the nearest integer with
   `vcvtnq_s32_f32` (ties-to-even), which is the scalar 2^-9-grid rule
   including `-0`/`+0`;
3. maps NaN and `±Inf` lanes to the canonical `0x7F` and re-applies the sign
   bit of finite lanes.

The bit manipulation is equivalent to the scalar `frexp`/`ldexp` algorithm for
every float32 input: dropping 20 mantissa bits with the
`(1<<19) - 1 + lowest_kept_bit` increment is round-to-nearest-even, and the
float32 exponent field maps to the E4M3FN field by `exp - 120`. The scalar
reference exhaustively covers all representable values and rounding midpoints
in the test vectors; the SIMD path is additionally checked in two ways:

- a differential test compares NEON and scalar encoding on mixed finite,
  subnormal, saturating, NaN and infinity inputs across all shapes, strides and
  block extents used by the kernels;
- an opt-in exhaustive test (`-DTILECPP_SIMD_EXHAUSTIVE=ON`) compares the NEON
  and scalar encoders for **all 2^32 float32 bit patterns**. It passes with zero
  mismatches (about 18 s on the development machine, Release build).

Groups of fewer than eight elements — every segment tail — fall back to scalar
`e4m3fn::encode`, so no over-read or over-write occurs.

### 8.2 Dequantization

Bytes are widened to 32-bit lanes. Normal codes become exact float32 values by
constructing the float bits `((E4M3 exponent + 120) << 23) | (mantissa << 20)`;
subnormals become `mantissa * 2^-9` (exact); both NaN patterns become the
positive quiet NaN used by the scalar decoder. The scale multiply is a single
float32 multiply: the exact product of two float32 values fits in float64 (at
most 48 significand bits), so `float32(float64(decoded) * float64(scale))` and
the float32 multiply perform the same single nearest-even rounding. This was
checked against the scalar path for all 256 byte patterns and a range of scales
including denormals and the largest finite float. Tails and the same
NaN/signed-zero behavior as the scalar path are preserved.

### 8.3 Vectorized scale reduction

For built-in max-abs policies the NEON backend computes the segment maximum
with `vmaxq_f32` after replacing non-finite lanes by zero, then applies the
shared `max_abs / 448` formula. The reduction is exact (maximum is
order-independent and masked NaNs/infinities are ignored), so the resulting
scale bits match the scalar policy. Custom scale policies bypass this path and
call their own `compute`. This matters for performance: with a scalar max
reduction the generic path would be dominated by the scale pass, especially for
per-block extents.

### 8.4 Alignment

**Decision: use the unaligned-load path; no aligned owning-buffer option in this
milestone.** Rows are views into caller storage with arbitrary (possibly odd)
strides, and blocks start at arbitrary column offsets, so alignment cannot be
guaranteed without copying. The backend therefore uses `vld1q_f32`/`vld1_u8`
and `vst1_*` and never assumes 16-byte alignment. The micro-benchmark measures
the consequence directly: for a 256x1024 row-major matrix, generic SIMD
quantization costs 0.729 ns/element with a 0-byte-misaligned input pointer and
0.734, 0.742 and 0.745 ns/element for 4-, 8- and 12-byte misalignment — a
worst-case ratio of **1.021** against a run-to-run spread of about 2%, i.e. no
material penalty on this AArch64 core (a later run measured 1.012). An aligned
allocator would add API surface and copying without a performance benefit; it is
recorded here as a deliberate non-goal.

## 9. Generic-vs-specialized measurement (milestone 2)

### 9.1 Specialized baseline

`benchmarks/specialized_neon.hpp` contains a hand-specialized NEON
implementation used only as a benchmark baseline. It is explicitly not part of
the public API. It hard-codes per-row scaling, contiguous unpadded rows,
fixed 32-column processing chunks (four unrolled 8-column groups), minimal
validation and no error-slot allocation or policy dispatch. It reproduces the
library's documented rounding points exactly (float64 division and scale,
round-to-nearest-even E4M3FN encoding, float32 dequantization multiply), so the
comparison isolates the cost of the generic structure rather than a numerical
rule relaxation. Before timing, the benchmark verifies bit-identical quantized
bytes, scales and dequantized floats between the specialized and generic SIMD
paths for every shape.

### 9.2 Method

`benchmarks/bench.cpp` is deterministic: fixed seeds, shapes and run counts. Per
case it runs 5 warm-up calls, then 11 timed samples; each sample repeats the
kernel enough times to reach roughly 30 ms, and the reported value is the
median per-element cost. Implementations in a case are sampled round-robin
across the 11 rounds (with a rotating start) so a transient slow period or
thermal drift affects all of them similarly instead of biasing whichever ran
last. `spread%` is the p10–p90 range as a percentage of the median. Throughput
counts the bytes read and written by one kernel call (input, output and
scales) divided by the median time. A compiler barrier
(`std::atomic_signal_fence`) around each call prevents dead-store elimination
from removing measured work.

Shapes: 128x256 (32K elements), 256x1024 (262K), 512x4096 (2.1M). Policies:
per-row and per-block with extents 32, 128 and 512. The per-row policy is the
one the specialized baseline implements, so it carries the target check;
per-block rows show the scaling-policy cost. Scalar backend rows are the
reference baseline for scale.

Machine: Apple M1 MacBook Air (8 GB, 4 performance + 4 efficiency cores),
macOS 27, Apple clang 21.0.0, Release build. Timings are single-run medians on a
laptop without CPU pinning or thermal control; ratios are more meaningful than
absolute numbers, and the benchmark should be rerun on the target machine.

### 9.3 Per-row results (the proposal's target check)

Median per-element cost in ns (lower is better) and effective throughput:

| shape       | op | scalar (ns, GB/s) | generic SIMD (ns, GB/s) | specialized SIMD (ns, GB/s) |
|-------------|----|-------------------|--------------------------|------------------------------|
| 128x256     | q  | 10.915, 0.46      | 0.788, 6.37              | 0.756, 6.63                  |
| 128x256     | d  | 4.508, 1.11       | 0.427, 11.74             | 0.401, 12.50                 |
| 256x1024    | q  | 10.710, 0.47      | 0.726, 6.89              | 0.709, 7.06                  |
| 256x1024    | d  | 4.356, 1.15       | 0.399, 12.54             | 0.391, 12.81                 |
| 512x4096    | q  | 10.696, 0.47      | 0.712, 7.02              | 0.703, 7.11                  |
| 512x4096    | d  | 4.357, 1.15       | 0.393, 12.73             | 0.391, 12.80                 |

Generic/specialized execution-time ratios (proposal target: **≤ 1.10**):

| shape    | quantize | dequantize |
|----------|----------|------------|
| 128x256  | 1.042    | 1.064      |
| 256x1024 | 1.024    | 1.022      |
| 512x4096 | 1.013    | 1.006      |

All six cases meet the target; repeated runs produced per-row ratios between
1.004 and 1.072, also within the target. The scalar reference is about 15x
slower than the generic SIMD kernel for quantization and about 11x slower for
dequantization, confirming that the vectorized conversion dominates the generic
machinery.

### 9.4 Per-block scaling cost

Generic SIMD, same 512x4096 shape, quantize/dequantize ns per element:

| policy         | quantize | dequantize |
|----------------|----------|------------|
| per-row        | 0.712    | 0.393      |
| per-block-512  | 0.737    | 0.402      |
| per-block-128  | 0.819    | 0.421      |
| per-block-32   | 1.118    | 0.502      |

Smaller blocks pay more per element: the fixed cost of computing and validating
one scale (vectorized max + double division) is amortized over fewer elements.
At extent 32 the scale pass adds about 57% to quantization; at extent 128 it is
about 15%, and at 512 it is within 4% of per-row. This is the expected trade-off
of finer-grained scaling and is why the default extent is 128.

### 9.5 Where the remaining generic gap comes from

The generic path performs work the specialized baseline skips: kernel
validation (`std::expected` checks for shapes, strides, scale counts and scale
values), one heap allocation per call for the row-local error slots, span
construction and per-segment policy/backend calls. At 32K elements these fixed
costs are visible (quantize 1.042, dequantize 1.064); at 2.1M elements the
generic kernel is within 1.3% of the specialized one because the per-element
SIMD work dominates. Note that the double-precision division is present in both
implementations, so it is not a source of difference.

## 10. Testing and reference vectors

The C++ suite is dependency-free (`tests/test_harness.hpp`). It covers:

- decoding of all 256 FP8 bit patterns and encoding around every rounding
  boundary (all neighbours of every midpoint), underflow, subnormals,
  saturation, signed zero, NaN/Inf and seeded random values;
- empty inputs, padded input/output strides, padding preservation,
  invalid shapes, strides, storage sizes, scale counts and scale values;
- per-row and per-block scale behavior, zero and all-non-finite blocks, denormal
  scales, trailing partial blocks and custom invalid scale policies;
- NEON-vs-scalar bit-exactness for encoding, decoding, quantize/dequantize
  across shapes, block extents, padded strides, unaligned base offsets, empty
  rows and tail blocks, plus the vectorized scale reduction;
- direct comparison of the NEON conversions with the committed Python reference
  vectors and an opt-in exhaustive all-float32 encoder test;
- a compile-time section (`static_assert`) for policy concepts and backends.

The Python reference (`tools/tilecpp_reference.py`, standard library only) is
deliberately independent of the C++ algorithm: encoding decisions are made with
exact rational arithmetic (`fractions.Fraction`) over all finite E4M3FN
magnitudes, with exact tie handling. It mirrors the documented single-precision
rounding points (scale division and normalization) so the vectors can be
compared bit-exactly. It implements both scaling policies.
`tools/generate_test_vectors.py` deterministically writes:

- `tests/data/fp8_decode.tsv`: all 256 decodings;
- `tests/data/fp8_encode.tsv`: every representable value, every rounding
  midpoint and its float32 neighbours, special values and seeded random values;
- `tests/data/quantize.tsv`: per-row matrices with padded strides, huge
  padding values, zero rows, special values, denormal scales and saturation
  cases, with expected scales, quantized bytes and dequantized bits;
- `tests/data/quantize_block.tsv`: per-block cases at several extents
  (including trailing partial blocks, padded strides, special values and
  all-zero blocks), with row-major scale vectors.

Regeneration is byte-identical; the milestone-1 files are unchanged by the
milestone-2 generator.

The suite is also built and run with
`-DTILECPP_SANITIZE=ON` (ASan + UBSan, `-fno-sanitize-recover=undefined`) and
`-DTILECPP_SANITIZE_THREAD=ON` (TSan; meaningful once concurrency lands).

## 11. Decisions and limitations

- **No external dependencies.** The project uses the C++23 standard library
  and, on AArch64, the platform `<arm_neon.h>`; no vendored SIMD library and no
  network access. Test vectors are plain text rather than JSON to keep the test
  harness dependency-free.
- **Custom matrix view instead of `std::mdspan`.** The type carries the exact
  validation and error reporting the project needs, has no layout-policy
  parameter yet, and keeps ownership versus views explicit. It can be replaced
  by an `mdspan` alias once layout policies become a milestone requirement.
- **Compile-time backend selection.** `sequential` and `sequential_neon` are
  distinct execution policies; there is no runtime CPU dispatch yet. This is
  sufficient for the project's single development architecture; a dispatch
  layer is future work, not a kernel change.
- **Unaligned SIMD accesses.** No aligned owning buffer is added; the measured
  cost is about 0.6% (section 8.4). The trade-off is recorded so later layout
  work does not silently assume alignment.
- **NEON only.** The SIMD backend targets AArch64 Advanced SIMD. On other
  architectures the scalar backend is the correctness reference and the only
  implementation; no x86 backend is planned in this milestone plan.
- **Per-block extent is compile-time.** `per_block_scale` is parameterized by
  the extent; it is not a runtime option. This keeps scale layout in the type
  system and the kernel loop branch-free. Tests instantiate several extents.
- **Float32 only.** Inputs and dequantized outputs are `float`. FP16/BF16
  inputs are later work.
- **NaN payloads are not specified.** Both backends produce a quiet NaN for
  NaN inputs/encodings; tests compare NaN lanes as NaN rather than by payload.
- **Partial output on late scale failure.** Validation that requires computing
  scales happens row by row; a failing custom policy may leave earlier rows
  written. The returned error is authoritative. Built-in policies cannot fail.
- **Benchmark scope.** Milestone 2 measures only the generic-vs-specialized
  kernel comparison on one machine, with per-row scaling for the specialized
  baseline. Worker counts, sender/coroutine pipelines, p95 latency, memory and
  allocation counts remain milestone 4, as specified by the proposal.

## 12. Milestone plan

1. **Milestone 1:** scaffold; owning storage and views; scalar E4M3FN
   quantize/dequantize with per-row scales; validation; Python reference and
   tests; ASan/UBSan and TSan build configurations. *(merged)*
2. **Milestone 2 (this revision):** per-block scaling policy; NEON SIMD
   backend; generic-vs-specialized performance comparison; per-block and SIMD
   tests and reference vectors. *(this revision)*
3. `stdexec` sender/coroutine batch interface, thread-pool execution policy,
   cancellation and ownership tests; sequential/sender/coroutine comparison.
4. Benchmark harness and measurements (throughput, median/p95 latency, peak
   memory, allocations), design-trade-off report, fused SwiGLU stretch goal.

## 13. Reproducing milestone-2 results

```sh
# Debug build with warnings-as-errors (scalar + NEON + per-block tests)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DTILECPP_WERROR=ON
cmake --build build
./build/tests/tilecpp_tests

cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug \
      -DTILECPP_SANITIZE=ON -DTILECPP_WERROR=ON
cmake --build build-asan
./build-asan/tests/tilecpp_tests

cmake -S . -B build-tsan -G Ninja -DCMAKE_BUILD_TYPE=Debug \
      -DTILECPP_SANITIZE_THREAD=ON -DTILECPP_WERROR=ON
cmake --build build-tsan
./build-tsan/tests/tilecpp_tests

# Release build + generic-vs-specialized micro-benchmark
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DTILECPP_WERROR=ON
cmake --build build-release
./build-release/benchmarks/tilecpp_bench

# Optional exhaustive NEON-vs-scalar encoder check over all 2^32 float32
cmake -S . -B build-exhaustive -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DTILECPP_SIMD_EXHAUSTIVE=ON
cmake --build build-exhaustive
./build-exhaustive/tests/tilecpp_tests

# Regenerate the committed reference vectors (byte-identical)
python3 tools/generate_test_vectors.py
```
