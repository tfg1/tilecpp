# TileCpp design

This document records the architecture, the explicit numerical policies and the
milestone-2/3 measurements of TileCpp. It is the reference for the remaining
benchmark-harness milestone.

## 1. Scope

Milestone 1 delivered a dependency-free, scalar numerical core. Milestone 2
added:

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

Milestone 3 adds:

- NVIDIA **stdexec** pinned to one immutable commit, consumed as a header-only
  dependency and documented in `third_party/stdexec/`;
- an owning **batch** type and an asynchronous execution layer built from
  stdexec senders on a fixed-size CPU thread pool, plus a sender-aware
  coroutine **task** that composes the same stages with `co_await`;
- whole-row and whole-block scheduling granularity, a configurable limit on
  batches in flight, and the ownership, error, cancellation and
  structured-concurrency invariants that go with them;
- concurrency tests (injected delays, errors and cancellation at every stage)
  that are clean under ASan+UBSan and meaningful under TSan;
- a sequential-vs-sender-vs-coroutine comparison with throughput,
  median/p95 batch latency and allocation counts, including the proposal's
  coroutine-overhead target check.

Out of scope for this milestone: the full milestone-4 measurement matrix and
report (multi-node/size sweeps, peak memory, fused SwiGLU) and new numerical or
SIMD work.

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

 batch<ScalePolicy>        owns input/output/scales, move-only
        |                  (milestone 3)
        +--> execution_options: workers, row|block granularity, unit size,
        |                        max batches in flight
        |
 sender pipeline           schedule -> prepare -> bulk quantize -> deliver
        |                  (stdexec senders; errors -> error channel,
        |                   cancellation -> stopped channel)
        +--> stdexec::task     the same stage senders composed with co_await
        |
 thread_pool               fixed-size CPU pool (stdexec static_thread_pool)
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
- **Asynchronous execution** lives in `tilecpp::async`: a batch owns its
  storage, a stage pipeline schedules work units on a fixed-size pool, and a
  coroutine task composes the same stages. It does not change any numerical
  rule; the sequential kernel remains the reference.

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

The asynchronous layer keeps the same error values but changes the transport:
stage senders deliver `tilecpp::error` on the sender error channel, the
coroutine task turns a caught `tilecpp::error` into a failed `batch_outcome`, and
the batch runner exposes it through the same outcome. No exception leaves a
pipeline; a throwing user backend or scale policy is contained per work unit.
Cancellation is not an error: it uses the distinct stopped completion /
`batch_status::stopped` outcome and never produces a `batch_result`.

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
level. The library ships the sequential execution policies (`sequential` and,
on AArch64, `sequential_neon`). Error slots are row-local for the same reason.

The milestone-3 asynchronous layer does **not** add a thread-pool
`for_each_row` implementation. It parallelizes one level above the kernel: it
tiles a batch into work units and schedules those units on stdexec's fixed-size
`static_thread_pool`, and each unit calls the existing sequential kernel (row
granularity) or the same backend operations (block granularity). This keeps the
kernel free of threading primitives and avoids two competing nested schedulers;
`for_each_row` inside a unit stays sequential. A future execution policy that
parallelizes rows directly could implement the same contract, but it would have
to coordinate with the outer batch scheduler to avoid oversubscription.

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

## 9. Asynchronous batch layer (milestone 3)

### 9.1 Dependency and build integration

The sender/receiver vocabulary, the sender-aware coroutine task and the CPU
thread pool come from NVIDIA **stdexec**, pinned to the immutable commit
`fc5937a544db908edbde37c9aa67b8d308e6a788` (the v0.11.0 release line). The
top-level CMake project fetches the commit archive with `FetchContent` and
verifies its SHA-256 digest; `third_party/stdexec/README.md` records the pin,
the license and the offline override. stdexec's own CMake project is not
added: it downloads additional RAPIDS tooling, while TileCpp needs only its
public headers. The headers are a `SYSTEM` include directory, so TileCpp's
strict warning set applies to its own code and not to the dependency.

This is the only third-party dependency. It is a build-time dependency; the
library's compiled interfaces are header-only additions to TileCpp.

### 9.2 Types and responsibilities

```text
batch<ScalePolicy>          move-only owner of input, output and scales
  create(rows, columns)     validates layout and overflow once, up front
  input()                   mutable view, before submission only
  input() const             read-only view used by the stages
  quantized() / scales()    read-only views (diagnostics)

batch_result                immutable, shared ownership of delivered storage
  quantized()                matrix_view<const uint8_t>
  scales()                   span<const float>
  block_count()              ScalePolicy layout snapshot

batch_outcome               delivered | failed | stopped
  result / failure         exactly one is engaged, or neither for stopped

execution_options           workers, row|block granularity, unit size,
                            max_batches_in_flight, stage observer
```

A `batch` is the only owner of its three buffers. `run_batch_sequential`,
`quantize_batch_sender` and `quantize_batch_task` all take the batch **by
value** and move its storage into the operation state or coroutine frame. The
operation keeps that storage alive until its terminal completion; a delivered
`batch_result` shares the same `shared_ptr` storage and therefore outlives the
run. A failed or stopped outcome holds no result and releases the storage with
itself.

The scale layout is entirely the `ScalePolicy`'s: `batch::create` calls the
same `validate_scale_layout` helper as the synchronous kernels and allocates
`rows * ScalePolicy::block_count(columns)` scale slots. Padding is not part of
the batch layout (batches are contiguous), so every view has stride
`columns`; padded caller views remain supported by the synchronous kernels.

### 9.3 Work units and scheduling granularity

The asynchronous layer tiles a batch into work units and schedules those units
on the pool:

- **row granularity** (default): a unit is `unit_size` complete rows. The unit
  calls the unchanged `quantize_rows<e4m3fn, ScalePolicy,
  sequential_execution<Backend>>` on a sub-view of the batch
  (`unit_size x columns` input/output, the corresponding scale slice). This is
  the path that literally reuses the milestone-1/2 kernel.
- **block granularity**: a unit is `unit_size` consecutive `ScalePolicy`
  blocks, each a `(row, block)` cell. The unit computes the block scale with
  the same `conversion_backend::segment_scale` and writes the same disjoint
  bytes with `quantize_block` that the kernel's inner loop calls. Trailing
  partial blocks are ordinary units.

Both granularities satisfy the ownership rule: a unit contains complete rows or
complete scale blocks, so its output bytes, scale slots and padding are
disjoint from every other unit's. `unit_count` is computed once when the
operation state is created; the per-unit error slots are allocated then, before
any work is scheduled. `unit_size` is the only scheduling knob: a small unit
size increases parallelism and dispatch overhead; a large one amortizes task
and kernel-call overhead at the cost of coarser load balance.

### 9.4 Stage pipeline

The sender path builds one stdexec pipeline per batch:

```text
schedule(pool)
  | let_value(prepare)      validate options and ownership; observe(prepare);
  |                         cancellation before any work -> set_stopped
  | then(observe(quantize), | mark cancellation observed before the bulk join
  | bulk(stdexec::par, N, unit_fn)
  | let_value(join)         cancellation -> stopped; first unit error -> error;
  |                         otherwise -> state value
  | let_value(deliver)      observe(deliver); final cancellation check;
                            set_value(batch_result) or set_stopped
```

`stdexec::bulk` on the pool's domain is the join point: it completes only after
every work unit has finished, so `deliver` cannot run while a child still
touches the batch. The `let_value` continuations return a
`variant_sender` over value/error/stopped, which is how the pipeline has the
three distinct completion channels without exceptions.

Errors are `tilecpp::error` values on the sender's error channel. The only way
an exception can be produced inside a work unit is a throwing user-supplied
backend or scale policy; `run_unit_guarded` catches it and records it in that
unit's error slot, so it cannot escape `bulk` and terminate a worker. After the
join, the **lowest-index failing unit** is reported, which is deterministic
even though units run concurrently. A failed batch is withheld: `deliver` is
never reached on the error path.

### 9.5 Coroutine task

`quantize_batch_task` returns `stdexec::task<batch_outcome>` and `co_await`s the
same three stage senders:

```text
try {
  co_await prepare_stage;
  co_await quantize_stage;
  co_return batch_outcome::delivered(co_await deliver_stage);
} catch (const tilecpp::error& failure) {
  co_return batch_outcome::failed(failure);
}
```

The coroutine task reports validation errors as a failed value outcome because
that is how it surfaces a result to its receiver; cancellation propagates as the
task's distinct stopped completion. The coroutine frame owns the shared batch
storage; it is destroyed only after the awaited stages complete, so the same
lifetime rule holds without a separate operation-state object. Both
`quantize_batch_sender` and `quantize_batch_task` are ordinary senders: they can
be connected to the batch runner, awaited from another coroutine, or consumed by
`stdexec::sync_wait`.

### 9.6 Thread pool and batch window

`async::thread_pool` wraps `exec::static_thread_pool`: a fixed number of worker
threads (at least one) and a P2300 scheduler. The pool's bulk algorithm
distributes the batch's unit shape over the workers; TileCpp does not add a
work-stealing layer or a second scheduler. The pool object must outlive every
operation started on it.

`run_batches` is the batch runner. stdexec operation states are not movable, so
the runner constructs all of them up front (one per submitted batch) and starts
at most `max_batches_in_flight` at a time. A terminal receiver records the
outcome, its completion time and a completion counter; the runner admits the
next batch as each completion arrives and tracks the peak number in flight.
Outcomes and execution latencies are returned in submission order. Sequential
mode uses the same unit functions and stage observer but no scheduler.

Latency in the report is measured from the moment a batch's operation is
started to its terminal completion. Batches waiting for an in-flight slot are
not included in their own latency; wall time, throughput and the peak count
describe the pipeline as a whole. (The benchmark documents this definition.)

### 9.7 Ownership, error and cancellation invariants

1. **Storage ownership.** The operation state or coroutine frame holds the only
   owning reference to the batch storage from submission to completion. A
   delivered `batch_result` shares ownership afterwards. Result views are
   read-only.
2. **Immutable inputs.** Stage code observes `matrix_view<const float>` only; the
   mutable input view exists on `batch` before submission. Workers never write
   input memory.
3. **Disjoint writes.** Row units own complete rows; block units own complete
   scale blocks. Every output byte and every scale slot has exactly one writer,
   so no synchronization is needed in the kernels. This is checked by
   bit-identical comparisons with the synchronous reference under ASan and
   TSan.
4. **Asynchronous errors.** A validation failure from any stage reaches the
   terminal receiver through the sender error channel as `tilecpp::error`.
   Worker exceptions are contained per unit. A batch with any failed unit has no
   delivered result; later batches continue.
5. **Distinct stopped outcome.** Cancellation is a `std::stop_token` and is
   checked cooperatively: before scheduling, at the start of every work unit,
   and once more before delivery. A unit that observes a stop request skips its
   work; the join still waits for every unit that already started. A batch
   cancelled before delivery is reported as stopped, never as success, and has
   no result even if some units completed. If cancellation and an error are
   both observed, stopped wins, because the batch was not completed normally.
6. **Structured completion.** `bulk` joins all children before the parent
   continues. `run_batches` returns only after every started operation has
   completed; after it returns, no batch work is running on the pool.
7. **Partial internal state.** A cancelled or failed batch may have partially
   written output and scale buffers. They are reachable only through the batch
   object that the operation owned (not through any result) and are released
   with the outcome.

The optional `stage_observer` runs at the start of each stage on the executing
thread (a pool worker, or the caller in sequential mode). It exists for tests
and for the benchmark's stage instrumentation; with several batches in flight
it can be invoked concurrently, so it must be thread-safe, must not throw and
must not outlive the run. The tests use it to request cancellation
deterministically at exactly one stage, and a gated scale policy to cancel while
a child unit is genuinely in flight.

### 9.8 Limits

- Cancellation is cooperative, not preemptive: a unit already inside a long
  kernel or user policy runs to completion. This is deliberate; the join must
  wait for it before releasing storage.
- The runner starts operation states in submission order and never reorders
  them. There is no priority or work stealing across batches.
- The block-unit path calls the backend directly rather than a separate
  block-level kernel; it shares the numerical code with the kernel but not a
  function boundary. Row units use the kernel itself.
- `exec::static_thread_pool` is stdexec's implementation; the milestone does
  not claim to implement a scheduler from scratch.

## 10. Execution comparison (milestone 3)

### 10.1 Method

`benchmarks/async_bench.cpp` compares sequential execution, the sender pipeline
and the coroutine task on identical per-row E4M3FN quantization work. The same
input buffers, scaling rules and conversion backend are used in every mode
(`vectorized_sequential`: NEON on the measurement machine, the scalar reference
elsewhere), and before timing starts the benchmark verifies that the three
modes produce bit-identical quantized bytes and scales. A short CPU/pipeline
warm-up runs before the first case is recorded so frequency ramp does not bias
whichever case happens to be first.

The measurement is deterministic in its inputs and its sample structure:

- shapes: 128x256 (32K elements), 256x1024 (262K), 512x4096 (2.1M);
- rows per work unit: 1, 8 and 32;
- worker counts: 1, 2 and 4 (Apple M1, 4 performance + 4 efficiency cores);
- batches in flight: 1 and 4;
- four batches per sample, three warm-up samples, fifteen timed samples; each
  timed round runs sequential, sender and coroutine with a rotating order, so
  drift and thermal effects do not systematically favour one mode.

Throughput counts the input (4 B), output (1 B) and scale (4 B per row) moved by
one batch and divides by the measured wall time. Batch latency is measured from
operation start to terminal completion (batches waiting for an in-flight slot
are excluded from their own latency, as documented above), and the reported
median and p95 pool all batches from all timed samples. Allocation counts come
from a benchmark-local replacement of the global allocation functions, so they
include stdexec operation states, coroutine frames, pipeline nodes and the
kernel's per-call error slots, not only TileCpp buffers; batch construction and
input filling happen before the timed region and are excluded.

Machine: Apple M1 MacBook Air (8 GB, 4 performance + 4 efficiency cores),
macOS 27, Apple clang 21.0.0, Release build. As with the milestone-2
measurements, the machine is a laptop without CPU pinning or thermal control;
ratios and the shape of the curves are more meaningful than absolute numbers.

### 10.2 Results

One representative run on the machine above (Release, 2026-12-04), with
`unit_size = 8` rows and four batches in flight:

| shape    | sequential median ms | sender w=1 median ms | sender w=4 median ms | coroutine w=4 median ms | sender w=4 / sequential (throughput) | coroutine / sender (throughput) |
|----------|----------------------|----------------------|----------------------|-------------------------|--------------------------------------|----------------------------------|
| 128x256  | 0.027                | 0.062                | 0.062                | 0.060                   | 1.32                                 | 1.064                            |
| 256x1024 | 0.196                | 0.413                | 0.252                | 0.252                   | 2.85                                 | 0.979                            |
| 512x4096 | 1.540                | 3.359                | 1.281                | 1.316                   | 3.08                                 | 0.983                            |

The `sender w=1` column has four batches in flight on one worker, so its
per-batch latency includes sharing that worker; it is not the pipeline-overhead
measurement. With one batch in flight:

| shape    | sequential ms | sender ms | coroutine ms | allocations sender / coroutine |
|----------|---------------|-----------|--------------|--------------------------------|
| 128x256  | 0.027         | 0.030     | 0.030        | 21.5 / 44.5                    |
| 256x1024 | 0.196         | 0.200     | 0.201        | 37.5 / 60.5                    |
| 512x4096 | 1.540         | 1.551     | 1.549        | 69.5 / 92.5                    |

At 2.1M elements the sender pipeline is within 1% of sequential and the
coroutine within 1.5%; at 32K elements the fixed dispatch and allocation cost is
visible (about 10%). The coroutine costs **23 more allocations per batch**
than the sender pipeline in every case (one task frame plus its await
machinery), independent of the amount of numerical work.

**Coroutine-overhead target.** On the large workload with four workers and four
batches in flight the coroutine/sender throughput ratio was **0.983** at unit
size 8 and **0.954** at unit size 32. Repeat runs of the same binary produced
ratios between 0.948 and 1.064 for these cases. The proposal target (coroutine
within 10% of the equivalent sender pipeline, i.e. ratio ≥ 0.91) was met in
every run; the measured gap is a few percent, and the run-to-run spread of the
laptop is of the same order, so the honest conclusion is that coroutine
composition is within the target but not measurably cheaper than the sender
pipeline either. The coroutine's extra 23 allocations are visible in the
allocation counts but do not dominate at large task sizes.

**Where parallel execution starts to pay off.** Sender throughput at unit size 8
and four batches in flight, relative to the sequential baseline on the same
worker pool:

| shape    | 1 worker | 2 workers | 4 workers |
|----------|----------|-----------|-----------|
| 128x256  | 0.92     | 1.28      | 1.32      |
| 256x1024 | 0.99     | 1.73      | 2.77      |
| 512x4096 | 1.00     | 1.92      | 3.08      |

With a single worker the pipeline is at best break-even with sequential
(0.92–1.00x): it pays for scheduling and per-unit allocations without gaining
parallelism. Two workers already win at 32K elements (1.28x) and win clearly
from 256x1024 upward (1.73x, 1.92x); four workers reach 3.08x at 2.1M elements.
The 32K workload is the crossover region: its sequential time is only ~27 µs,
so fixed costs are comparable to the useful work.

Scaling is sublinear: from 2 to 4 workers the large workload improves only about
1.60x (12.9 → 20.7 GB/s). The single-thread NEON kernel already sustains about
6.7 GB/s on this shape, so four workers would reach ~27 GB/s if compute scaled
perfectly; the measured 20.7 GB/s indicates memory-bandwidth pressure and
scheduler/dispatch overhead. Larger work units reduce scheduling and allocation
cost without changing the numerical work:

| rows per unit | sender GB/s | coroutine GB/s | sender allocs/batch | coroutine allocs/batch |
|---------------|-------------|----------------|---------------------|------------------------|
| 1             | 20.3        | 21.5           | 517.5               | 540.5                  |
| 8             | 20.7        | 20.4           | 69.5                | 92.5                   |
| 32            | 21.4        | 20.4           | 21.5                | 44.5                   |

(512x4096, four workers, four batches in flight; one representative run, so
the throughput column is within noise of each other.) The allocation counts
show the real trade-off: unit size 1 makes one kernel call and one error-slot
allocation per row, while unit size 32 amortizes them over 32 rows. At large
shapes that overhead is hidden by the numerical work; for small batches, where
the whole payload is only 32K elements, choosing whole rows or blocks per unit
is what keeps dispatch overhead from dominating.

These are single-machine, single-run medians from a laptop without CPU pinning
or thermal control. Repeated runs under load shifted the absolute throughput
and the parallel speedup (roughly 2.0–3.1x for the largest case) but preserved
the ordering: one worker is at best break-even with sequential, two to four
workers win from 256x1024 upward (and already at 32K with four workers), and
the coroutine stays within a few percent of the sender pipeline.


## 11. Generic-vs-specialized measurement (milestone 2)

### 11.1 Specialized baseline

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

### 11.2 Method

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

### 11.3 Per-row results (the proposal's target check)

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

### 11.4 Per-block scaling cost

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

### 11.5 Where the remaining generic gap comes from

The generic path performs work the specialized baseline skips: kernel
validation (`std::expected` checks for shapes, strides, scale counts and scale
values), one heap allocation per call for the row-local error slots, span
construction and per-segment policy/backend calls. At 32K elements these fixed
costs are visible (quantize 1.042, dequantize 1.064); at 2.1M elements the
generic kernel is within 1.3% of the specialized one because the per-element
SIMD work dominates. Note that the double-precision division is present in both
implementations, so it is not a source of difference.

## 12. Testing and reference vectors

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
- the milestone-3 batch layer: `batch` layout/validation/overflow, sequential
  and asynchronous bit-identity against the whole-matrix kernel for per-row and
  per-block scaling, scalar and SIMD backends, row and block granularity, and
  result storage that outlives its run;
- concurrency semantics with deterministic synchronization: the in-flight limit
  and worker bound, cancellation at prepare/quantize/deliver (including while a
  gated child work unit is in flight), error injection in one batch while later
  batches are delivered, no result for failed/stopped batches, late results
  dropped, stage ordering, and no child work unit surviving its parent;
- a compile-time section (`static_assert`) for policy concepts, backends, and
  the public asynchronous entry points being senders.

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
`-DTILECPP_SANITIZE_THREAD=ON` (TSan). Since milestone 3 the TSan run covers
real worker threads, the batch window, shared batch storage and cancellation;
all 74 cases complete with zero TSan warnings.

## 13. Decisions and limitations

- **One pinned external dependency.** Milestones 1–2 were dependency-free;
  milestone 3 requires NVIDIA stdexec (Apache-2.0 with LLVM exceptions),
  fetched at configure time from an immutable commit archive with a SHA-256
  digest. A clean configure therefore needs network access once; an offline
  build can point `FETCHCONTENT_SOURCE_DIR_STDEXEC` at an extracted copy. No
  other third-party code is added, and the test harness and Python reference
  remain dependency-free.
- **stdexec instead of a home-grown sender/coroutine library.** The proposal
  names the C++26 sender/receiver model through NVIDIA's reference
  implementation. Using its sender algorithms, `stdexec::task` and
  `exec::static_thread_pool` keeps the novel code focused on batch ownership,
  granularity, cancellation and measurement rather than reimplementing
  P2300. The pin is recorded in `third_party/stdexec/`.
- **Asynchronous layer above the kernel, not inside it.** The thread pool
  schedules whole work units; each unit still calls the sequential kernel (or
  the same backend operations). This reuses the kernels unchanged, avoids
  nested schedulers, and keeps `for_each_row` cheap. The cost is one
  kernel-call/validation boundary per unit, which is why `unit_size` matters.
- **Cooperative cancellation only.** A cancellation request is observed before
  scheduling, between work units and before delivery. There is no
  mid-kernel interrupt: the parent waits for started units before releasing
  storage. This is the only safe ownership rule, and it keeps the kernels free
  of cancellation checks.
- **Distinct stopped outcome, not an error.** Cancellation is reported as
  `batch_status::stopped` / the sender stopped channel, never as
  `tilecpp::error`, and never as a delivered result. If cancellation and a
  unit error are both observed, stopped wins because the batch was not
  completed normally.
- **Latency definition.** The batch runner measures execution latency from
  operation start to terminal completion. Queueing behind the in-flight limit
  is reflected in wall time and throughput, not in an individual batch's
  latency. The benchmark documents this choice; it is the useful metric for
  comparing stage overheads.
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
- **Benchmark scope.** Milestone 2 measures the generic-vs-specialized kernel
  comparison; milestone 3 adds the focused sequential/sender/coroutine
  comparison (throughput, median/p95 batch latency, allocation counts) on one
  machine with per-row scaling. The full milestone-4 matrix, peak-memory
  measurement, dequantization and the design-trade-off report remain milestone
  4, as specified by the proposal.

## 14. Milestone plan

1. **Milestone 1:** scaffold; owning storage and views; scalar E4M3FN
   quantize/dequantize with per-row scales; validation; Python reference and
   tests; ASan/UBSan and TSan build configurations. *(merged)*
2. **Milestone 2:** per-block scaling policy; NEON SIMD backend;
   generic-vs-specialized performance comparison; per-block and SIMD tests and
   reference vectors. *(merged)*
3. **Milestone 3 (this revision):** pinned `stdexec`; sender/coroutine batch
   interface; fixed-size thread pool; ownership, error and cancellation tests;
   sequential/sender/coroutine comparison. *(this revision)*
4. Full benchmark matrix and measurements (throughput, median/p95 latency, peak
   memory, allocations), design-trade-off report, fused SwiGLU stretch goal.

## 15. Reproducing results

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

# Release build + both benchmarks
# (the first configure downloads the pinned stdexec archive)
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DTILECPP_WERROR=ON
cmake --build build-release
./build-release/benchmarks/tilecpp_bench
./build-release/benchmarks/tilecpp_async_bench

# Optional exhaustive NEON-vs-scalar encoder check over all 2^32 float32
cmake -S . -B build-exhaustive -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DTILECPP_SIMD_EXHAUSTIVE=ON
cmake --build build-exhaustive
./build-exhaustive/tests/tilecpp_tests

# Regenerate the committed reference vectors (byte-identical)
python3 tools/generate_test_vectors.py
```
