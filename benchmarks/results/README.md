# Committed measurement output

These files are the complete plain-text output of the milestone-4 benchmark
matrices. They are committed so the numbers in
[README.md](../README.md), [docs/report.md](../../docs/report.md) and the pull
request can be checked without re-running the benchmarks, and so run-to-run
variance is visible.

| file | benchmark | run |
|------|-----------|-----|
| `m4_kernel_matrix_run1.txt` | `tilecpp_bench` (generic vs specialized SIMD) | 1 |
| `m4_kernel_matrix_run2.txt` | `tilecpp_bench` | 2 |
| `m4_execution_matrix_run1.txt` | `tilecpp_async_bench` (sequential/sender/coroutine) | 1 |
| `m4_execution_matrix_run2.txt` | `tilecpp_async_bench` | 2 |

Run 1 is the run quoted in the report; run 2 is a repeat of the same binaries
and documents run-to-run variance. The execution matrix contains 324 case rows
(36 sequential baselines + 288 asynchronous cases) followed by summary tables.

## Provenance

| field | value |
|-------|-------|
| date | 2026-12-04 |
| machine | Apple M1 MacBook Air, 8 GB, 8 hardware threads (4 performance + 4 efficiency cores) |
| OS | macOS 27 (Darwin 27) |
| compiler | Apple clang 21.0.0 |
| build | CMake 4.5 + Ninja, `-DCMAKE_BUILD_TYPE=Release -DTILECPP_WERROR=ON` |
| stdexec | `fc5937a544db908edbde37c9aa67b8d308e6a788` |

Commands (from the repository root):

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DTILECPP_WERROR=ON
cmake --build build-release
./build-release/benchmarks/tilecpp_bench
./build-release/benchmarks/tilecpp_async_bench
```

Both benchmarks are deterministic in their inputs, shapes and sample counts;
only timing depends on the machine. The second run was executed immediately
after the first, with no other load intentionally introduced.

## What changed between the runs

- Sequential baselines: 6.11/6.12, 6.70/6.69 and 6.82/6.81 GB/s for the three
  shapes at unit size 8 (very stable).
- Large shape, four workers, four in flight: sender 24.23/24.22 GB/s,
  coroutine 23.91/23.58 GB/s, sender p95 latency 2.020/1.959 ms.
- Medium shape, eight workers: sender 20.38/19.51 GB/s.
- Kernel matrix: absolute per-element medians changed by less than 1% and
  every generic/specialized ratio by at most 0.008.

Per-sample p10–p90 spread exceeded 30% in 45 of 324 execution rows in run 1 and
42 of 324 in run 2, concentrated in cases where one sample lasts only a few
hundred microseconds; ratios and trends are the portable result, not absolute
throughput on this laptop. The full discussion is in
[docs/report.md](../../docs/report.md).
