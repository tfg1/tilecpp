#!/usr/bin/env bash
# Reproducible runner for all 5 TileCpp Release benchmark suites.
set -euo pipefail

BUILD_DIR="${1:-build-release}"
OUT_DIR="${2:-${BUILD_DIR}/bench_outputs}"
mkdir -p "${OUT_DIR}"

echo "=== TileCpp Full Benchmark Suite ==="
echo "Date:      $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "OS/Arch:   $(uname -s) $(uname -m)"
if command -v sysctl >/dev/null 2>&1; then
  echo "CPU:       $(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
fi
echo "Build dir: ${BUILD_DIR}"
echo "Output:    ${OUT_DIR}"
echo ""

for bin in tilecpp_bench tilecpp_async_bench tilecpp_streaming_bench tilecpp_dispatch_bench tilecpp_swiglu_bench; do
  exe="${BUILD_DIR}/benchmarks/${bin}"
  if [[ ! -x "${exe}" ]]; then
    echo "Missing ${exe} — build Release first: cmake -S . -B ${BUILD_DIR} -DCMAKE_BUILD_TYPE=Release && cmake --build ${BUILD_DIR} -j" >&2
    exit 1
  fi
  echo "--- Running ${bin} ---"
  "${exe}" | tee "${OUT_DIR}/${bin}.txt"
  echo ""
done

echo "All 5 benchmark suites saved under ${OUT_DIR}/"
