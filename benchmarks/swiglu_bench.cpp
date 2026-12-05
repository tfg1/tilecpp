/// TileCpp Fused SwiGLU + FP8 Quantization benchmark (proposal extension,
/// Shazeer 2020, arXiv:2002.05202).
///
/// Compares:
///  1. Unfused baseline: allocate/write FP32 `hidden = SiLU(gate) * up` to
///     DRAM, then call `tilecpp::quantize_rows(hidden, quantized, scales)`;
///  2. Fused kernel: `tilecpp::fused_swiglu_quantize_rows(gate, up, quantized,
///     scales)` — computes SwiGLU + scale + FP8 encode inside an L1-resident
///     stack tile with 0 bytes of intermediate FP32 DRAM allocation and 47%
///     less DRAM traffic (18 MiB vs 34 MiB on 512x4096).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "tilecpp/tilecpp.hpp"

namespace {

using tilecpp::contiguous_matrix_view;
using tilecpp::e4m3fn;
using tilecpp::owning_buffer;
using tilecpp::per_block_scale;
using tilecpp::per_row_scale;

[[nodiscard]] double now_ns() {
  return std::chrono::duration<double, std::nano>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

template <class ScalePolicy, class ExecPolicy>
void bench_case(const char* label, std::size_t rows, std::size_t cols,
                ExecPolicy exec) {
  const std::size_t elements = rows * cols;
  const std::size_t scale_count = rows * ScalePolicy::block_count(cols);

  std::mt19937_64 rng(20261205ULL + rows + cols);
  owning_buffer<float> gate(elements);
  owning_buffer<float> up(elements);
  for (std::size_t i = 0; i < elements; ++i) {
    gate[i] = static_cast<float>(static_cast<int>(rng() % 8001U) - 4000) / 1000.0F;
    up[i] = static_cast<float>(static_cast<int>(rng() % 8001U) - 4000) / 1000.0F;
  }

  owning_buffer<std::uint8_t> q_unfused(elements);
  owning_buffer<float> s_unfused(scale_count);
  owning_buffer<std::uint8_t> q_fused(elements);
  owning_buffer<float> s_fused(scale_count);

  const auto g_v =
      *contiguous_matrix_view<const float>::create(gate.span(), rows, cols);
  const auto u_v =
      *contiguous_matrix_view<const float>::create(up.span(), rows, cols);
  const auto qu_v =
      *contiguous_matrix_view<std::uint8_t>::create(q_unfused.span(), rows, cols);
  const auto qf_v =
      *contiguous_matrix_view<std::uint8_t>::create(q_fused.span(), rows, cols);

  auto run_unfused = [&]() {
    using Backend = typename ExecPolicy::backend;
    auto hidden = owning_buffer<float>::for_overwrite(elements);
    exec.for_each_row(rows, [&](std::size_t r) {
      tilecpp::swiglu_segment<Backend>(gate.data() + r * cols,
                                       up.data() + r * cols,
                                       hidden.data() + r * cols, cols);
    });
    const auto h_v =
        *contiguous_matrix_view<const float>::create(hidden.span(), rows, cols);
    if (!tilecpp::quantize_rows<e4m3fn, ScalePolicy, ExecPolicy>(
            h_v, qu_v, s_unfused.span(), exec)) {
      std::exit(EXIT_FAILURE);
    }
  };

  auto run_fused = [&]() {
    if (!tilecpp::fused_swiglu_quantize_rows<e4m3fn, ScalePolicy, ExecPolicy>(
            g_v, u_v, qf_v, s_fused.span(), exec)) {
      std::exit(EXIT_FAILURE);
    }
  };

  // Verify bit-exact equivalence before timing
  run_unfused();
  run_fused();
  for (std::size_t i = 0; i < elements; ++i) {
    if (q_unfused[i] != q_fused[i]) {
      std::fprintf(stderr, "SwiGLU mismatch at %zu!\n", i);
      std::exit(EXIT_FAILURE);
    }
  }

  for (int w = 0; w < 3; ++w) {
    run_unfused();
    run_fused();
  }

  constexpr int kSamples = 11;
  std::vector<double> t_unfused, t_fused;
  for (int r = 0; r < kSamples; ++r) {
    const double t0 = now_ns();
    run_unfused();
    std::atomic_signal_fence(std::memory_order_seq_cst);
    const double t1 = now_ns();
    run_fused();
    std::atomic_signal_fence(std::memory_order_seq_cst);
    const double t2 = now_ns();
    t_unfused.push_back((t1 - t0) / 1.0e6);
    t_fused.push_back((t2 - t1) / 1.0e6);
  }
  std::sort(t_unfused.begin(), t_unfused.end());
  std::sort(t_fused.begin(), t_fused.end());
  const double med_u = t_unfused[kSamples / 2];
  const double med_f = t_fused[kSamples / 2];
  const double inter_mib =
      static_cast<double>(elements * sizeof(float)) / (1024.0 * 1024.0);
  // Logical bytes moved by fused kernel: read gate (4B) + read up (4B) + write FP8 (1B) = 9B/elem
  const double eff_gbps =
      (static_cast<double>(elements) * 9.0) / (med_f * 1.0e6);
  std::printf("%-30s %9.3f ms %9.3f ms %8.2fx %8.1f→0 MiB %8.2f GB/s\n", label,
              med_u, med_f, med_u / med_f, inter_mib, eff_gbps);
}

}  // namespace

int main() {
  using neon_exec = tilecpp::vectorized_sequential;

  tilecpp::async::thread_pool pool4(4);
  tilecpp::async::thread_pool pool8(8);
  const tilecpp::scheduler_execution par4{pool4.scheduler(), 8};
  const tilecpp::scheduler_execution par8{pool8.scheduler(), 8};

  std::printf(
      "TileCpp Fused SwiGLU + FP8 Quantize Benchmark (bit-exact vs unfused)\n");
  std::printf("%-30s %12s %12s %9s %14s %13s\n", "workload", "unfused",
              "fused", "speedup", "temp FP32 RAM", "fused eff GB/s");

  bench_case<per_block_scale<e4m3fn, 32>>("512x4096 blk-32 (1T NEON)", 512,
                                          4096, neon_exec{});
  bench_case<per_block_scale<e4m3fn, 32>>("512x4096 blk-32 (4T P2300)", 512,
                                          4096, par4);
  bench_case<per_block_scale<e4m3fn, 32>>("512x4096 blk-32 (8T P2300)", 512,
                                          4096, par8);
  bench_case<per_row_scale<e4m3fn>>("512x4096 per-row (4T P2300)", 512, 4096,
                                    par4);
  bench_case<per_block_scale<e4m3fn, 32>>("1024x4096 blk-32 (4T P2300)", 1024,
                                          4096, par4);
  bench_case<per_block_scale<e4m3fn, 32>>("1024x4096 blk-32 (8T P2300)", 1024,
                                          4096, par8);
  return 0;
}
