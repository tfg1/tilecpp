#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "test_harness.hpp"
#include "tilecpp/tilecpp.hpp"

namespace {

using tilecpp::contiguous_matrix_view;
using tilecpp::e4m3fn;
using tilecpp::e5m2;
using tilecpp::error_code;
using tilecpp::matrix_view;
using tilecpp::owning_buffer;
using tilecpp::per_block_scale;
using tilecpp::per_row_scale;
using tilecpp::sequential;

template <class Policy, class ScalePolicy, class ExecPolicy>
void check_fused_matches_unfused(std::size_t rows, std::size_t cols,
                                 ExecPolicy exec = {}) {
  std::mt19937_64 rng(42ULL + rows * 17ULL + cols);
  owning_buffer<float> gate(rows * cols);
  owning_buffer<float> up(rows * cols);
  for (std::size_t i = 0; i < rows * cols; ++i) {
    gate[i] = static_cast<float>(static_cast<int>(rng() % 2001U) - 1000) / 100.0F;
    up[i] = static_cast<float>(static_cast<int>(rng() % 2001U) - 1000) / 250.0F;
  }
  // Include large negative gate value to exercise exp(-gate) overflow guard.
  if (rows * cols > 0) {
    gate[0] = -120.0F;
    up[0] = 3.5F;
  }

  owning_buffer<float> hidden(rows * cols);
  using Backend = typename ExecPolicy::backend;
  for (std::size_t r = 0; r < rows; ++r) {
    tilecpp::swiglu_segment<Backend>(gate.data() + r * cols,
                                     up.data() + r * cols,
                                     hidden.data() + r * cols, cols);
  }
  // Verify NEON SwiGLU stays within 1e-5 relative error of scalar std::exp
  for (std::size_t i = 0; i < rows * cols; ++i) {
    const float ref = tilecpp::swiglu_element(gate[i], up[i]);
    const float diff = std::fabs(hidden[i] - ref);
    CHECK(diff <= 1e-5F * std::fmax(1.0F, std::fabs(ref)));
  }

  const std::size_t scale_count = rows * ScalePolicy::block_count(cols);
  owning_buffer<std::uint8_t> q_ref(rows * cols);
  owning_buffer<float> s_ref(scale_count);
  owning_buffer<std::uint8_t> q_fused(rows * cols);
  owning_buffer<float> s_fused(scale_count);

  const auto g_v =
      *contiguous_matrix_view<const float>::create(gate.span(), rows, cols);
  const auto u_v =
      *contiguous_matrix_view<const float>::create(up.span(), rows, cols);
  const auto h_v =
      *contiguous_matrix_view<const float>::create(hidden.span(), rows, cols);
  const auto qr_v =
      *contiguous_matrix_view<std::uint8_t>::create(q_ref.span(), rows, cols);
  const auto qf_v =
      *contiguous_matrix_view<std::uint8_t>::create(q_fused.span(), rows, cols);

  const auto r_ref =
      tilecpp::quantize_rows<Policy, ScalePolicy, sequential>(h_v, qr_v,
                                                              s_ref.span());
  CHECK(r_ref.has_value());

  const auto r_fused =
      tilecpp::fused_swiglu_quantize_rows<Policy, ScalePolicy, ExecPolicy>(
          g_v, u_v, qf_v, s_fused.span(), exec);
  CHECK(r_fused.has_value());

  for (std::size_t i = 0; i < scale_count; ++i) {
    CHECK(std::bit_cast<std::uint32_t>(s_ref[i]) ==
          std::bit_cast<std::uint32_t>(s_fused[i]));
  }
  for (std::size_t i = 0; i < rows * cols; ++i) {
    CHECK(q_ref[i] == q_fused[i]);
  }
}

TILECPP_TEST(fused_swiglu_e4m3_per_row_and_per_block) {
  check_fused_matches_unfused<e4m3fn, per_row_scale<e4m3fn>, sequential>(8, 70);
  check_fused_matches_unfused<e4m3fn, per_row_scale<e4m3fn>,
                              tilecpp::vectorized_sequential>(8, 70);
  check_fused_matches_unfused<e4m3fn, per_block_scale<e4m3fn, 32>, sequential>(
      8, 77);  // exercises full + partial trailing block
  check_fused_matches_unfused<e4m3fn, per_block_scale<e4m3fn, 32>,
                              tilecpp::vectorized_sequential>(8, 77);
}

TILECPP_TEST(fused_swiglu_e5m2_and_parallel_scheduler) {
  check_fused_matches_unfused<e5m2, per_block_scale<e5m2, 32>, sequential>(
      6, 96);
  check_fused_matches_unfused<e5m2, per_block_scale<e5m2, 32>,
                              tilecpp::vectorized_sequential>(6, 96);

  tilecpp::async::thread_pool pool(4);
  const tilecpp::scheduler_execution sched_exec{pool.scheduler(), 2};
  check_fused_matches_unfused<e4m3fn, per_block_scale<e4m3fn, 32>>(
      16, 128, sched_exec);
}

TILECPP_TEST(fused_swiglu_padded_strides_and_error_paths) {
  constexpr std::size_t rows = 3;
  constexpr std::size_t cols = 40;
  constexpr std::size_t stride = 48;
  owning_buffer<float> gate(rows * stride);
  owning_buffer<float> up(rows * stride);
  owning_buffer<std::uint8_t> out(rows * stride);
  for (std::size_t i = 0; i < rows * stride; ++i) {
    gate[i] = 1.5F;
    up[i] = -2.0F;
    out[i] = 0xAAU;  // sentinel in padding columns
  }
  owning_buffer<float> scales(rows * 2);

  const auto g_v = *matrix_view<const float>::create(gate.span(), rows, cols,
                                                     stride);
  const auto u_v =
      *matrix_view<const float>::create(up.span(), rows, cols, stride);
  const auto o_v =
      *matrix_view<std::uint8_t>::create(out.span(), rows, cols, stride);

  const auto ok =
      tilecpp::fused_swiglu_quantize_rows<e4m3fn, per_block_scale<e4m3fn, 32>,
                                          tilecpp::vectorized_sequential>(
          g_v, u_v, o_v, scales.span());
  CHECK(ok.has_value());
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = cols; c < stride; ++c) {
      CHECK(out[r * stride + c] == 0xAAU);
    }
  }

  // Shape mismatch rejected
  const auto bad_u =
      *matrix_view<const float>::create(up.span(), rows - 1, cols, stride);
  const auto mismatch =
      tilecpp::fused_swiglu_quantize_rows<e4m3fn, per_block_scale<e4m3fn, 32>>(
          g_v, bad_u, o_v, scales.span());
  CHECK(!mismatch.has_value());
  CHECK(mismatch.error().code == error_code::invalid_dimensions);

  // Insufficient scale storage rejected
  const auto short_sc =
      tilecpp::fused_swiglu_quantize_rows<e4m3fn, per_block_scale<e4m3fn, 32>>(
          g_v, u_v, o_v, scales.span().subspan(0, 1));
  CHECK(!short_sc.has_value());
  CHECK(short_sc.error().code == error_code::insufficient_storage);

  // Empty shape succeeds
  const auto e_in = *contiguous_matrix_view<const float>::create({}, 0, 0);
  const auto e_out = *contiguous_matrix_view<std::uint8_t>::create({}, 0, 0);
  const auto empty_ok =
      tilecpp::fused_swiglu_quantize_rows<e4m3fn, per_row_scale<e4m3fn>>(
          e_in, e_in, e_out, {});
  CHECK(empty_ok.has_value());
}

}  // namespace
