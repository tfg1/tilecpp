#pragma once

/// \file
/// Fused SwiGLU activation + FP8 quantization kernel (proposal extension,
/// Shazeer 2020, arXiv:2002.05202).
///
/// Computes `SwiGLU(gate, up) = SiLU(gate) * up = (gate / (1 + exp(-gate))) * up`
/// and immediately computes tile scales and quantizes directly into FP8 without
/// allocating or writing an intermediate FP32 activation matrix to DRAM.
///
/// Extensibility proof: reuses all four TileCpp policy axes unchanged:
///  - `NumericalPolicy`: works with `e4m3fn`, `e5m2`, or any custom policy;
///  - `ScalePolicy`: works with `per_row_scale` and `per_block_scale<Extent>`;
///  - `ExecutionPolicy`: works with `sequential`, `vectorized_sequential`, and
///    `scheduler_execution` (multi-threaded P2300 parallelism);
///  - `LayoutPolicy`: works with contiguous `std::layout_right` and padded
///    `std::layout_stride` `matrix_view` / `std::mdspan` inputs.

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "tilecpp/error.hpp"
#include "tilecpp/execution/backend.hpp"
#include "tilecpp/execution/sequential.hpp"
#include "tilecpp/matrix_view.hpp"
#include "tilecpp/quantization/quantize.hpp"
#include "tilecpp/quantization/scale_policy.hpp"

namespace tilecpp {

/// Scalar SwiGLU element activation: `SiLU(gate) * up` in IEEE float32.
///
/// For `gate < 0`, rewriting `gate / (1 + exp(-gate))` as
/// `(gate * exp(gate)) / (1 + exp(gate))` avoids `exp(-gate)` overflowing to
/// `+Inf` on large negative inputs while remaining exact for finite inputs.
[[nodiscard]] inline float swiglu_element(float gate, float up) noexcept {
  float silu = 0.0F;
  if (gate >= 0.0F) {
    silu = gate / (1.0F + std::exp(-gate));
  } else {
    const float e = std::exp(gate);
    silu = (gate * e) / (1.0F + e);
  }
  return silu * up;
}

#if defined(__aarch64__)
namespace detail::neon {

/// 4-wide NEON approximation of `exp(x)` for `x <= 0` (used for `exp(-|g|)`),
/// accurate to ~1-2 ULP across `[-87.3, 0]` via Cody-Waite range reduction and
/// degree-5 Horner polynomial.
[[nodiscard]] inline float32x4_t exp_nonpos_4(float32x4_t x) noexcept {
  const float32x4_t min_x = vdupq_n_f32(-87.33654475F);
  const float32x4_t xc = vmaxq_f32(x, min_x);
  const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634F);
  const float32x4_t ln2_hi = vdupq_n_f32(0.693359375F);
  const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4F);

  const float32x4_t n_f = vrndnq_f32(vmulq_f32(xc, inv_ln2));
  const int32x4_t n_i = vcvtq_s32_f32(n_f);
  // r = xc - n * ln(2) in [-ln(2)/2, ln(2)/2]
  float32x4_t r = vfmsq_f32(xc, n_f, ln2_hi);
  r = vfmsq_f32(r, n_f, ln2_lo);

  // Minimax / Taylor degree-5 polynomial for exp(r)
  float32x4_t p = vdupq_n_f32(1.38888889e-3F);  // ~1/720
  p = vfmaq_f32(vdupq_n_f32(8.33333333e-3F), p, r);  // 1/120
  p = vfmaq_f32(vdupq_n_f32(4.16666667e-2F), p, r);  // 1/24
  p = vfmaq_f32(vdupq_n_f32(1.66666667e-1F), p, r);  // 1/6
  p = vfmaq_f32(vdupq_n_f32(0.5F), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0F), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0F), p, r);

  // Multiply by 2^n via IEEE-754 exponent shift; flush underflow <= -126 to 0
  const int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(n_i, vdupq_n_s32(127)), 23);
  const float32x4_t pow2n = vreinterpretq_f32_s32(exp_bits);
  const uint32x4_t underflow = vcltq_f32(x, min_x);
  return vbslq_f32(underflow, vdupq_n_f32(0.0F), vmulq_f32(p, pow2n));
}

/// Computes `dst[i] = SiLU(gate[i]) * up[i]` 4-wide using branchless
/// `e = exp(-|g|)` AND simultaneously reduces `max_abs_finite(dst)` in the
/// same NEON registers — eliminating the separate scale-reduction scan pass!
[[nodiscard]] inline float swiglu_tile_and_max_abs(const float* gate,
                                                   const float* up, float* dst,
                                                   std::size_t count) noexcept {
  const float32x4_t zero = vdupq_n_f32(0.0F);
  const float32x4_t one = vdupq_n_f32(1.0F);
  const float32x4_t largest = vdupq_n_f32(std::numeric_limits<float>::max());
  float32x4_t maxima0 = zero;
  float32x4_t maxima1 = zero;

  std::size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const float32x4_t g0 = vld1q_f32(gate + i);
    const float32x4_t g1 = vld1q_f32(gate + i + 4);
    const float32x4_t u0 = vld1q_f32(up + i);
    const float32x4_t u1 = vld1q_f32(up + i + 4);

    const float32x4_t e0 = exp_nonpos_4(vnegq_f32(vabsq_f32(g0)));
    const float32x4_t e1 = exp_nonpos_4(vnegq_f32(vabsq_f32(g1)));

    const float32x4_t num0 =
        vbslq_f32(vcgeq_f32(g0, zero), g0, vmulq_f32(g0, e0));
    const float32x4_t num1 =
        vbslq_f32(vcgeq_f32(g1, zero), g1, vmulq_f32(g1, e1));

    const float32x4_t out0 =
        vmulq_f32(vdivq_f32(num0, vaddq_f32(one, e0)), u0);
    const float32x4_t out1 =
        vmulq_f32(vdivq_f32(num1, vaddq_f32(one, e1)), u1);

    vst1q_f32(dst + i, out0);
    vst1q_f32(dst + i + 4, out1);

    const float32x4_t mag0 = vabsq_f32(out0);
    const float32x4_t mag1 = vabsq_f32(out1);
    maxima0 =
        vmaxq_f32(maxima0, vbslq_f32(vcleq_f32(mag0, largest), mag0, zero));
    maxima1 =
        vmaxq_f32(maxima1, vbslq_f32(vcleq_f32(mag1, largest), mag1, zero));
  }
  for (; i + 4 <= count; i += 4) {
    const float32x4_t g = vld1q_f32(gate + i);
    const float32x4_t u = vld1q_f32(up + i);
    const float32x4_t e = exp_nonpos_4(vnegq_f32(vabsq_f32(g)));
    const float32x4_t num = vbslq_f32(vcgeq_f32(g, zero), g, vmulq_f32(g, e));
    const float32x4_t out = vmulq_f32(vdivq_f32(num, vaddq_f32(one, e)), u);
    vst1q_f32(dst + i, out);
    const float32x4_t mag = vabsq_f32(out);
    maxima0 = vmaxq_f32(maxima0, vbslq_f32(vcleq_f32(mag, largest), mag, zero));
  }
  float max_val = vmaxvq_f32(vmaxq_f32(maxima0, maxima1));
  for (; i < count; ++i) {
    const float v = swiglu_element(gate[i], up[i]);
    dst[i] = v;
    const float mag = std::fabs(v);
    if (std::isfinite(mag) && mag > max_val) {
      max_val = mag;
    }
  }
  return max_val;
}

inline void swiglu_tile(const float* gate, const float* up, float* dst,
                        std::size_t count) noexcept {
  (void)swiglu_tile_and_max_abs(gate, up, dst, count);
}

}  // namespace detail::neon
#endif

/// Computes `SwiGLU(gate, up)` over a contiguous segment using NEON when
/// `Backend` is `neon_backend` on AArch64, and scalar `swiglu_element`
/// otherwise.  Returns `max_abs_finite(dst)` fused in-register.
template <class Backend>
[[nodiscard]] inline float swiglu_segment_with_max_abs(
    const float* gate, const float* up, float* dst,
    std::size_t count) noexcept {
#if defined(__aarch64__)
  if constexpr (!std::same_as<Backend, scalar_backend>) {
    return detail::neon::swiglu_tile_and_max_abs(gate, up, dst, count);
  }
#endif
  float max_val = 0.0F;
  for (std::size_t i = 0; i < count; ++i) {
    const float v = swiglu_element(gate[i], up[i]);
    dst[i] = v;
    const float mag = std::fabs(v);
    if (std::isfinite(mag) && mag > max_val) {
      max_val = mag;
    }
  }
  return max_val;
}

template <class Backend>
inline void swiglu_segment(const float* gate, const float* up, float* dst,
                           std::size_t count) noexcept {
  (void)swiglu_segment_with_max_abs<Backend>(gate, up, dst, count);
}

namespace detail {

template <class NumericalPolicy, class ScalePolicy, class ExecutionPolicy,
          class GateLayout, class UpLayout, class OutLayout>
[[nodiscard]] inline result<void> fused_swiglu_quantize_impl(
    matrix_view<const float, GateLayout> gate,
    matrix_view<const float, UpLayout> up,
    matrix_view<typename NumericalPolicy::storage_type, OutLayout> quantized,
    std::span<float> scales, const ExecutionPolicy& policy) {
  if (gate.rows() != up.rows() || gate.columns() != up.columns()) {
    return std::unexpected(
        error{error_code::invalid_dimensions,
              "fused_swiglu_quantize_rows: gate shape (" +
                  std::to_string(gate.rows()) + "x" +
                  std::to_string(gate.columns()) + ") does not match up shape (" +
                  std::to_string(up.rows()) + "x" +
                  std::to_string(up.columns()) + ")"});
  }
  if (gate.rows() != quantized.rows() || gate.columns() != quantized.columns()) {
    return std::unexpected(error{
        error_code::invalid_dimensions,
        "fused_swiglu_quantize_rows: input shape (" +
            std::to_string(gate.rows()) + "x" + std::to_string(gate.columns()) +
            ") does not match quantized output shape (" +
            std::to_string(quantized.rows()) + "x" +
            std::to_string(quantized.columns()) + ")"});
  }

  auto expected_scales = validate_scale_layout<ScalePolicy>(
      gate.rows(), gate.columns(), "fused_swiglu_quantize_rows");
  if (!expected_scales) {
    return std::unexpected(std::move(expected_scales.error()));
  }
  if (scales.size() < *expected_scales) {
    return std::unexpected(
        error{error_code::insufficient_storage,
              "fused_swiglu_quantize_rows: scales span has " +
                  std::to_string(scales.size()) + " entries, need at least " +
                  std::to_string(*expected_scales)});
  }
  if (gate.empty()) {
    return {};
  }

  using Backend = typename ExecutionPolicy::backend;
  const std::size_t rows = gate.rows();
  const std::size_t cols = gate.columns();
  const std::size_t blocks_per_row = ScalePolicy::block_count(cols);
  const std::size_t block_extent = ScalePolicy::block_extent(cols);

  constexpr bool kStaticBlock = static_block_scale_policy<ScalePolicy>;
  constexpr bool kGuaranteedValid =
      guaranteed_valid_scale_policy<ScalePolicy, NumericalPolicy>;
  constexpr bool kSequential = sequential_execution_policy<ExecutionPolicy>;

  auto process_row = [&](std::size_t row,
                         std::optional<error>* row_err) -> void {
    const auto g_row = gate.row(row);
    const auto u_row = up.row(row);
    const auto q_row = quantized.row(row);
    float* const row_scales = scales.data() + row * blocks_per_row;

    // Static compile-time block extent (e.g. per_block_scale<P, 32/128/512>):
    // keep the intermediate SwiGLU tile strictly on the stack in L1 cache —
    // zero heap allocation and zero DRAM writes for intermediate FP32 values!
    if constexpr (kStaticBlock) {
      constexpr std::size_t kExtent = ScalePolicy::extent;
      alignas(16) std::array<float, kExtent> tile{};
      std::size_t col = 0;
      std::size_t block = 0;
      for (; col + kExtent <= cols; col += kExtent, ++block) {
        const float* const gp = g_row.data() + col;
        const float* const up_p = u_row.data() + col;
        const float max_abs =
            swiglu_segment_with_max_abs<Backend>(gp, up_p, tile.data(), kExtent);
        const std::span<const float, kExtent> tile_span(tile.data(), kExtent);
        const std::span<typename NumericalPolicy::storage_type, kExtent>
            out_span(q_row.data() + col, kExtent);
        float sc = 1.0F;
        if constexpr (max_abs_scale_policy<ScalePolicy>) {
          sc = detail::scale_from_max_abs<NumericalPolicy>(max_abs);
        } else {
          sc = Backend::template segment_scale<NumericalPolicy, ScalePolicy,
                                               kExtent>(tile_span);
        }
        if constexpr (!kGuaranteedValid) {
          if (!std::isfinite(sc) || sc <= 0.0F) {
            if (row_err) {
              *row_err =
                  make_invalid_scale_error(sc, "fused_swiglu_quantize_rows");
            }
            return;
          }
        }
        row_scales[block] = sc;
        Backend::template quantize_block<NumericalPolicy, kExtent>(
            tile_span, out_span, sc);
      }
      if (col < cols) {
        const std::size_t rem = cols - col;
        const float max_abs = swiglu_segment_with_max_abs<Backend>(
            g_row.data() + col, u_row.data() + col, tile.data(), rem);
        const std::span<const float> tile_span(tile.data(), rem);
        const std::span<typename NumericalPolicy::storage_type> out_span(
            q_row.data() + col, rem);
        float sc = 1.0F;
        if constexpr (max_abs_scale_policy<ScalePolicy>) {
          sc = detail::scale_from_max_abs<NumericalPolicy>(max_abs);
        } else {
          sc = Backend::template segment_scale<NumericalPolicy, ScalePolicy>(
              tile_span);
        }
        if constexpr (!kGuaranteedValid) {
          if (!std::isfinite(sc) || sc <= 0.0F) {
            if (row_err) {
              *row_err =
                  make_invalid_scale_error(sc, "fused_swiglu_quantize_rows");
            }
            return;
          }
        }
        row_scales[block] = sc;
        Backend::template quantize_block<NumericalPolicy>(tile_span, out_span,
                                                          sc);
      }
      return;
    }

    // Dynamic extent (e.g. per_row_scale): use a small stack buffer for rows
    // up to 4096 floats (16 KiB, fits in L1d cache), falling back to a single
    // vector only for extra-wide rows.
    constexpr std::size_t kStackMax = 4096;
    alignas(16) std::array<float, kStackMax> stack_buf{};
    std::vector<float> heap_buf;
    float* buf = stack_buf.data();
    if (block_extent > kStackMax) {
      heap_buf.resize(block_extent);
      buf = heap_buf.data();
    }

    for (std::size_t block = 0; block < blocks_per_row; ++block) {
      const std::size_t col = block * block_extent;
      const std::size_t count = std::min(block_extent, cols - col);
      const float* const gp = g_row.data() + col;
      const float* const up_p = u_row.data() + col;
      const float max_abs =
          swiglu_segment_with_max_abs<Backend>(gp, up_p, buf, count);
      const std::span<const float> tile_span(buf, count);
      const std::span<typename NumericalPolicy::storage_type> out_span(
          q_row.data() + col, count);
      float sc = 1.0F;
      if constexpr (max_abs_scale_policy<ScalePolicy>) {
        sc = detail::scale_from_max_abs<NumericalPolicy>(max_abs);
      } else {
        sc = Backend::template segment_scale<NumericalPolicy, ScalePolicy>(
            tile_span);
      }
      if constexpr (!kGuaranteedValid) {
        if (!std::isfinite(sc) || sc <= 0.0F) {
          if (row_err) {
            *row_err =
                make_invalid_scale_error(sc, "fused_swiglu_quantize_rows");
          }
          return;
        }
      }
      row_scales[block] = sc;
      Backend::template quantize_block<NumericalPolicy>(tile_span, out_span,
                                                        sc);
    }
  };

  if constexpr (kGuaranteedValid) {
    policy.for_each_row(rows, [&](std::size_t row) { process_row(row, nullptr); });
    return {};
  } else if constexpr (kSequential) {
    std::optional<error> first_err{};
    for (std::size_t row = 0; row < rows; ++row) {
      process_row(row, &first_err);
      if (first_err.has_value()) {
        return std::unexpected(std::move(*first_err));
      }
    }
    return {};
  } else {
    std::vector<std::optional<error>> errors(rows);
    policy.for_each_row(
        rows, [&](std::size_t row) { process_row(row, &errors[row]); });
    for (auto& err : errors) {
      if (err.has_value()) {
        return std::unexpected(std::move(*err));
      }
    }
    return {};
  }
}

}  // namespace detail

/// Fuses `SwiGLU(gate, up) = SiLU(gate) * up` directly with tiled FP8
/// quantization, avoiding any intermediate FP32 activation buffer in DRAM.
template <numerical_policy NumericalPolicy,
          scale_policy<NumericalPolicy> ScalePolicy =
              per_row_scale<NumericalPolicy>,
          execution_policy ExecutionPolicy = sequential,
          class GateLayout = std::layout_stride,
          class UpLayout = std::layout_stride,
          class OutLayout = std::layout_stride>
  requires conversion_backend<typename ExecutionPolicy::backend, NumericalPolicy,
                              ScalePolicy>
[[nodiscard]] result<void> fused_swiglu_quantize_rows(
    matrix_view<const float, GateLayout> gate,
    matrix_view<const float, UpLayout> up,
    matrix_view<typename NumericalPolicy::storage_type, OutLayout> quantized,
    std::span<float> scales, ExecutionPolicy policy = {}) {
  return detail::fused_swiglu_quantize_impl<NumericalPolicy, ScalePolicy,
                                            ExecutionPolicy>(
      gate, up, quantized, scales, policy);
}

}  // namespace tilecpp
