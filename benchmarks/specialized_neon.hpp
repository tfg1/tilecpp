#pragma once

/// \file
/// Directly specialized NEON quantizer used only as a benchmark baseline.
///
/// This file is NOT part of the TileCpp public API.  It exists to answer the
/// proposal's first measurement question: how much does the generic,
/// policy-parameterized SIMD kernel cost compared with a hand-specialized
/// implementation?  To keep the comparison about code structure rather than
/// numerical rules, this implementation reproduces the library's documented
/// rounding points exactly (float64 division/scale, round-to-nearest-even
/// E4M3FN encoding, float32 dequantization multiply) but hard-codes:
///  - per-row and per-block scaling (one scale per row, or one per
///    compile-time block extent);
///  - contiguous, unpadded rows (fixed 32-column chunks, 8-column groups,
///    scalar tail);
///  - minimal validation (no runtime error paths, no error-slot allocation);
///  - the E4M3FN numerical policy (no policy dispatch).
///
/// The benchmark checks its outputs bit-for-bit against the generic SIMD path
/// before timing, so both implementations perform the same numerical work.

#if defined(__aarch64__)

#include <arm_neon.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "tilecpp/fp8/e4m3.hpp"

namespace tilecpp_bench::specialized {

namespace {

constexpr std::uint32_t magnitude_mask = 0x7FFFFFFFU;
constexpr std::uint32_t max_finite_code = 0x7EU;
constexpr std::uint32_t nan_code = 0x7FU;
constexpr std::uint32_t quiet_nan_bits = 0x7FC00000U;
constexpr float normal_threshold = 0.015625F;  // 2^-6
constexpr float subnormal_scale = 512.0F;      // 2^9
constexpr float subnormal_unit = 0.001953125F; // 2^-9

[[nodiscard]] inline float32x4_t normalize_4(float32x4_t value,
                                             float64x2_t scale) noexcept {
  const float64x2_t low =
      vdivq_f64(vcvt_f64_f32(vget_low_f32(value)), scale);
  const float64x2_t high =
      vdivq_f64(vcvt_f64_f32(vget_high_f32(value)), scale);
  return vcombine_f32(vcvt_f32_f64(low), vcvt_f32_f64(high));
}

[[nodiscard]] inline uint32x4_t encode_4(float32x4_t value) noexcept {
  const uint32x4_t bits = vreinterpretq_u32_f32(value);
  const uint32x4_t magnitude_bits =
      vandq_u32(bits, vdupq_n_u32(magnitude_mask));
  const float32x4_t magnitude = vreinterpretq_f32_u32(magnitude_bits);

  const uint32x4_t normal_lane =
      vcgeq_f32(magnitude, vdupq_n_f32(normal_threshold));
  const uint32x4_t special_lane =
      vorrq_u32(vmvnq_u32(vceqq_f32(value, value)),
                vceqq_f32(magnitude,
                          vdupq_n_f32(std::numeric_limits<float>::infinity())));

  const uint32x4_t subnormal_code = vreinterpretq_u32_s32(
      vcvtnq_s32_f32(vmulq_n_f32(magnitude, subnormal_scale)));
  const uint32x4_t rounded_bits = vaddq_u32(
      magnitude_bits,
      vaddq_u32(vdupq_n_u32(0x7FFFFU),
                vandq_u32(vshrq_n_u32(magnitude_bits, 20), vdupq_n_u32(1U))));
  const uint32x4_t exponent = vsubq_u32(
      vandq_u32(vshrq_n_u32(rounded_bits, 23), vdupq_n_u32(0xFFU)),
      vdupq_n_u32(120U));
  const uint32x4_t mantissa =
      vandq_u32(vshrq_n_u32(rounded_bits, 20), vdupq_n_u32(7U));
  const uint32x4_t normal_code = vminq_u32(
      vaddq_u32(vshlq_n_u32(exponent, 3), mantissa),
      vdupq_n_u32(max_finite_code));

  uint32x4_t code = vbslq_u32(normal_lane, normal_code, subnormal_code);
  code = vorrq_u32(
      code, vandq_u32(vshrq_n_u32(bits, 24), vdupq_n_u32(0x80U)));
  return vbslq_u32(special_lane, vdupq_n_u32(nan_code), code);
}

[[nodiscard]] inline float32x4_t decode_4(uint32x4_t code) noexcept {
  const uint32x4_t exponent =
      vandq_u32(vshrq_n_u32(code, 3), vdupq_n_u32(0x0FU));
  const uint32x4_t mantissa = vandq_u32(code, vdupq_n_u32(0x07U));
  const uint32x4_t sign =
      vshlq_n_u32(vandq_u32(code, vdupq_n_u32(0x80U)), 24);
  const uint32x4_t nan_lane = vceqq_u32(
      vandq_u32(code, vdupq_n_u32(0x7FU)), vdupq_n_u32(nan_code));

  const uint32x4_t normal_bits = vorrq_u32(
      vaddq_u32(
          vshlq_n_u32(vaddq_u32(exponent, vdupq_n_u32(120U)), 23),
          vshlq_n_u32(mantissa, 20)),
      sign);
  const uint32x4_t subnormal_bits = vorrq_u32(
      vreinterpretq_u32_f32(
          vmulq_n_f32(vcvtq_f32_u32(mantissa), subnormal_unit)),
      sign);

  uint32x4_t bits = vbslq_u32(
      vceqq_u32(exponent, vdupq_n_u32(0U)), subnormal_bits, normal_bits);
  bits = vbslq_u32(nan_lane, vdupq_n_u32(quiet_nan_bits), bits);
  return vreinterpretq_f32_u32(bits);
}

inline void encode_8(const float* source, std::uint8_t* destination,
                     float64x2_t scale) noexcept {
  const uint32x4_t low =
      encode_4(normalize_4(vld1q_f32(source), scale));
  const uint32x4_t high =
      encode_4(normalize_4(vld1q_f32(source + 4), scale));
  const uint16x8_t packed =
      vcombine_u16(vmovn_u32(low), vmovn_u32(high));
  vst1_u8(destination, vmovn_u16(packed));
}

inline void dequantize_8(const std::uint8_t* source, float* destination,
                         float32x4_t scale) noexcept {
  const uint16x8_t widened = vmovl_u8(vld1_u8(source));
  vst1q_f32(destination, vmulq_f32(
                             decode_4(vmovl_u16(vget_low_u16(widened))), scale));
  vst1q_f32(destination + 4,
            vmulq_f32(decode_4(vmovl_u16(vget_high_u16(widened))), scale));
}

[[nodiscard]] inline float row_max_abs(const float* values,
                                       std::size_t count) noexcept {
  const float32x4_t largest =
      vdupq_n_f32(std::numeric_limits<float>::max());
  const float32x4_t zero = vdupq_n_f32(0.0F);
  float32x4_t maxima0 = zero;
  float32x4_t maxima1 = zero;
  std::size_t index = 0;
  for (; index + 8 <= count; index += 8) {
    const float32x4_t magnitudes0 = vabsq_f32(vld1q_f32(values + index));
    const float32x4_t magnitudes1 = vabsq_f32(vld1q_f32(values + index + 4));
    maxima0 = vmaxq_f32(maxima0,
                        vbslq_f32(vcleq_f32(magnitudes0, largest),
                                  magnitudes0, zero));
    maxima1 = vmaxq_f32(maxima1,
                        vbslq_f32(vcleq_f32(magnitudes1, largest),
                                  magnitudes1, zero));
  }
  float tail_max = 0.0F;
  for (; index < count; ++index) {
    const float magnitude = std::fabs(values[index]);
    if (std::isfinite(magnitude) && magnitude > tail_max) {
      tail_max = magnitude;
    }
  }
  return std::fmax(vmaxvq_f32(vmaxq_f32(maxima0, maxima1)), tail_max);
}

[[nodiscard]] inline float scale_from_max_abs(float max_abs) noexcept {
  if (max_abs == 0.0F) {
    return 1.0F;
  }
  const float scale = static_cast<float>(
      static_cast<double>(max_abs) / static_cast<double>(448.0F));
  return scale == 0.0F ? std::numeric_limits<float>::denorm_min() : scale;
}

/// Encodes one contiguous segment with the specialized kernel's fixed
/// 32-column chunks and scalar tail.
inline void encode_range(const float* source, std::uint8_t* destination,
                         std::size_t count, float scale) noexcept {
  const float64x2_t scale64 = vdupq_n_f64(static_cast<double>(scale));
  std::size_t index = 0;
  for (; index + 32 <= count; index += 32) {
    encode_8(source + index, destination + index, scale64);
    encode_8(source + index + 8, destination + index + 8, scale64);
    encode_8(source + index + 16, destination + index + 16, scale64);
    encode_8(source + index + 24, destination + index + 24, scale64);
  }
  for (; index + 8 <= count; index += 8) {
    encode_8(source + index, destination + index, scale64);
  }
  for (; index < count; ++index) {
    const float normalized = static_cast<float>(
        static_cast<double>(source[index]) / static_cast<double>(scale));
    destination[index] = tilecpp::e4m3fn::encode(normalized);
  }
}

/// Decodes one contiguous segment with the specialized kernel's fixed
/// 32-column chunks and scalar tail.
inline void decode_range(const std::uint8_t* source, float* destination,
                         std::size_t count, float scale) noexcept {
  const float32x4_t scale32 = vdupq_n_f32(scale);
  std::size_t index = 0;
  for (; index + 32 <= count; index += 32) {
    dequantize_8(source + index, destination + index, scale32);
    dequantize_8(source + index + 8, destination + index + 8, scale32);
    dequantize_8(source + index + 16, destination + index + 16, scale32);
    dequantize_8(source + index + 24, destination + index + 24, scale32);
  }
  for (; index + 8 <= count; index += 8) {
    dequantize_8(source + index, destination + index, scale32);
  }
  for (; index < count; ++index) {
    const float decoded = tilecpp::e4m3fn::decode(source[index]);
    destination[index] = static_cast<float>(
        static_cast<double>(decoded) * static_cast<double>(scale));
  }
}

}  // namespace

/// Per-block, contiguous quantizer.  `BlockExtent == 0` means one segment per
/// row (the per-row policy); a positive extent tiles each row like
/// `tilecpp::per_block_scale`.  Preconditions: `columns > 0`, `rows > 0`,
/// non-aliasing buffers.  No validation is performed.
template <std::size_t BlockExtent>
inline void quantize_per_block(const float* input, std::uint8_t* output,
                               float* scales, std::size_t rows,
                               std::size_t columns) noexcept {
  const std::size_t blocks = BlockExtent == 0
                                 ? (columns == 0 ? 0 : 1)
                                 : 1 + (columns - 1) / BlockExtent;
  const std::size_t extent = BlockExtent == 0 ? columns : BlockExtent;
  for (std::size_t row = 0; row < rows; ++row) {
    const float* source = input + row * columns;
    std::uint8_t* destination = output + row * columns;
    for (std::size_t block = 0; block < blocks; ++block) {
      const std::size_t begin = block * extent;
      const std::size_t length = extent < columns - begin
                                     ? extent
                                     : columns - begin;
      const float scale =
          scale_from_max_abs(row_max_abs(source + begin, length));
      scales[row * blocks + block] = scale;
      encode_range(source + begin, destination + begin, length, scale);
    }
  }
}

/// Per-row, contiguous quantizer.  Preconditions: `columns > 0`, `rows > 0`,
/// non-aliasing buffers.  No validation is performed.
inline void quantize_per_row(const float* input, std::uint8_t* output,
                             float* scales, std::size_t rows,
                             std::size_t columns) noexcept {
  quantize_per_block<0>(input, output, scales, rows, columns);
}

/// Per-block, contiguous dequantizer.  `BlockExtent == 0` means one segment per
/// row.  Preconditions: `columns > 0`, `rows > 0`, valid positive finite
/// scales, non-aliasing buffers.
template <std::size_t BlockExtent>
inline void dequantize_per_block(const std::uint8_t* input,
                                 const float* scales, float* output,
                                 std::size_t rows,
                                 std::size_t columns) noexcept {
  const std::size_t blocks = BlockExtent == 0
                                 ? (columns == 0 ? 0 : 1)
                                 : 1 + (columns - 1) / BlockExtent;
  const std::size_t extent = BlockExtent == 0 ? columns : BlockExtent;
  for (std::size_t row = 0; row < rows; ++row) {
    const std::uint8_t* source = input + row * columns;
    float* destination = output + row * columns;
    for (std::size_t block = 0; block < blocks; ++block) {
      const std::size_t begin = block * extent;
      const std::size_t length = extent < columns - begin
                                     ? extent
                                     : columns - begin;
      decode_range(source + begin, destination + begin, length,
                   scales[row * blocks + block]);
    }
  }
}

/// Per-row, contiguous dequantizer.  Preconditions: `columns > 0`, `rows > 0`,
/// valid positive finite scales, non-aliasing buffers.
inline void dequantize_per_row(const std::uint8_t* input, const float* scales,
                               float* output, std::size_t rows,
                               std::size_t columns) noexcept {
  dequantize_per_block<0>(input, scales, output, rows, columns);
}

}  // namespace tilecpp_bench::specialized

#endif  // defined(__aarch64__)
