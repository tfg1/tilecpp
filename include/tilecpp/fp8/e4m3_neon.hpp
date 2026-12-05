#pragma once

/// \file
/// NEON (AArch64 Advanced SIMD) E4M3FN conversion kernels.
///
/// The whole file is compiled only when `__aarch64__` is defined; on other
/// architectures it contributes no code and the scalar backend remains the only
/// implementation.  `tilecpp/execution/neon.hpp` exposes these kernels through
/// the execution-policy axis (`sequential_neon`).
///
/// Bit-exactness with the scalar reference:
///  - quantization divides in float64 and rounds once to float32, exactly like
///    `scalar_backend`; the E4M3FN rounding then uses integer bit manipulation
///    that is equivalent to the scalar mantissa rounding (round-to-nearest,
///    ties-to-even) for every float32 value;
///  - values below the smallest normal E4M3FN magnitude are rounded on the
///    2^-9 grid with `vcvtnq_s32_f32`, the same nearest-even rule;
///  - dequantization decodes exact float32 values and multiplies by a float32
///    scale.  The exact product of two float32 values needs at most 48
///    significand bits, so it is representable in float64 and the float32
///    multiply performs the same single rounding as the scalar
///    `float32(float64(decoded) * float64(scale))` path.
///
/// Loads and stores are unaligned (`vld1q_*`, `vst1_*`): matrix rows are views
/// into caller storage with arbitrary strides, so alignment cannot be assumed.
/// `docs/design.md` records this choice and its measured consequence.

#if defined(__aarch64__)

#include <arm_neon.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

#include "tilecpp/fp8/e4m3.hpp"

namespace tilecpp::detail::neon {

namespace {

constexpr std::uint32_t sign_mask = 0x80000000U;
constexpr std::uint32_t magnitude_mask = 0x7FFFFFFFU;
constexpr std::uint32_t max_finite_code = 0x7EU;
constexpr std::uint32_t nan_code = 0x7FU;
constexpr std::uint32_t quiet_nan_bits = 0x7FC00000U;
constexpr float smallest_normal_magnitude = 0.015625F;  // 2^-6
constexpr float subnormal_scale = 512.0F;               // 2^9
constexpr float subnormal_unit = 0.001953125F;          // 2^-9

/// Normalized value, bit-identical to the scalar double-divide-then-cast path.
[[nodiscard]] inline float32x4_t normalize_4(
    float32x4_t value, float64x2_t scale) noexcept {
  const float64x2_t low =
      vdivq_f64(vcvt_f64_f32(vget_low_f32(value)), scale);
  const float64x2_t high =
      vdivq_f64(vcvt_f64_f32(vget_high_f32(value)), scale);
  return vcombine_f32(vcvt_f32_f64(low), vcvt_f32_f64(high));
}

/// Encodes four floats to E4M3FN codes in the low byte of each lane.
///
/// Normal-range rounding drops the 20 low mantissa bits with the classic
/// round-to-nearest-even increment; a carry propagates through the exponent
/// field exactly like the scalar `mantissa == 8` carry.  Magnitudes above the
/// largest finite encoding are clamped to `0x7E`, matching saturation, and
/// non-finite lanes take the canonical `0x7F` before the sign is applied.
[[nodiscard]] inline uint32x4_t encode_4(float32x4_t value) noexcept {
  const uint32x4_t bits = vreinterpretq_u32_f32(value);
  const uint32x4_t magnitude_bits =
      vandq_u32(bits, vdupq_n_u32(magnitude_mask));
  const float32x4_t magnitude = vreinterpretq_f32_u32(magnitude_bits);

  const uint32x4_t normal_lane =
      vcgeq_f32(magnitude, vdupq_n_f32(smallest_normal_magnitude));
  const uint32x4_t special_lane =
      vorrq_u32(vmvnq_u32(vceqq_f32(value, value)),  // NaN
                vceqq_f32(magnitude,
                          vdupq_n_f32(std::numeric_limits<float>::infinity())));

  // Subnormal E4M3FN range: round magnitude * 2^9 to an integer on the 2^-9
  // grid.  The scaling is exact (power of two) and the conversion rounds to
  // nearest, ties-to-even; 8 is the smallest normal encoding.
  const int32x4_t rounded_subnormal =
      vcvtnq_s32_f32(vmulq_n_f32(magnitude, subnormal_scale));
  const uint32x4_t subnormal_code =
      vreinterpretq_u32_s32(rounded_subnormal);

  // Normal range: round the float32 mantissa to three bits.  The increment is
  // (half - 1) + lowest kept bit, which implements ties-to-even.
  const uint32x4_t low_mantissa_bit =
      vandq_u32(vshrq_n_u32(magnitude_bits, 20), vdupq_n_u32(1U));
  const uint32x4_t rounded_bits = vaddq_u32(
      magnitude_bits, vaddq_u32(vdupq_n_u32(0x7FFFFU), low_mantissa_bit));
  const uint32x4_t e4m3_exponent = vsubq_u32(
      vandq_u32(vshrq_n_u32(rounded_bits, 23), vdupq_n_u32(0xFFU)),
      vdupq_n_u32(120U));  // float bias 127, E4M3FN bias 7
  const uint32x4_t e4m3_mantissa =
      vandq_u32(vshrq_n_u32(rounded_bits, 20), vdupq_n_u32(7U));
  const uint32x4_t normal_code = vminq_u32(
      vaddq_u32(vshlq_n_u32(e4m3_exponent, 3), e4m3_mantissa),
      vdupq_n_u32(max_finite_code));

  uint32x4_t code = vbslq_u32(normal_lane, normal_code, subnormal_code);
  code = vorrq_u32(
      code, vandq_u32(vshrq_n_u32(bits, 24), vdupq_n_u32(0x80U)));
  code = vbslq_u32(special_lane, vdupq_n_u32(nan_code), code);
  return code;
}

/// Decodes E4M3FN codes (low byte of each lane) to exact float32 values.
[[nodiscard]] inline float32x4_t decode_4(uint32x4_t code) noexcept {
  const uint32x4_t exponent = vandq_u32(vshrq_n_u32(code, 3), vdupq_n_u32(0x0FU));
  const uint32x4_t mantissa = vandq_u32(code, vdupq_n_u32(0x07U));
  const uint32x4_t sign = vshlq_n_u32(
      vandq_u32(code, vdupq_n_u32(0x80U)), 24);  // 0x80 -> 0x80000000
  const uint32x4_t nan_lane = vceqq_u32(
      vandq_u32(code, vdupq_n_u32(0x7FU)), vdupq_n_u32(nan_code));

  // Normal values: exponent field (E4M3 bias 7) maps to float field E + 120.
  const uint32x4_t normal_bits = vorrq_u32(
      vaddq_u32(
          vshlq_n_u32(vaddq_u32(exponent, vdupq_n_u32(120U)), 23),
          vshlq_n_u32(mantissa, 20)),
      sign);

  // Subnormals: mantissa * 2^-9.  The integer conversion and the power-of-two
  // multiply are exact, so OR-ing the sign bit yields the exact signed value.
  const float32x4_t subnormal =
      vmulq_n_f32(vcvtq_f32_u32(mantissa), subnormal_unit);
  const uint32x4_t subnormal_bits =
      vorrq_u32(vreinterpretq_u32_f32(subnormal), sign);

  uint32x4_t bits = vbslq_u32(
      vceqq_u32(exponent, vdupq_n_u32(0U)), subnormal_bits, normal_bits);
  // Both NaN encodings decode to the same positive quiet NaN as the scalar
  // reference (it returns quiet_NaN() before applying the sign).
  bits = vbslq_u32(nan_lane, vdupq_n_u32(quiet_nan_bits), bits);
  return vreinterpretq_f32_u32(bits);
}

/// Packs eight E4M3FN codes (low byte of each 32-bit lane) into eight bytes.
inline void store_codes(std::uint8_t* destination, uint32x4_t low,
                        uint32x4_t high) noexcept {
  const uint16x8_t packed =
      vcombine_u16(vmovn_u32(low), vmovn_u32(high));
  vst1_u8(destination, vmovn_u16(packed));
}

inline void quantize_8(const float* source, std::uint8_t* destination,
                       float64x2_t scale_f64) noexcept {
  store_codes(destination,
              encode_4(normalize_4(vld1q_f32(source), scale_f64)),
              encode_4(normalize_4(vld1q_f32(source + 4), scale_f64)));
}

inline void dequantize_8(const std::uint8_t* source, float* destination,
                         float32x4_t scale_f32) noexcept {
  const uint8x8_t codes = vld1_u8(source);
  const uint16x8_t widened = vmovl_u8(codes);
  const uint32x4_t low = vmovl_u16(vget_low_u16(widened));
  const uint32x4_t high = vmovl_u16(vget_high_u16(widened));
  vst1q_f32(destination, vmulq_f32(decode_4(low), scale_f32));
  vst1q_f32(destination + 4, vmulq_f32(decode_4(high), scale_f32));
}

}  // namespace

/// Raw E4M3FN encoding (no scaling): bit-identical to repeated
/// `e4m3fn::encode`.
inline void encode_e4m3_block(std::span<const float> source,
                              std::span<std::uint8_t> destination) noexcept {
  std::size_t index = 0;
  for (; index + 8 <= source.size(); index += 8) {
    const float32x4_t low = vld1q_f32(source.data() + index);
    const float32x4_t high = vld1q_f32(source.data() + index + 4);
    store_codes(destination.data() + index, encode_4(low), encode_4(high));
  }
  for (; index < source.size(); ++index) {
    destination[index] = e4m3fn::encode(source[index]);
  }
}

/// Raw E4M3FN decoding: bit-identical to repeated `e4m3fn::decode`.
inline void decode_e4m3_block(std::span<const std::uint8_t> source,
                              std::span<float> destination) noexcept {
  std::size_t index = 0;
  for (; index + 8 <= source.size(); index += 8) {
    const uint8x8_t codes = vld1_u8(source.data() + index);
    const uint16x8_t widened = vmovl_u8(codes);
    const uint32x4_t low = vmovl_u16(vget_low_u16(widened));
    const uint32x4_t high = vmovl_u16(vget_high_u16(widened));
    vst1q_f32(destination.data() + index, decode_4(low));
    vst1q_f32(destination.data() + index + 4, decode_4(high));
  }
  for (; index < source.size(); ++index) {
    destination[index] = e4m3fn::decode(source[index]);
  }
}

/// Quantizes one segment: `encode(float32(float64(value) / float64(scale)))`.
///
/// When called with a compile-time fixed-extent `std::span` (e.g. from the
/// `std::mdspan` `layout_right` fast path), `if constexpr` eliminates remainder
/// and scalar tail loops whenever `Extent` is a multiple of 32 or 8.
template <std::size_t Extent = std::dynamic_extent>
inline void quantize_e4m3_block(
    std::type_identity_t<std::span<const float, Extent>> source,
    std::type_identity_t<std::span<std::uint8_t, Extent>> destination,
    float scale) noexcept {
  const float64x2_t scale_f64 = vdupq_n_f64(static_cast<double>(scale));
  const float* const src = source.data();
  std::uint8_t* const dst = destination.data();
  const std::size_t count = source.size();
  std::size_t index = 0;

  if constexpr (Extent == std::dynamic_extent || Extent >= 32) {
    for (; index + 32 <= count; index += 32) {
      quantize_8(src + index, dst + index, scale_f64);
      quantize_8(src + index + 8, dst + index + 8, scale_f64);
      quantize_8(src + index + 16, dst + index + 16, scale_f64);
      quantize_8(src + index + 24, dst + index + 24, scale_f64);
    }
  }
  if constexpr (Extent == std::dynamic_extent || (Extent % 32) != 0) {
    for (; index + 8 <= count; index += 8) {
      quantize_8(src + index, dst + index, scale_f64);
    }
  }
  if constexpr (Extent == std::dynamic_extent || (Extent % 8) != 0) {
    for (; index < count; ++index) {
      const float normalized = static_cast<float>(
          static_cast<double>(src[index]) / static_cast<double>(scale));
      dst[index] = e4m3fn::encode(normalized);
    }
  }
}

/// Hybrid `consteval` LUT + NEON dequantizer for any 8-bit numerical policy
/// that exposes a compile-time `decode_table` (`std::array<float, 256>`).
///
/// Combines 1 KiB L1d-resident `consteval` table loads with 128-bit NEON
/// `vmulq_f32` + `vst1q_f32` vector stores, unrolled to 16 elements per loop
/// iteration.  Works identically for `e4m3fn`, `e5m2`, and any future FP8
/// policy satisfying `lookup_decodable_policy`.
template <class Policy, std::size_t Extent = std::dynamic_extent>
inline void dequantize_lut_neon_block(
    std::type_identity_t<std::span<const std::uint8_t, Extent>> source,
    std::type_identity_t<std::span<float, Extent>> destination,
    float scale) noexcept {
  const float* const lut = Policy::decode_table.data();
  const float32x4_t scale_f32 = vdupq_n_f32(scale);
  const std::uint8_t* const src = source.data();
  float* const dst = destination.data();
  const std::size_t count = source.size();
  std::size_t index = 0;

  auto deq4 = [lut, src, dst, scale_f32](std::size_t offset) noexcept {
    const float32x4_t v = {lut[src[offset]], lut[src[offset + 1]],
                           lut[src[offset + 2]], lut[src[offset + 3]]};
    vst1q_f32(dst + offset, vmulq_f32(v, scale_f32));
  };

  if constexpr (Extent == std::dynamic_extent || Extent >= 8) {
    for (; index + 8 <= count; index += 8) {
      deq4(index);
      deq4(index + 4);
    }
  }
  if constexpr (Extent == std::dynamic_extent || (Extent % 8) != 0) {
    for (; index + 4 <= count; index += 4) {
      deq4(index);
    }
  }
  if constexpr (Extent == std::dynamic_extent || (Extent % 4) != 0) {
    for (; index < count; ++index) {
      dst[index] = lut[src[index]] * scale;
    }
  }
}

/// Dequantizes one segment: `float32(float64(decode(byte)) * float64(scale))`.
template <std::size_t Extent = std::dynamic_extent>
inline void dequantize_e4m3_block(
    std::type_identity_t<std::span<const std::uint8_t, Extent>> source,
    std::type_identity_t<std::span<float, Extent>> destination,
    float scale) noexcept {
  dequantize_lut_neon_block<e4m3fn, Extent>(source, destination, scale);
}

/// Largest finite magnitude in `values`; identical to
/// `detail::max_abs_finite`.  NaN and infinities are ignored.
template <std::size_t Extent = std::dynamic_extent>
[[nodiscard]] inline float max_abs_finite(
    std::type_identity_t<std::span<const float, Extent>> values) noexcept {
  const float32x4_t largest =
      vdupq_n_f32(std::numeric_limits<float>::max());
  const float32x4_t zero = vdupq_n_f32(0.0F);
  float32x4_t maxima0 = zero;
  float32x4_t maxima1 = zero;

  const float* const ptr = values.data();
  const std::size_t count = values.size();
  std::size_t index = 0;
  for (; index + 8 <= count; index += 8) {
    const float32x4_t magnitudes0 = vabsq_f32(vld1q_f32(ptr + index));
    const float32x4_t magnitudes1 = vabsq_f32(vld1q_f32(ptr + index + 4));
    // Keeping only values <= FLT_MAX drops NaN and infinities.
    maxima0 = vmaxq_f32(maxima0,
                        vbslq_f32(vcleq_f32(magnitudes0, largest),
                                  magnitudes0, zero));
    maxima1 = vmaxq_f32(maxima1,
                        vbslq_f32(vcleq_f32(magnitudes1, largest),
                                  magnitudes1, zero));
  }
  const float vec_max = vmaxvq_f32(vmaxq_f32(maxima0, maxima1));
  if constexpr (Extent != std::dynamic_extent && (Extent % 8) == 0) {
    return vec_max;
  } else {
    float tail_max = 0.0F;
    for (; index < count; ++index) {
      const float magnitude = std::fabs(ptr[index]);
      if (std::isfinite(magnitude) && magnitude > tail_max) {
        tail_max = magnitude;
      }
    }
    return std::fmax(vec_max, tail_max);
  }
}

}  // namespace tilecpp::detail::neon

#endif  // defined(__aarch64__)
