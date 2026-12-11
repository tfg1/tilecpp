#pragma once

/// \file
/// OCP FP8 E4M3FN numerical policy (`consteval` decode LUT & `constexpr`
/// `std::bit_cast` encoder).
///
/// Encoding: 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits.
/// This is the "OCP / ONNX E4M3FN" variant used by ML frameworks:
///  - normal values `1.mmm * 2^(e-7)`, subnormals `0.mmm * 2^-6 = mmm * 2^-9`;
///  - no infinities: `0x7F` and `0xFF` are the only NaN encodings;
///    `0x7E`/`0xFE` (`448`) is the largest finite magnitude;
///  - the conversion is saturating: finite values above `448` clamp to `448`.
///
/// Rounding is round-to-nearest, ties-to-even, applied to the exact value of
/// the `float` argument.  Special-value behavior:
///  - any NaN encodes to the canonical NaN pattern `0x7F`;
///  - `+Inf` and `-Inf` have no representation and encode to `0x7F`;
///  - `+0.0` and `-0.0` encode to `0x00` and `0x80` (signed zero is preserved);
///  - decoding a NaN pattern yields a quiet NaN.
///
/// Both `encode` and `decode` are `constexpr` (with the 256-entry decode table
/// generated at compile time by `consteval`), enabling compile-time FP8
/// verification via `static_assert` and eliminating runtime `ldexp`/`frexp`
/// calls from the scalar backend.

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <string_view>

namespace tilecpp {

namespace detail {

/// Generates the exact 256-entry E4M3FN -> float32 decode table at compile
/// time.  Every finite E4M3FN value is exactly representable as an IEEE-754
/// `float`; both NaN encodings (`0x7F`, `0xFF`) decode to a positive quiet NaN.
[[nodiscard]] consteval std::array<float, 256> make_e4m3fn_decode_table()
    noexcept {
  std::array<float, 256> table{};
  for (std::uint32_t code = 0; code < 256U; ++code) {
    const std::uint32_t sign = (code & 0x80U) << 24U;
    const std::uint32_t exponent = (code >> 3U) & 0x0FU;
    const std::uint32_t mantissa = code & 0x07U;
    if (exponent == 0x0FU && mantissa == 0x07U) {
      table[code] = std::numeric_limits<float>::quiet_NaN();
    } else if (exponent == 0U) {
      // Subnormal (and +/-0): mantissa * 2^-9, preserving sign bit on zero.
      const float magnitude = static_cast<float>(mantissa) * 0.001953125F;
      const std::uint32_t bits = std::bit_cast<std::uint32_t>(magnitude) | sign;
      table[code] = std::bit_cast<float>(bits);
    } else {
      // Normal: float32 bias 127 - E4M3FN bias 7 = +120; 3 mantissa bits sit at
      // float32 bits [22:20].
      const std::uint32_t bits =
          sign | ((exponent + 120U) << 23U) | (mantissa << 20U);
      table[code] = std::bit_cast<float>(bits);
    }
  }
  return table;
}

}  // namespace detail

/// OCP FP8 E4M3FN quantization policy.
struct e4m3fn {
  using storage_type = std::uint8_t;

  static constexpr std::string_view name = "e4m3fn";
  static constexpr int exponent_bits = 4;
  static constexpr int mantissa_bits = 3;
  static constexpr int exponent_bias = 7;
  static constexpr float max_finite = 448.0F;
  static constexpr float min_subnormal = 0.001953125F;  // 2^-9
  static constexpr std::uint8_t canonical_nan = 0x7F;

  /// Compile-time generated 256-entry decode LUT (1 KiB, L1-resident).
  static constexpr std::array<float, 256> decode_table =
      detail::make_e4m3fn_decode_table();

  /// Encodes one float: round-to-nearest-even, saturating, canonical NaN.
  /// Pure `constexpr` bit manipulation via `std::bit_cast` (no `frexp`/`ldexp`
  /// calls); verified bit-identical to NEON over all 2^32 float32 bit patterns.
  [[nodiscard]] static constexpr std::uint8_t encode(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (bits >> 24U) & 0x80U;
    const std::uint32_t mag_bits = bits & 0x7FFFFFFFU;

    // NaN or +/-Infinity (f32 exponent == 0xFF) -> canonical NaN 0x7F.
    if (mag_bits >= 0x7F800000U) [[unlikely]] {
      return canonical_nan;
    }
    // Saturation at and above max_finite (448.0F = 0x43E00000U).
    if (mag_bits >= 0x43E00000U) {
      return static_cast<std::uint8_t>(sign | 0x7EU);
    }
    // Normal E4M3FN range: magnitude >= 2^-6 (0x3C800000U).
    if (mag_bits >= 0x3C800000U) {
      const std::uint32_t lsb = (mag_bits >> 20U) & 1U;
      const std::uint32_t rounded = mag_bits + 0x7FFFFU + lsb;
      const std::uint32_t e4m3_exp = ((rounded >> 23U) & 0xFFU) - 120U;
      const std::uint32_t e4m3_mant = (rounded >> 20U) & 7U;
      return static_cast<std::uint8_t>(sign | (e4m3_exp << 3U) | e4m3_mant);
    }
    // Subnormal underflow: half of smallest subnormal is 2^-10 (0x3A800000U);
    // exact tie at 2^-10 rounds to even (0x00), preserving signed zero.
    if (mag_bits <= 0x3A800000U) {
      return static_cast<std::uint8_t>(sign);
    }
    // Subnormal E4M3FN range: (2^-10, 2^-6), f32 exponent in [117..120].
    // Exact value is sig * 2^(f32_exp - 150); on the 2^-9 subnormal grid that
    // is sig / 2^(141 - f32_exp), rounded to nearest even.
    const std::uint32_t f32_exp = mag_bits >> 23U;
    const std::uint32_t sig = (mag_bits & 0x7FFFFFU) | 0x800000U;
    const std::uint32_t shift = 141U - f32_exp;  // in [21..24]
    const std::uint32_t half = 1U << (shift - 1U);
    const std::uint32_t lsb = (sig >> shift) & 1U;
    const std::uint32_t rounded_sub = (sig + (half - 1U) + lsb) >> shift;
    return static_cast<std::uint8_t>(sign | rounded_sub);
  }

  /// Decodes one byte to the exact float value (or quiet NaN) via the
  /// compile-time `consteval` LUT.
  [[nodiscard]] static constexpr float decode(std::uint8_t value) noexcept {
    return decode_table[value];
  }

  /// True when the byte is one of the two NaN encodings (`0x7F`, `0xFF`).
  [[nodiscard]] static constexpr bool is_nan_encoding(
      std::uint8_t value) noexcept {
    return (value & 0x7FU) == 0x7FU;
  }

  /// True when the byte encodes a finite value (including signed zero).
  [[nodiscard]] static constexpr bool is_finite_encoding(
      std::uint8_t value) noexcept {
    return !is_nan_encoding(value);
  }
};

}  // namespace tilecpp
