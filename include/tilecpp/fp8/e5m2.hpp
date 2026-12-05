#pragma once

/// \file
/// OCP FP8 E5M2 numerical policy (`consteval` decode LUT & `constexpr`
/// `std::bit_cast` encoder).
///
/// Encoding (Micikevicius et al. 2022, arXiv:2209.05433):
///  - 1 sign bit, 5 exponent bits (bias 15), 2 mantissa bits (matches IEEE-754
///    binary16 exponent width);
///  - normal values `(1 + m/4) * 2^(e-15)` for `e` in `1..30`;
///  - subnormals `m * 2^-16` for `e == 0`;
///  - `0x7B`/`0xFB` (`±57344`) is the largest finite magnitude;
///  - `0x7C`/`0xFC` represent `+Inf` and `-Inf` (unlike `e4m3fn`, which has no
///    infinities);
///  - `e == 31, m != 0` (`0x7D..0x7F`, `0xFD..0xFF`) are NaN; canonical NaN is
///    `0x7E` (IEEE quiet NaN bit `m = 10b`).
///
/// Encoding uses round-to-nearest, ties-to-even, with saturating finite
/// overflow to `±57344` while preserving `±Inf` and signed zero.
///
/// Having a second distinct `numerical_policy` (with `±Inf`, different exponent
/// bias, and 128× wider dynamic range than `e4m3fn`) validates that TileCpp's
/// `numerical_policy`, `scale_policy`, and backend fallback abstractions
/// genuinely generalize.

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <string_view>

namespace tilecpp {

namespace detail {

/// Generates the exact 256-entry E5M2 -> float32 decode table at compile time.
[[nodiscard]] consteval std::array<float, 256> make_e5m2_decode_table()
    noexcept {
  std::array<float, 256> table{};
  for (std::uint32_t code = 0; code < 256U; ++code) {
    const std::uint32_t sign = (code & 0x80U) << 24U;
    const std::uint32_t exponent = (code >> 2U) & 0x1FU;
    const std::uint32_t mantissa = code & 0x03U;
    if (exponent == 0x1FU) {
      if (mantissa == 0U) {
        table[code] = sign != 0U ? -std::numeric_limits<float>::infinity()
                                 : std::numeric_limits<float>::infinity();
      } else {
        table[code] = std::numeric_limits<float>::quiet_NaN();
      }
    } else if (exponent == 0U) {
      // Subnormals (and +/-0): mantissa * 2^-16, preserving sign bit on zero.
      const float magnitude = static_cast<float>(mantissa) * 0.0000152587890625F;
      const std::uint32_t bits = std::bit_cast<std::uint32_t>(magnitude) | sign;
      table[code] = std::bit_cast<float>(bits);
    } else {
      // Normal: float32 bias 127 - E5M2 bias 15 = +112; 2 mantissa bits sit at
      // float32 bits [22:21].
      const std::uint32_t bits =
          sign | ((exponent + 112U) << 23U) | (mantissa << 21U);
      table[code] = std::bit_cast<float>(bits);
    }
  }
  return table;
}

}  // namespace detail

/// OCP FP8 E5M2 quantization policy.
struct e5m2 {
  using storage_type = std::uint8_t;

  static constexpr std::string_view name = "e5m2";
  static constexpr int exponent_bits = 5;
  static constexpr int mantissa_bits = 2;
  static constexpr int exponent_bias = 15;
  static constexpr float max_finite = 57344.0F;             // 1.75 * 2^15
  static constexpr float min_subnormal = 0.0000152587890625F;  // 2^-16
  static constexpr std::uint8_t pos_inf = 0x7C;
  static constexpr std::uint8_t neg_inf = 0xFC;
  static constexpr std::uint8_t canonical_nan = 0x7E;

  /// Compile-time generated 256-entry decode LUT (1 KiB, L1-resident).
  static constexpr std::array<float, 256> decode_table =
      detail::make_e5m2_decode_table();

  /// Encodes one float: round-to-nearest-even, saturating finite overflow to
  /// `±57344`, preserving `±Inf` (`0x7C`/`0xFC`) and signed zero.
  [[nodiscard]] static constexpr std::uint8_t encode(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (bits >> 24U) & 0x80U;
    const std::uint32_t mag_bits = bits & 0x7FFFFFFFU;

    // NaN -> canonical NaN (0x7E); +/-Inf -> +/-Inf (0x7C / 0xFC).
    if (mag_bits >= 0x7F800000U) [[unlikely]] {
      return mag_bits == 0x7F800000U
                 ? static_cast<std::uint8_t>(sign | pos_inf)
                 : canonical_nan;
    }
    // Saturating finite overflow at and above 57344.0F (0x47600000U).
    if (mag_bits >= 0x47600000U) {
      return static_cast<std::uint8_t>(sign | 0x7BU);
    }
    // Normal E5M2 range: magnitude >= 2^-14 (0x38800000U).
    if (mag_bits >= 0x38800000U) {
      const std::uint32_t lsb = (mag_bits >> 21U) & 1U;
      const std::uint32_t rounded = mag_bits + 0xFFFFFU + lsb;
      const std::uint32_t e5m2_exp = ((rounded >> 23U) & 0xFFU) - 112U;
      const std::uint32_t e5m2_mant = (rounded >> 21U) & 3U;
      return static_cast<std::uint8_t>(sign | (e5m2_exp << 2U) | e5m2_mant);
    }
    // Subnormal underflow: half of smallest subnormal is 2^-17 (0x37000000U);
    // tie at 2^-17 rounds to even (0x00), preserving signed zero.
    if (mag_bits <= 0x37000000U) {
      return static_cast<std::uint8_t>(sign);
    }
    // Subnormal E5M2 range: (2^-17, 2^-14), f32 exponent in [110..112].
    // Scaled by 2^16, value is sig / 2^(134 - f32_exp).
    const std::uint32_t f32_exp = mag_bits >> 23U;
    const std::uint32_t sig = (mag_bits & 0x7FFFFFU) | 0x800000U;
    const std::uint32_t shift = 134U - f32_exp;  // in [22..24]
    const std::uint32_t half = 1U << (shift - 1U);
    const std::uint32_t lsb = (sig >> shift) & 1U;
    const std::uint32_t rounded_sub = (sig + (half - 1U) + lsb) >> shift;
    return static_cast<std::uint8_t>(sign | rounded_sub);
  }

  /// Decodes one byte via the compile-time `consteval` LUT.
  [[nodiscard]] static constexpr float decode(std::uint8_t value) noexcept {
    return decode_table[value];
  }

  [[nodiscard]] static constexpr bool is_nan_encoding(
      std::uint8_t value) noexcept {
    return (value & 0x7FU) > pos_inf;
  }

  [[nodiscard]] static constexpr bool is_inf_encoding(
      std::uint8_t value) noexcept {
    return (value & 0x7FU) == pos_inf;
  }

  [[nodiscard]] static constexpr bool is_finite_encoding(
      std::uint8_t value) noexcept {
    return (value & 0x7FU) < pos_inf;
  }
};

static_assert(e5m2::decode(0x00) == 0.0F);
static_assert(std::bit_cast<std::uint32_t>(e5m2::decode(0x80)) == 0x80000000U);
static_assert(e5m2::decode(0x01) == 0.0000152587890625F);  // 2^-16
static_assert(e5m2::decode(0x04) == 0.00006103515625F);    // 2^-14
static_assert(e5m2::decode(0x3C) == 1.0F);
static_assert(e5m2::decode(0x7B) == 57344.0F);
static_assert(e5m2::decode(0xFB) == -57344.0F);
static_assert(e5m2::decode(0x7C) == std::numeric_limits<float>::infinity());
static_assert(e5m2::decode(0xFC) == -std::numeric_limits<float>::infinity());

static_assert(e5m2::encode(1.0F) == 0x3CU);
static_assert(e5m2::encode(1.125F) == 0x3CU);  // tie to even (1.0 vs 1.25)
static_assert(e5m2::encode(1.375F) == 0x3EU);  // tie to even (1.25 vs 1.5)
static_assert(e5m2::encode(57344.0F) == 0x7BU);
static_assert(e5m2::encode(100000.0F) == 0x7BU);  // saturates finite overflow
static_assert(e5m2::encode(std::numeric_limits<float>::infinity()) == 0x7CU);
static_assert(e5m2::encode(-std::numeric_limits<float>::infinity()) == 0xFCU);
static_assert(e5m2::encode(std::numeric_limits<float>::quiet_NaN()) == 0x7EU);

}  // namespace tilecpp
