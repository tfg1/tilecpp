#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

#include "test_harness.hpp"
#include "tilecpp/fp8/e4m3.hpp"
#include "tilecpp/fp8/e5m2.hpp"
#include "tilecpp/tilecpp.hpp"

namespace {

using tilecpp::e4m3fn;

// Compile-time verification enabled by `consteval` LUT & `constexpr` encode:
static_assert(e4m3fn::decode_table.size() == 256U);
static_assert(e4m3fn::decode(0x38U) == 1.0F);
static_assert(e4m3fn::decode(0x7EU) == 448.0F);
static_assert(e4m3fn::encode(e4m3fn::decode(0x7EU)) == 0x7EU);
static_assert(e4m3fn::encode(0.0009765625F) == 0x00U);  // 2^-10 tie -> 0
static_assert(e4m3fn::encode(0.0029296875F) == 0x02U);  // 1.5*2^-9 tie -> 2*2^-9
static_assert(e4m3fn::encode(0.0146484375F) == 0x08U);  // 7.5*2^-9 tie -> 0x08

[[nodiscard]] float from_bits(std::uint32_t bits) {
  return std::bit_cast<float>(bits);
}

[[nodiscard]] std::uint32_t to_bits(float value) {
  return std::bit_cast<std::uint32_t>(value);
}

TILECPP_TEST(fp8_decode_known_values) {
  CHECK(to_bits(e4m3fn::decode(0x00)) == 0x00000000U);
  CHECK(to_bits(e4m3fn::decode(0x80)) == 0x80000000U);
  CHECK(to_bits(e4m3fn::decode(0x01)) == to_bits(from_bits(0x3B000000U)));
  CHECK(to_bits(e4m3fn::decode(0x08)) == to_bits(from_bits(0x3C800000U)));
  CHECK(to_bits(e4m3fn::decode(0x38)) == to_bits(1.0F));
  CHECK(to_bits(e4m3fn::decode(0x7E)) == to_bits(448.0F));
  CHECK(to_bits(e4m3fn::decode(0xFE)) == to_bits(-448.0F));
  CHECK(std::isnan(e4m3fn::decode(0x7F)));
  CHECK(std::isnan(e4m3fn::decode(0xFF)));
}

TILECPP_TEST(fp8_special_values) {
  CHECK(e4m3fn::encode(0.0F) == 0x00U);
  CHECK(e4m3fn::encode(-0.0F) == 0x80U);
  CHECK(e4m3fn::encode(std::numeric_limits<float>::infinity()) ==
        e4m3fn::canonical_nan);
  CHECK(e4m3fn::encode(-std::numeric_limits<float>::infinity()) ==
        e4m3fn::canonical_nan);
  CHECK(e4m3fn::encode(std::numeric_limits<float>::quiet_NaN()) ==
        e4m3fn::canonical_nan);
  CHECK(e4m3fn::encode(-std::numeric_limits<float>::quiet_NaN()) ==
        e4m3fn::canonical_nan);

  CHECK(e4m3fn::encode(448.0F) == 0x7EU);
  CHECK(e4m3fn::encode(-448.0F) == 0xFEU);
  CHECK(e4m3fn::encode(448.5F) == 0x7EU);  // saturation
  CHECK(e4m3fn::encode(464.0F) == 0x7EU);
  CHECK(e4m3fn::encode(1.0e30F) == 0x7EU);
  CHECK(e4m3fn::encode(-1.0e30F) == 0xFEU);

  CHECK(e4m3fn::is_nan_encoding(0x7F));
  CHECK(e4m3fn::is_nan_encoding(0xFF));
  CHECK(!e4m3fn::is_nan_encoding(0x7E));
  CHECK(e4m3fn::is_finite_encoding(0x00));
  CHECK(!e4m3fn::is_finite_encoding(0x7F));
}

TILECPP_TEST(fp8_rounding_ties_to_even) {
  // 1.0 = 0x38, 1.125 = 0x39, 1.25 = 0x3A.
  CHECK(e4m3fn::encode(1.0625F) == 0x38U);  // tie -> even code 0x38
  CHECK(e4m3fn::encode(1.1875F) == 0x3AU);  // tie -> even code 0x3A
  CHECK(e4m3fn::encode(std::nextafter(1.0625F, 0.0F)) == 0x38U);
  CHECK(e4m3fn::encode(std::nextafter(1.0625F, 2.0F)) == 0x39U);
  CHECK(e4m3fn::encode(std::nextafter(1.1875F, 1.0F)) == 0x39U);
  CHECK(e4m3fn::encode(std::nextafter(1.1875F, 2.0F)) == 0x3AU);
}

TILECPP_TEST(fp8_subnormal_rounding) {
  const float min_subnormal = std::ldexp(1.0F, -9);
  const float half_min_subnormal = std::ldexp(1.0F, -10);

  CHECK(e4m3fn::encode(0.0F) == 0x00U);
  CHECK(e4m3fn::encode(half_min_subnormal) == 0x00U);  // tie -> even code 0
  CHECK(e4m3fn::encode(std::nextafter(half_min_subnormal, 1.0F)) == 0x01U);
  CHECK(e4m3fn::encode(std::nextafter(half_min_subnormal, 0.0F)) == 0x00U);
  CHECK(e4m3fn::encode(min_subnormal) == 0x01U);
  CHECK(e4m3fn::encode(1.5F * min_subnormal) == 0x02U);  // tie -> even code 2
  CHECK(e4m3fn::encode(std::nextafter(-half_min_subnormal, -1.0F)) == 0x81U);
  CHECK(e4m3fn::encode(7.0F * min_subnormal) == 0x07U);
  CHECK(e4m3fn::encode(8.0F * min_subnormal) == 0x08U);  // smallest normal
}

TILECPP_TEST(fp8_roundtrip_of_representable_values) {
  for (int code = 0; code <= 0x7E; ++code) {
    const auto byte = static_cast<std::uint8_t>(code);
    const float value = e4m3fn::decode(byte);
    CHECK_MSG(e4m3fn::encode(value) == byte, "roundtrip failed for code ",
              code);
    const auto negative_byte = static_cast<std::uint8_t>(0x80 | code);
    CHECK_MSG(e4m3fn::encode(-value) == negative_byte,
              "negative roundtrip failed for code ", code);
  }
  CHECK(e4m3fn::encode(e4m3fn::decode(0x7F)) == e4m3fn::canonical_nan);
  CHECK(e4m3fn::encode(e4m3fn::decode(0xFF)) == e4m3fn::canonical_nan);
}

TILECPP_TEST(fp8_error_detection_helpers) {
  // Only 0x7F/0xFF are NaN encodings; every other byte is finite.
  int nan_count = 0;
  for (int code = 0; code < 256; ++code) {
    if (e4m3fn::is_nan_encoding(static_cast<std::uint8_t>(code))) {
      ++nan_count;
    }
  }
  CHECK(nan_count == 2);
}

// ---------------------------------------------------------------------------
// OCP FP8 E5M2 tests (proves numerical_policy concept genericity)
// ---------------------------------------------------------------------------
static_assert(tilecpp::numerical_policy<tilecpp::e5m2>);
static_assert(
    tilecpp::scale_policy<tilecpp::per_row_scale<tilecpp::e5m2>, tilecpp::e5m2>);
static_assert(
    tilecpp::scale_policy<tilecpp::per_block_scale<tilecpp::e5m2, 32>,
                          tilecpp::e5m2>);

TILECPP_TEST(e5m2_decode_all_256_patterns) {
  int nan_count = 0;
  int inf_count = 0;
  for (int code = 0; code < 256; ++code) {
    const auto byte = static_cast<std::uint8_t>(code);
    const unsigned sign = (static_cast<unsigned>(byte) >> 7U) & 1U;
    const unsigned exp = (static_cast<unsigned>(byte) >> 2U) & 0x1FU;
    const unsigned mant = static_cast<unsigned>(byte) & 0x03U;
    const float decoded = tilecpp::e5m2::decode(byte);

    if (exp == 0x1FU) {
      if (mant == 0U) {
        ++inf_count;
        CHECK(std::isinf(decoded));
        CHECK(std::signbit(decoded) == (sign != 0U));
      } else {
        ++nan_count;
        CHECK(std::isnan(decoded));
        CHECK(tilecpp::e5m2::is_nan_encoding(byte));
      }
      continue;
    }

    CHECK(!tilecpp::e5m2::is_nan_encoding(byte));
    float expected = 0.0F;
    if (exp == 0U) {
      expected = std::ldexp(static_cast<float>(mant), -16);
    } else {
      expected = std::ldexp(1.0F + static_cast<float>(mant) / 4.0F,
                            static_cast<int>(exp) - 15);
    }
    if (sign != 0U) {
      expected = -expected;
    }
    CHECK_MSG(std::bit_cast<std::uint32_t>(decoded) ==
                  std::bit_cast<std::uint32_t>(expected),
              "e5m2 decode mismatch for code ", code);
  }
  CHECK(inf_count == 2);
  CHECK(nan_count == 6);
}

TILECPP_TEST(e5m2_encode_roundtrip_and_boundaries) {
  // Round-trip all finite and +/-Inf codes
  for (int code = 0; code <= 0x7C; ++code) {
    const auto byte = static_cast<std::uint8_t>(code);
    const float value = tilecpp::e5m2::decode(byte);
    CHECK_MSG(tilecpp::e5m2::encode(value) == byte,
              "e5m2 positive roundtrip failed for code ", code);
    const auto neg_byte =
        static_cast<std::uint8_t>(0x80U | static_cast<unsigned>(code));
    CHECK_MSG(tilecpp::e5m2::encode(-value) == neg_byte,
              "e5m2 negative roundtrip failed for code ", code);
  }

  // +/-Inf preserved; NaNs canonicalized to 0x7E
  CHECK(tilecpp::e5m2::encode(std::numeric_limits<float>::infinity()) == 0x7CU);
  CHECK(tilecpp::e5m2::encode(-std::numeric_limits<float>::infinity()) ==
        0xFCU);
  CHECK(tilecpp::e5m2::encode(std::numeric_limits<float>::quiet_NaN()) ==
        tilecpp::e5m2::canonical_nan);

  // Saturation of finite overflow above 57344.0F
  CHECK(tilecpp::e5m2::encode(57344.0F) == 0x7BU);
  CHECK(tilecpp::e5m2::encode(100000.0F) == 0x7BU);
  CHECK(tilecpp::e5m2::encode(-100000.0F) == 0xFBU);

  // Subnormal round-to-nearest-even boundaries (min subnormal = 2^-16)
  const float min_sub = std::ldexp(1.0F, -16);
  const float half_min_sub = std::ldexp(1.0F, -17);
  CHECK(tilecpp::e5m2::encode(half_min_sub) == 0x00U);  // tie -> even 0
  CHECK(tilecpp::e5m2::encode(std::nextafter(half_min_sub, 1.0F)) == 0x01U);
  CHECK(tilecpp::e5m2::encode(1.5F * min_sub) == 0x02U);  // tie -> even 2
  CHECK(tilecpp::e5m2::encode(3.0F * min_sub) == 0x03U);
  CHECK(tilecpp::e5m2::encode(4.0F * min_sub) == 0x04U);  // smallest normal
}

TILECPP_TEST(e5m2_quantize_and_dequantize_end_to_end) {
  using tilecpp::contiguous_matrix_view;
  using tilecpp::e5m2;
  using tilecpp::owning_buffer;
  using tilecpp::per_block_scale;
  using tilecpp::per_row_scale;

  constexpr std::size_t rows = 4;
  constexpr std::size_t cols = 64;
  owning_buffer<float> input(rows * cols);
  for (std::size_t i = 0; i < rows * cols; ++i) {
    input[i] = static_cast<float>(static_cast<int>(i % 31) - 15) * 128.0F;
  }

  owning_buffer<std::uint8_t> q_scalar(rows * cols);
  owning_buffer<std::uint8_t> q_vec(rows * cols);
  owning_buffer<float> scales_row(rows);
  owning_buffer<float> scales_blk(rows * 2);
  owning_buffer<float> deq_scalar(rows * cols);
  owning_buffer<float> deq_vec(rows * cols);

  const auto in_v =
      *contiguous_matrix_view<const float>::create(input.span(), rows, cols);
  const auto q_s_v =
      *contiguous_matrix_view<std::uint8_t>::create(q_scalar.span(), rows, cols);
  const auto q_v_v =
      *contiguous_matrix_view<std::uint8_t>::create(q_vec.span(), rows, cols);
  const auto d_s_v =
      *contiguous_matrix_view<float>::create(deq_scalar.span(), rows, cols);
  const auto d_v_v =
      *contiguous_matrix_view<float>::create(deq_vec.span(), rows, cols);

  // Per-row sequential + vectorized_sequential (tests NEON scalar fallback)
  const auto r1 =
      tilecpp::quantize_rows<e5m2, per_row_scale<e5m2>, tilecpp::sequential>(
          in_v, q_s_v, scales_row.span());
  CHECK(r1.has_value());
  const auto r2 =
      tilecpp::quantize_rows<e5m2, per_row_scale<e5m2>,
                             tilecpp::vectorized_sequential>(
          in_v, q_v_v, scales_row.span());
  CHECK(r2.has_value());
  for (std::size_t i = 0; i < rows * cols; ++i) {
    CHECK(q_scalar[i] == q_vec[i]);
  }

  // Per-block-32 round-trip
  const auto r3 =
      tilecpp::quantize_rows<e5m2, per_block_scale<e5m2, 32>,
                             tilecpp::sequential>(in_v, q_s_v,
                                                  scales_blk.span());
  CHECK(r3.has_value());
  const auto q_const = *contiguous_matrix_view<const std::uint8_t>::create(
      q_scalar.span(), rows, cols);
  const auto r4 =
      tilecpp::dequantize_rows<e5m2, per_block_scale<e5m2, 32>,
                               tilecpp::sequential>(q_const, scales_blk.span(),
                                                    d_s_v);
  CHECK(r4.has_value());
  const auto r5 =
      tilecpp::dequantize_rows<e5m2, per_block_scale<e5m2, 32>,
                               tilecpp::vectorized_sequential>(
          q_const, scales_blk.span(), d_v_v);
  CHECK(r5.has_value());
  for (std::size_t i = 0; i < rows * cols; ++i) {
    CHECK(std::bit_cast<std::uint32_t>(deq_scalar[i]) ==
          std::bit_cast<std::uint32_t>(deq_vec[i]));
  }
}

}  // namespace
