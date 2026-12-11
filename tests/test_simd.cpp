#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "test_harness.hpp"
#include "tilecpp/tilecpp.hpp"

namespace {

using tilecpp::e4m3fn;
using tilecpp::matrix_view;
using tilecpp::owning_buffer;
using tilecpp::per_block_scale;
using tilecpp::per_row_scale;
using tilecpp::sequential;

template <class T>
[[nodiscard]] matrix_view<T> make_view(std::span<T> storage,
                                       std::size_t rows,
                                       std::size_t columns,
                                       std::size_t stride) {
  return CHECKED(matrix_view<T>::create(storage, rows, columns, stride)).value();
}

#if defined(__aarch64__)

[[nodiscard]] std::uint32_t to_bits(float value) {
  return std::bit_cast<std::uint32_t>(value);
}

[[nodiscard]] float bits_to_float(std::uint32_t bits) {
  return std::bit_cast<float>(bits);
}

static_assert(tilecpp::native_simd_available);
static_assert(tilecpp::lookup_decodable_policy<tilecpp::e4m3fn>);
static_assert(tilecpp::lookup_decodable_policy<tilecpp::e5m2>);
static_assert(tilecpp::execution_policy<tilecpp::sequential_neon>);
static_assert(
    tilecpp::conversion_backend<tilecpp::neon_backend, e4m3fn,
                                per_row_scale<e4m3fn>>);
static_assert(
    tilecpp::conversion_backend<tilecpp::neon_backend, e4m3fn,
                                per_block_scale<e4m3fn, 32>>);
static_assert(std::is_same_v<tilecpp::vectorized_sequential,
                             tilecpp::sequential_neon>);

/// Deterministic, deliberately mixed test values (finite extremes and
/// non-finite values included).
[[nodiscard]] float next_value(std::mt19937_64& rng) {
  switch (rng() % 12U) {
    case 0:
      return 0.0F;
    case 1:
      return -0.0F;
    case 2:
      return std::numeric_limits<float>::quiet_NaN();
    case 3:
      return std::numeric_limits<float>::infinity();
    case 4:
      return -std::numeric_limits<float>::infinity();
    case 5:
      return std::numeric_limits<float>::denorm_min();
    case 6: {
      const bool negative = (rng() & 1U) != 0;
      return negative ? -448.0F : 448.0F;
    }
    case 7: {
      const bool negative = (rng() & 1U) != 0;
      return negative ? -1.0e30F : 1.0e30F;
    }
    case 8:
      // Arbitrary bit patterns, including NaNs and infinities.
      return bits_to_float(static_cast<std::uint32_t>(rng()));
    default: {
      const auto whole = static_cast<std::int32_t>(rng() % 2000001U);
      const float scaled = static_cast<float>(whole) / 1000.0F;
      return scaled;
    }
  }
}

[[nodiscard]] bool same_float(float actual, float expected) {
  if (std::isnan(expected)) {
    return std::isnan(actual);
  }
  return to_bits(actual) == to_bits(expected);
}

/// Runs both backends over one matrix shape and checks bit-identical output,
/// including scale values and untouched padding.
template <class ScalePolicy>
void check_kernel_differential(std::size_t rows, std::size_t columns,
                               std::size_t input_stride,
                               std::size_t output_stride,
                               std::size_t input_offset,
                               std::size_t output_offset,
                               std::uint64_t seed) {
  constexpr std::uint8_t output_padding = 0xA5U;
  constexpr float dequantized_padding = -12345.0F;
  std::mt19937_64 rng(seed);

  const std::size_t input_elements = input_offset + rows * input_stride;
  owning_buffer<float> input_storage(input_elements);
  for (auto& value : input_storage.span()) {
    value = 1.0e20F;
  }
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t column = 0; column < columns; ++column) {
      input_storage[input_offset + row * input_stride + column] =
          next_value(rng);
    }
  }
  const auto input = make_view<const float>(
      input_storage.span().subspan(input_offset, rows * input_stride), rows,
      columns, input_stride);

  const std::size_t output_elements = output_offset + rows * output_stride;
  owning_buffer<std::uint8_t> scalar_bytes(output_elements);
  owning_buffer<std::uint8_t> neon_bytes(output_elements);
  for (auto& byte : scalar_bytes.span()) {
    byte = output_padding;
  }
  for (auto& byte : neon_bytes.span()) {
    byte = output_padding;
  }
  const auto scalar_output = make_view<std::uint8_t>(
      scalar_bytes.span().subspan(output_offset, rows * output_stride), rows,
      columns, output_stride);
  const auto neon_output = make_view<std::uint8_t>(
      neon_bytes.span().subspan(output_offset, rows * output_stride), rows,
      columns, output_stride);

  const std::size_t blocks = ScalePolicy::block_count(columns);
  owning_buffer<float> scalar_scales(rows * blocks);
  owning_buffer<float> neon_scales(rows * blocks);
  CHECKED((tilecpp::quantize_rows<e4m3fn, ScalePolicy, sequential>(
      input, scalar_output, scalar_scales.span())));
  CHECKED((tilecpp::quantize_rows<e4m3fn, ScalePolicy, tilecpp::sequential_neon>(
      input, neon_output, neon_scales.span())));

  for (std::size_t index = 0; index < scalar_scales.size(); ++index) {
    CHECK_MSG(to_bits(scalar_scales[index]) == to_bits(neon_scales[index]),
              "scale mismatch at index ", index, " for shape ", rows, "x",
              columns);
  }
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t column = 0; column < columns; ++column) {
      const std::size_t index = row * output_stride + column;
      CHECK_MSG(scalar_bytes[output_offset + index] ==
                    neon_bytes[output_offset + index],
                "quantized byte mismatch at row ", row, " column ", column,
                " for shape ", rows, "x", columns);
    }
    for (std::size_t column = columns; column < output_stride; ++column) {
      CHECK_MSG(neon_bytes[output_offset + row * output_stride + column] ==
                    output_padding,
                "NEON quantization overwrote output padding at row ", row,
                " column ", column);
    }
  }

  owning_buffer<float> scalar_restored(output_elements);
  owning_buffer<float> neon_restored(output_elements);
  for (auto& value : scalar_restored.span()) {
    value = dequantized_padding;
  }
  for (auto& value : neon_restored.span()) {
    value = dequantized_padding;
  }
  const auto scalar_floats = make_view<float>(
      scalar_restored.span().subspan(output_offset, rows * output_stride), rows,
      columns, output_stride);
  const auto neon_floats = make_view<float>(
      neon_restored.span().subspan(output_offset, rows * output_stride), rows,
      columns, output_stride);
  CHECKED((tilecpp::dequantize_rows<e4m3fn, ScalePolicy, sequential>(
      scalar_output, scalar_scales.span(), scalar_floats)));
  CHECKED(
      (tilecpp::dequantize_rows<e4m3fn, ScalePolicy, tilecpp::sequential_neon>(
          neon_output, neon_scales.span(), neon_floats)));

  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t column = 0; column < columns; ++column) {
      const std::size_t index = row * output_stride + column;
      CHECK_MSG(
          same_float(neon_restored[output_offset + index],
                     scalar_restored[output_offset + index]),
          "dequantized mismatch at row ", row, " column ", column,
          " for shape ", rows, "x", columns);
    }
    for (std::size_t column = columns; column < output_stride; ++column) {
      CHECK_MSG(neon_restored[output_offset + row * output_stride + column] ==
                    dequantized_padding,
                "NEON dequantization overwrote output padding at row ", row,
                " column ", column);
    }
  }
}

/// Unit scale policy: leaves normalized values equal to the input so the kernel
/// acts as the raw numerical conversion.  Used to check against the committed
/// Python reference vectors.
template <class NumericalPolicy>
struct unit_scale_policy {
  static constexpr std::string_view name = "unit";
  static constexpr bool uses_max_abs_reduction = false;

  [[nodiscard]] static constexpr std::size_t block_count(
      std::size_t columns) noexcept {
    return columns == 0 ? 0 : 1;
  }
  [[nodiscard]] static constexpr std::size_t block_extent(
      std::size_t columns) noexcept {
    return columns;
  }
  [[nodiscard]] static float compute(std::span<const float>) noexcept {
    return 1.0F;
  }
};

[[nodiscard]] std::string data_file(const char* name) {
  return std::string(TILECPP_TEST_DATA_DIR) + "/" + name;
}

[[nodiscard]] std::vector<std::string> read_non_comment_lines(
    const std::string& path) {
  std::ifstream file(path);
  CHECK_MSG(file.is_open(), "cannot open reference vector file ", path);
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(file, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty() || line.front() == '#') {
      continue;
    }
    lines.push_back(line);
  }
  return lines;
}

[[nodiscard]] std::vector<std::string> tokens_of(const std::string& line) {
  std::istringstream stream(line);
  std::vector<std::string> tokens;
  std::string token;
  while (stream >> token) {
    tokens.push_back(token);
  }
  return tokens;
}

[[nodiscard]] std::uint32_t parse_hex32(const std::string& token) {
  return static_cast<std::uint32_t>(std::stoul(token, nullptr, 16));
}

// ---------------------------------------------------------------------------
// Numerical conversion: NEON versus scalar and versus the Python reference
// ---------------------------------------------------------------------------

TILECPP_TEST(simd_encode_matches_python_reference_vectors) {
  const auto lines = read_non_comment_lines(data_file("fp8_encode.tsv"));
  CHECK(lines.size() > 1000U);
  std::vector<float> values;
  std::vector<std::uint8_t> expected;
  values.reserve(lines.size());
  expected.reserve(lines.size());
  for (const auto& line : lines) {
    const auto tokens = tokens_of(line);
    CHECK(tokens.size() == 2U);
    values.push_back(bits_to_float(parse_hex32(tokens[0])));
    expected.push_back(
        static_cast<std::uint8_t>(std::stoul(tokens[1], nullptr, 16)));
  }

  const std::size_t count = values.size();
  owning_buffer<float> input_storage(count);
  for (std::size_t index = 0; index < count; ++index) {
    input_storage[index] = values[index];
  }
  const auto input =
      make_view<const float>(input_storage.span(), 1, count, count);
  owning_buffer<std::uint8_t> neon_storage(count);
  const auto neon_output =
      make_view<std::uint8_t>(neon_storage.span(), 1, count, count);
  owning_buffer<float> scales(1);
  CHECKED((tilecpp::quantize_rows<e4m3fn, unit_scale_policy<e4m3fn>,
                                   tilecpp::sequential_neon>(
      input, neon_output, scales.span())));
  CHECK(scales[0] == 1.0F);
  for (std::size_t index = 0; index < count; ++index) {
    CHECK_MSG(neon_storage[index] == expected[index],
              "NEON encode mismatch for reference vector ", index, " (bits ",
              to_bits(values[index]), ")");
  }
}

TILECPP_TEST(simd_decode_matches_python_reference_vectors) {
  const auto lines = read_non_comment_lines(data_file("fp8_decode.tsv"));
  CHECK(lines.size() == 256U);
  std::vector<std::uint8_t> codes;
  std::vector<float> expected;
  codes.reserve(lines.size());
  expected.reserve(lines.size());
  for (const auto& line : lines) {
    const auto tokens = tokens_of(line);
    CHECK(tokens.size() == 2U);
    codes.push_back(
        static_cast<std::uint8_t>(std::stoul(tokens[0], nullptr, 16)));
    expected.push_back(tokens[1] == "nan"
                           ? std::numeric_limits<float>::quiet_NaN()
                           : bits_to_float(parse_hex32(tokens[1])));
  }

  const std::size_t count = codes.size();
  owning_buffer<std::uint8_t> input_storage(count);
  for (std::size_t index = 0; index < count; ++index) {
    input_storage[index] = codes[index];
  }
  const auto input = make_view<const std::uint8_t>(input_storage.span(), 1,
                                                   count, count);
  owning_buffer<float> output_storage(count);
  const auto output =
      make_view<float>(output_storage.span(), 1, count, count);
  const float unit_scale = 1.0F;
  CHECKED((tilecpp::dequantize_rows<e4m3fn, per_row_scale<e4m3fn>,
                                     tilecpp::sequential_neon>(
      input, std::span<const float>(&unit_scale, 1), output)));
  for (std::size_t index = 0; index < count; ++index) {
    CHECK_MSG(same_float(output_storage[index], expected[index]),
              "NEON decode mismatch for byte ", index);
  }
}

TILECPP_TEST(simd_raw_encode_matches_scalar) {
  constexpr std::size_t count = 8U * 131072U + 3U;  // exercises the tail path
  std::mt19937_64 rng(20261204);
  std::vector<float> values(count);
  for (auto& value : values) {
    value = next_value(rng);
  }
  std::vector<std::uint8_t> neon_codes(count);
  tilecpp::detail::neon::encode_e4m3_block(values, neon_codes);

  std::size_t mismatches = 0;
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint8_t expected = e4m3fn::encode(values[index]);
    if (neon_codes[index] != expected) {
      if (mismatches < 5) {
        CHECK_MSG(false, "NEON raw encode mismatch at ", index, " bits ",
                  to_bits(values[index]), " expected ",
                  static_cast<int>(expected), " got ",
                  static_cast<int>(neon_codes[index]));
      }
      ++mismatches;
    }
  }
  CHECK_MSG(mismatches == 0, mismatches, " NEON encode mismatches over ", count,
            " values");
}

TILECPP_TEST(simd_raw_decode_matches_scalar) {
  // Every byte pattern repeated, with a length that exercises the tail path.
  constexpr std::size_t repetitions = 37;
  constexpr std::size_t count = 256U * repetitions + 5U;
  std::vector<std::uint8_t> codes(count);
  for (std::size_t index = 0; index < count; ++index) {
    codes[index] = static_cast<std::uint8_t>(index % 256U);
  }
  std::vector<float> decoded(count);
  tilecpp::detail::neon::decode_e4m3_block(codes, decoded);
  for (std::size_t index = 0; index < count; ++index) {
    const float expected = e4m3fn::decode(codes[index]);
    CHECK_MSG(same_float(decoded[index], expected),
              "NEON raw decode mismatch at ", index, " byte ",
              static_cast<int>(codes[index]));
  }
}

TILECPP_TEST(simd_dequantize_matches_scalar_for_every_byte_and_scale) {
  std::mt19937_64 rng(777);
  std::vector<float> scales = {
      1.0F,
      static_cast<float>(1.0 / 448.0),
      448.0F,
      std::numeric_limits<float>::denorm_min(),
      1.0e-30F,
      std::numeric_limits<float>::max(),
      3.1415927F,
      -0.0F + 1.0F,
  };
  for (int i = 0; i < 100; ++i) {
    // Positive normal scales (exponent 1..254), so finite and non-zero.
    const std::uint32_t exponent =
        1U + static_cast<std::uint32_t>(rng() % 254U);
    const std::uint32_t bits =
        (exponent << 23U) | (static_cast<std::uint32_t>(rng()) & 0x007FFFFFU);
    scales.push_back(bits_to_float(bits));
  }

  constexpr std::size_t columns = 256;
  owning_buffer<std::uint8_t> input_storage(columns);
  for (std::size_t index = 0; index < columns; ++index) {
    input_storage[index] = static_cast<std::uint8_t>(index);
  }
  const auto input = make_view<const std::uint8_t>(input_storage.span(), 1,
                                                   columns, columns);
  for (const float scale : scales) {
    owning_buffer<float> scalar_output(columns);
    owning_buffer<float> neon_output(columns);
    const auto scalar_view =
        make_view<float>(scalar_output.span(), 1, columns, columns);
    const auto neon_view =
        make_view<float>(neon_output.span(), 1, columns, columns);
    const std::span<const float> scale_span(&scale, 1);
    CHECKED((tilecpp::dequantize_rows<e4m3fn, per_row_scale<e4m3fn>,
                                       sequential>(input, scale_span,
                                                   scalar_view)));
    CHECKED((tilecpp::dequantize_rows<e4m3fn, per_row_scale<e4m3fn>,
                                       tilecpp::sequential_neon>(
        input, scale_span, neon_view)));
    for (std::size_t index = 0; index < columns; ++index) {
      CHECK_MSG(same_float(neon_output[index], scalar_output[index]),
                "NEON dequantize mismatch for byte ", index, " scale bits ",
                to_bits(scale));
    }
  }
}

TILECPP_TEST(simd_scale_reduction_matches_policy) {
  std::mt19937_64 rng(31415926);
  for (std::size_t length = 0; length <= 40; ++length) {
    std::vector<float> values(length);
    for (auto& value : values) {
      value = next_value(rng);
    }
    const float scalar_scale =
        per_row_scale<e4m3fn>::compute(values);
    const float neon_scale =
        tilecpp::neon_backend::segment_scale<e4m3fn,
                                             per_row_scale<e4m3fn>>(values);
    CHECK_MSG(to_bits(neon_scale) == to_bits(scalar_scale),
              "scale reduction mismatch for length ", length);
    CHECK_MSG(to_bits(tilecpp::detail::neon::max_abs_finite(values)) ==
                  to_bits(tilecpp::detail::max_abs_finite(values)),
              "max-abs mismatch for length ", length);
  }
  for (int trial = 0; trial < 100; ++trial) {
    const std::size_t length = static_cast<std::size_t>(rng() % 1000U);
    std::vector<float> values(length);
    for (auto& value : values) {
      value = next_value(rng);
    }
    const float neon_block_scale =
        tilecpp::neon_backend::segment_scale<
            e4m3fn, per_block_scale<e4m3fn, 64>>(values);
    const float scalar_block_scale =
        per_block_scale<e4m3fn, 64>::compute(values);
    CHECK_MSG(to_bits(neon_block_scale) == to_bits(scalar_block_scale),
              "scale reduction mismatch for random length ", length);
  }
}

// ---------------------------------------------------------------------------
// Full-kernel differential tests
// ---------------------------------------------------------------------------

TILECPP_TEST(simd_per_row_kernel_matches_scalar) {
  constexpr std::size_t shapes[][2] = {
      {1, 1}, {1, 7}, {1, 8}, {1, 9}, {2, 3},
      {3, 5}, {5, 17}, {9, 131}, {17, 32},
  };
  std::uint64_t seed = 1234;
  for (const auto& shape : shapes) {
    const std::size_t rows = shape[0];
    const std::size_t columns = shape[1];
    for (const std::size_t extra : {0U, 1U, 3U, 5U}) {
      const std::size_t input_stride = columns + extra;
      const std::size_t output_stride = columns + extra + 2U;
      for (const std::size_t input_offset : {0U, 1U, 2U, 3U}) {
        const std::size_t output_offset = (input_offset * 3U) % 5U;
        check_kernel_differential<per_row_scale<e4m3fn>>(
            rows, columns, input_stride, output_stride, input_offset,
            output_offset, seed++);
      }
    }
  }
}

template <std::size_t Extent>
void check_block_shapes(std::uint64_t& seed) {
  constexpr std::size_t shapes[][2] = {
      {1, 1}, {1, 7}, {2, 9}, {5, 17}, {9, 131}, {17, 32},
  };
  for (const auto& shape : shapes) {
    const std::size_t rows = shape[0];
    const std::size_t columns = shape[1];
    for (const std::size_t extra : {0U, 2U, 5U}) {
      const std::size_t input_stride = columns + extra;
      const std::size_t output_stride = columns + extra + 1U;
      for (const std::size_t input_offset : {0U, 1U, 3U}) {
        const std::size_t output_offset = (input_offset * 2U + 1U) % 4U;
        check_kernel_differential<per_block_scale<e4m3fn, Extent>>(
            rows, columns, input_stride, output_stride, input_offset,
            output_offset, seed++);
      }
    }
  }
}

TILECPP_TEST(simd_per_block_kernel_matches_scalar) {
  std::uint64_t seed = 555000;
  check_block_shapes<1>(seed);
  check_block_shapes<2>(seed);
  check_block_shapes<3>(seed);
  check_block_shapes<4>(seed);
  check_block_shapes<7>(seed);
  check_block_shapes<8>(seed);
  check_block_shapes<9>(seed);
  check_block_shapes<16>(seed);
  check_block_shapes<32>(seed);
  check_block_shapes<64>(seed);
  check_block_shapes<128>(seed);
  check_block_shapes<1000>(seed);
}

TILECPP_TEST(simd_empty_shapes_succeed) {
  const std::span<float> empty_floats;
  const std::span<std::uint8_t> empty_bytes;
  const std::span<float> no_scales;
  const auto empty_input = make_view<const float>(empty_floats, 0, 0, 0);
  const auto empty_output = make_view<std::uint8_t>(empty_bytes, 0, 0, 0);
  CHECKED((tilecpp::quantize_rows<e4m3fn, per_row_scale<e4m3fn>,
                                   tilecpp::sequential_neon>(
      empty_input, empty_output, no_scales)));

  const auto zero_columns_input = make_view<const float>(empty_floats, 3, 0, 0);
  const auto zero_columns_output =
      make_view<std::uint8_t>(empty_bytes, 3, 0, 0);
  CHECKED((tilecpp::quantize_rows<e4m3fn, per_row_scale<e4m3fn>,
                                   tilecpp::sequential_neon>(
      zero_columns_input, zero_columns_output, no_scales)));

  owning_buffer<float> one_scale(1);
  CHECK_ERROR((tilecpp::quantize_rows<e4m3fn, per_row_scale<e4m3fn>,
                                       tilecpp::sequential_neon>(
                  zero_columns_input, zero_columns_output, one_scale.span())),
              tilecpp::error_code::invalid_dimensions);
}

TILECPP_TEST(simd_contract_holds_for_custom_scale_policy) {
  // A custom scale policy without the max-abs tag must go through its own
  // compute on the NEON backend; the kernel must still match the scalar one.
  check_kernel_differential<unit_scale_policy<e4m3fn>>(
      4, 19, 21, 23, 1, 2, 424242);
}

#ifdef TILECPP_SIMD_EXHAUSTIVE
TILECPP_TEST(simd_exhaustive_encode_all_float32_patterns) {
  std::vector<float> values(8);
  std::vector<std::uint8_t> codes(8);
  std::size_t mismatches = 0;
  constexpr std::uint64_t limit = 1ULL << 32U;
  for (std::uint64_t base = 0; base < limit; base += 8U) {
    for (std::size_t index = 0; index < 8; ++index) {
      values[index] = bits_to_float(
          static_cast<std::uint32_t>(base + static_cast<std::uint64_t>(index)));
    }
    tilecpp::detail::neon::encode_e4m3_block(values, codes);
    for (std::size_t index = 0; index < 8; ++index) {
      if (codes[index] != e4m3fn::encode(values[index])) {
        ++mismatches;
      }
    }
  }
  CHECK_MSG(mismatches == 0, mismatches,
            " NEON encode mismatches over all 2^32 float32 patterns");
}
#endif  // TILECPP_SIMD_EXHAUSTIVE

#else

static_assert(!tilecpp::native_simd_available);
static_assert(std::is_same_v<tilecpp::vectorized_sequential,
                             tilecpp::sequential>);

TILECPP_TEST(simd_uses_scalar_fallback_without_aarch64) {
  // The portable vectorized alias must remain usable on this architecture.
  owning_buffer<float> input_storage(2);
  input_storage[0] = 1.0F;
  input_storage[1] = -2.0F;
  const auto input =
      make_view<const float>(input_storage.span(), 1, 2, 2);
  owning_buffer<std::uint8_t> output_storage(2);
  const auto output =
      make_view<std::uint8_t>(output_storage.span(), 1, 2, 2);
  owning_buffer<float> scales(1);
  CHECKED((tilecpp::quantize_rows<e4m3fn, per_row_scale<e4m3fn>,
                                   tilecpp::vectorized_sequential>(
      input, output, scales.span())));
  CHECK(output_storage[0] == 0x76U);
  CHECK(output_storage[1] == 0xFEU);
}

#endif  // defined(__aarch64__)

}  // namespace
