#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "test_harness.hpp"
#include "tilecpp/tilecpp.hpp"

namespace {

using tilecpp::e4m3fn;
using tilecpp::error_code;
using tilecpp::matrix_view;
using tilecpp::owning_buffer;
using tilecpp::per_block_scale;
using tilecpp::per_row_scale;

static_assert(tilecpp::scale_policy<per_block_scale<e4m3fn>, e4m3fn>);
static_assert(tilecpp::scale_policy<per_block_scale<e4m3fn, 1>, e4m3fn>);
static_assert(tilecpp::scale_policy<per_block_scale<e4m3fn, 4096>, e4m3fn>);
static_assert(tilecpp::max_abs_scale_policy<per_block_scale<e4m3fn, 32>>);
static_assert(tilecpp::max_abs_scale_policy<per_row_scale<e4m3fn>>);

template <class T>
[[nodiscard]] matrix_view<T> make_view(std::span<T> storage,
                                       std::size_t rows,
                                       std::size_t columns,
                                       std::size_t stride) {
  return CHECKED(matrix_view<T>::create(storage, rows, columns, stride)).value();
}

[[nodiscard]] std::uint32_t to_bits(float value) {
  return std::bit_cast<std::uint32_t>(value);
}

[[nodiscard]] float bits_to_float(std::uint32_t bits) {
  return std::bit_cast<float>(bits);
}

/// Documented quantization rule for one value with a known scale.
[[nodiscard]] std::uint8_t expected_code(float value, float scale) {
  if (std::isnan(value) || std::isinf(value)) {
    return e4m3fn::canonical_nan;
  }
  const float normalized = static_cast<float>(
      static_cast<double>(value) / static_cast<double>(scale));
  return e4m3fn::encode(normalized);
}

// ---------------------------------------------------------------------------
// Layout contract
// ---------------------------------------------------------------------------

template <std::size_t Extent>
void check_layout_contract() {
  constexpr std::size_t columns_to_check[] = {
      0,  1,  2,  3,   4,   5,   7,   8,   9,    15,   16,
      17, 31, 32, 33,  63,  64,  65,  127, 128,  129,  255,
      256, 257, 1000, 1001, 4096};
  for (const std::size_t columns : columns_to_check) {
    const std::size_t blocks = per_block_scale<e4m3fn, Extent>::block_count(columns);
    CHECK_MSG(
        (per_block_scale<e4m3fn, Extent>::block_extent(columns) == Extent),
        "extent must be constant");
    if (columns == 0) {
      CHECK_MSG(blocks == 0, "empty rows require zero blocks");
      continue;
    }
    CHECK_MSG(blocks == 1 + (columns - 1) / Extent,
              "block count must equal ceil(columns/extent)");
    // Segments tile [0, columns) with lengths in [1, Extent].
    std::size_t covered = 0;
    for (std::size_t block = 0; block < blocks; ++block) {
      const std::size_t begin = block * Extent;
      const std::size_t length = columns - begin < Extent ? columns - begin : Extent;
      CHECK_MSG(length >= 1 && length <= Extent, "bad segment length");
      covered += length;
    }
    CHECK_MSG(covered == columns, "segments must cover every column exactly once");
  }
}

TILECPP_TEST(block_policy_layout_contract) {
  check_layout_contract<1>();
  check_layout_contract<2>();
  check_layout_contract<3>();
  check_layout_contract<4>();
  check_layout_contract<5>();
  check_layout_contract<7>();
  check_layout_contract<8>();
  check_layout_contract<16>();
  check_layout_contract<32>();
  check_layout_contract<64>();
  check_layout_contract<128>();
  check_layout_contract<1000>();
}

// ---------------------------------------------------------------------------
// Scale values
// ---------------------------------------------------------------------------

TILECPP_TEST(block_scale_values) {
  const float unit = static_cast<float>(2.0 / 448.0);
  {
    const float values[] = {1.0F, -2.0F, 0.5F};
    CHECK((per_block_scale<e4m3fn, 4>::compute(values) == unit));
  }
  {
    const float values[] = {0.0F, -0.0F, 0.0F};
    CHECK((per_block_scale<e4m3fn, 4>::compute(values) == 1.0F));
  }
  {
    const float values[] = {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()};
    CHECK((per_block_scale<e4m3fn, 4>::compute(values) == 1.0F));
  }
  {
    // Non-finite values do not participate; the finite maximum wins.
    const float values[] = {std::numeric_limits<float>::quiet_NaN(), -3.0F,
                            std::numeric_limits<float>::infinity(), 1.0F};
    CHECK((per_block_scale<e4m3fn, 4>::compute(values) ==
           static_cast<float>(3.0 / 448.0)));
  }
  {
    // A denormal segment clamps an underflowing scale to the smallest float.
    const float values[] = {std::numeric_limits<float>::denorm_min()};
    CHECK((per_block_scale<e4m3fn, 1>::compute(values) ==
           std::numeric_limits<float>::denorm_min()));
  }
  {
    // The segment rule is the same as the per-row rule.
    const float values[] = {1.0F, -2.0F, 0.5F, 1.0e-3F};
    CHECK((per_block_scale<e4m3fn, 2>::compute(values) ==
           per_row_scale<e4m3fn>::compute(values)));
    CHECK((per_block_scale<e4m3fn, 7>::compute(values) ==
           per_row_scale<e4m3fn>::compute(values)));
  }
}

// ---------------------------------------------------------------------------
// Kernel behavior
// ---------------------------------------------------------------------------

TILECPP_TEST(block_quantize_hand_case) {
  constexpr std::size_t rows = 1;
  constexpr std::size_t columns = 8;
  constexpr std::size_t extent = 4;
  constexpr std::size_t blocks = 2;

  owning_buffer<float> input_storage(columns);
  const float input_values[columns] = {1.0F, -2.0F, 0.5F, 0.0F,
                                       0.25F, 0.125F, -0.5F, 4.0F};
  for (std::size_t index = 0; index < columns; ++index) {
    input_storage[index] = input_values[index];
  }
  const auto input =
      make_view<const float>(input_storage.span(), rows, columns, columns);

  owning_buffer<std::uint8_t> output_storage(columns);
  const auto output =
      make_view<std::uint8_t>(output_storage.span(), rows, columns, columns);
  owning_buffer<float> scales(rows * blocks);
  CHECKED((tilecpp::quantize_rows<e4m3fn, per_block_scale<e4m3fn, extent>>(
      input, output, scales.span())));

  const float first_scale = static_cast<float>(2.0 / 448.0);
  const float second_scale = static_cast<float>(4.0 / 448.0);
  CHECK(to_bits(scales[0]) == to_bits(first_scale));
  CHECK(to_bits(scales[1]) == to_bits(second_scale));

  const std::uint8_t expected_codes[columns] = {
      0x76U,  // 1.0 / (2/448) = 224
      0xFEU,  // -2.0 -> -448
      0x6EU,  // 0.5 -> 112
      0x00U,  // 0.0
      0x5EU,  // 0.25 / (4/448) = 28
      0x56U,  // 0.125 -> 14
      0xE6U,  // -0.5 -> -56
      0x7EU,  // 4.0 -> 448
  };
  for (std::size_t column = 0; column < columns; ++column) {
    CHECK_MSG(output_storage[column] == expected_codes[column],
              "unexpected code at column ", column);
  }

  owning_buffer<float> restored_storage(columns);
  const auto restored =
      make_view<float>(restored_storage.span(), rows, columns, columns);
  CHECKED((tilecpp::dequantize_rows<e4m3fn, per_block_scale<e4m3fn, extent>>(
      output, scales.span(), restored)));
  const float expected_values[columns] = {1.0F, -2.0F, 0.5F, 0.0F,
                                          0.25F, 0.125F, -0.5F, 4.0F};
  for (std::size_t column = 0; column < columns; ++column) {
    CHECK_MSG(to_bits(restored_storage[column]) ==
                  to_bits(expected_values[column]),
              "unexpected dequantized value at column ", column);
  }
}

TILECPP_TEST(block_trailing_partial_and_zero_blocks) {
  constexpr std::size_t rows = 1;
  constexpr std::size_t columns = 7;
  constexpr std::size_t extent = 3;
  constexpr std::size_t blocks = 3;
  const float input_values[columns] = {1.0F,  2.0F,  3.0F,
                                       4.0F,  5.0F,  6.0F,
                                       -0.0F};
  owning_buffer<float> input_storage(columns);
  for (std::size_t index = 0; index < columns; ++index) {
    input_storage[index] = input_values[index];
  }
  const auto input =
      make_view<const float>(input_storage.span(), rows, columns, columns);
  owning_buffer<std::uint8_t> output_storage(columns);
  const auto output =
      make_view<std::uint8_t>(output_storage.span(), rows, columns, columns);
  owning_buffer<float> scales(blocks);
  CHECKED((tilecpp::quantize_rows<e4m3fn, per_block_scale<e4m3fn, extent>>(
      input, output, scales.span())));

  const float expected_scales[blocks] = {
      static_cast<float>(3.0 / 448.0),
      static_cast<float>(6.0 / 448.0),
      1.0F,  // trailing block [ -0.0 ] has no finite non-zero magnitude
  };
  for (std::size_t block = 0; block < blocks; ++block) {
    CHECK_MSG(to_bits(scales[block]) == to_bits(expected_scales[block]),
              "unexpected scale for block ", block);
  }
  // The trailing block uses scale 1, so -0.0 keeps its sign.
  CHECK(output_storage[6] == 0x80U);
  for (std::size_t column = 0; column < 6; ++column) {
    const std::size_t block = column / extent;
    CHECK_MSG(output_storage[column] ==
                  expected_code(input_values[column], expected_scales[block]),
              "unexpected code at column ", column);
  }
}

TILECPP_TEST(block_padded_strides_ignore_padding) {
  constexpr std::size_t rows = 2;
  constexpr std::size_t columns = 5;
  constexpr std::size_t extent = 2;
  constexpr std::size_t blocks = 3;
  constexpr std::size_t input_stride = 8;
  constexpr std::size_t output_stride = 9;
  constexpr float padding_value = 1.0e20F;
  constexpr std::uint8_t output_padding = 0xA5U;

  owning_buffer<float> input_storage(rows * input_stride);
  const float input_values[rows][columns] = {
      {1.0F, -2.0F, 0.5F, -0.0F, 3.0F},
      {0.25F, 0.125F, -0.5F, 4.0F, 0.0F},
  };
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t column = 0; column < input_stride; ++column) {
      input_storage[row * input_stride + column] =
          column < columns ? input_values[row][column] : padding_value;
    }
  }
  const auto input = make_view<const float>(input_storage.span(), rows, columns,
                                            input_stride);

  owning_buffer<std::uint8_t> output_storage(rows * output_stride);
  for (auto& byte : output_storage.span()) {
    byte = output_padding;
  }
  const auto output =
      make_view<std::uint8_t>(output_storage.span(), rows, columns, output_stride);

  owning_buffer<float> scales(rows * blocks);
  CHECKED((tilecpp::quantize_rows<e4m3fn, per_block_scale<e4m3fn, extent>>(
      input, output, scales.span())));

  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t block = 0; block < blocks; ++block) {
      const std::size_t begin = block * extent;
      const std::size_t length =
          columns - begin < extent ? columns - begin : extent;
      float max_abs = 0.0F;
      for (std::size_t index = 0; index < length; ++index) {
        const float value = input_values[row][begin + index];
        if (std::isfinite(value) && std::fabs(value) > max_abs) {
          max_abs = std::fabs(value);
        }
      }
      const float expected =
          max_abs == 0.0F ? 1.0F
                          : static_cast<float>(static_cast<double>(max_abs) /
                                               static_cast<double>(448.0));
      CHECK_MSG(to_bits(scales[row * blocks + block]) == to_bits(expected),
                "padding influenced a scale");
    }
    for (std::size_t column = 0; column < columns; ++column) {
      const std::size_t block = column / extent;
      CHECK_MSG(output_storage[row * output_stride + column] ==
                    expected_code(input_values[row][column],
                                  scales[row * blocks + block]),
                "unexpected code at row ", row, " column ", column);
    }
    for (std::size_t column = columns; column < output_stride; ++column) {
      CHECK_MSG(output_storage[row * output_stride + column] == output_padding,
                "output padding was overwritten at row ", row, " column ",
                column);
    }
  }
}

TILECPP_TEST(block_empty_shapes_succeed) {
  const std::span<float> empty_floats;
  const std::span<std::uint8_t> empty_bytes;
  const std::span<float> no_scales;

  const auto empty_input = make_view<const float>(empty_floats, 0, 0, 0);
  const auto empty_output = make_view<std::uint8_t>(empty_bytes, 0, 0, 0);
  CHECKED((tilecpp::quantize_rows<e4m3fn, per_block_scale<e4m3fn, 4>>(
      empty_input, empty_output, no_scales)));

  const auto zero_columns_input = make_view<const float>(empty_floats, 3, 0, 0);
  const auto zero_columns_output =
      make_view<std::uint8_t>(empty_bytes, 3, 0, 0);
  CHECKED((tilecpp::quantize_rows<e4m3fn, per_block_scale<e4m3fn, 4>>(
      zero_columns_input, zero_columns_output, no_scales)));

  owning_buffer<float> one_scale(1);
  CHECK_ERROR(
      (tilecpp::quantize_rows<e4m3fn, per_block_scale<e4m3fn, 4>>(
          zero_columns_input, zero_columns_output, one_scale.span())),
      error_code::invalid_dimensions);
}

TILECPP_TEST(block_rejects_wrong_scale_count) {
  constexpr std::size_t rows = 2;
  constexpr std::size_t columns = 10;
  constexpr std::size_t extent = 4;
  constexpr std::size_t blocks = 3;
  owning_buffer<float> input_storage(rows * columns);
  const auto input =
      make_view<const float>(input_storage.span(), rows, columns, columns);
  owning_buffer<std::uint8_t> output_storage(rows * columns);
  const auto output =
      make_view<std::uint8_t>(output_storage.span(), rows, columns, columns);

  owning_buffer<float> too_few(rows * blocks - 1);
  CHECK_ERROR(
      (tilecpp::quantize_rows<e4m3fn, per_block_scale<e4m3fn, extent>>(
          input, output, too_few.span())),
      error_code::invalid_dimensions);

  owning_buffer<float> too_many(rows * blocks + 1);
  CHECK_ERROR(
      (tilecpp::quantize_rows<e4m3fn, per_block_scale<e4m3fn, extent>>(
          input, output, too_many.span())),
      error_code::invalid_dimensions);
}

TILECPP_TEST(block_dequantize_rejects_invalid_later_scale) {
  constexpr std::size_t rows = 1;
  constexpr std::size_t columns = 4;
  constexpr std::size_t extent = 2;
  constexpr std::size_t blocks = 2;
  owning_buffer<std::uint8_t> input_storage(columns);
  input_storage[0] = 0x38U;
  input_storage[1] = 0x38U;
  input_storage[2] = 0x38U;
  input_storage[3] = 0x38U;
  const auto input =
      make_view<const std::uint8_t>(input_storage.span(), rows, columns, columns);
  owning_buffer<float> output_storage(rows * columns);
  const auto output =
      make_view<float>(output_storage.span(), rows, columns, columns);

  const float scales[blocks] = {1.0F, -1.0F};  // second scale is invalid
  CHECK_ERROR(
      (tilecpp::dequantize_rows<e4m3fn, per_block_scale<e4m3fn, extent>>(
          input, scales, output)),
      error_code::invalid_scale);
}

TILECPP_TEST(block_special_values) {
  constexpr std::size_t rows = 1;
  constexpr std::size_t columns = 6;
  constexpr std::size_t extent = 3;
  constexpr std::size_t blocks = 2;
  owning_buffer<float> input_storage(columns);
  input_storage[0] = std::numeric_limits<float>::quiet_NaN();
  input_storage[1] = std::numeric_limits<float>::infinity();
  input_storage[2] = -std::numeric_limits<float>::infinity();
  input_storage[3] = std::numeric_limits<float>::quiet_NaN();
  input_storage[4] = -1.0F;
  input_storage[5] = std::numeric_limits<float>::infinity();
  const auto input =
      make_view<const float>(input_storage.span(), rows, columns, columns);
  owning_buffer<std::uint8_t> output_storage(columns);
  const auto output =
      make_view<std::uint8_t>(output_storage.span(), rows, columns, columns);
  owning_buffer<float> scales(blocks);
  CHECKED((tilecpp::quantize_rows<e4m3fn, per_block_scale<e4m3fn, extent>>(
      input, output, scales.span())));

  // First block is all non-finite; second block's finite maximum is 1.0.
  CHECK(scales[0] == 1.0F);
  CHECK(scales[1] == static_cast<float>(1.0 / 448.0));
  for (std::size_t column = 0; column < columns; ++column) {
    if (column == 0 || column == 1 || column == 2 || column == 3 ||
        column == 5) {
      CHECK_MSG(output_storage[column] == e4m3fn::canonical_nan,
                "non-finite value must encode to canonical NaN at column ",
                column);
    }
  }
  // The NaN at column 3 belongs to the second block but still encodes to NaN;
  // -1.0 with scale 1/448 encodes to -448.
  CHECK(output_storage[4] == 0xFEU);
}

// ---------------------------------------------------------------------------
// Reference vectors
// ---------------------------------------------------------------------------

struct BlockVector {
  std::string name;
  std::size_t extent = 0;
  std::size_t rows = 0;
  std::size_t columns = 0;
  std::size_t input_stride = 0;
  std::size_t output_stride = 0;
  std::vector<float> input;
  std::vector<float> scales;
  std::vector<std::uint8_t> quantized;
  std::vector<float> dequantized;
};

constexpr std::uint8_t output_padding_byte = 0xA5U;
constexpr float dequantized_padding_value = -12345.0F;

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

[[nodiscard]] std::size_t parse_size(const std::string& token) {
  return static_cast<std::size_t>(std::stoul(token, nullptr, 10));
}

[[nodiscard]] std::uint32_t parse_hex32(const std::string& token) {
  return static_cast<std::uint32_t>(std::stoul(token, nullptr, 16));
}

[[nodiscard]] std::uint8_t parse_hex8(const std::string& token) {
  return static_cast<std::uint8_t>(std::stoul(token, nullptr, 16));
}

[[nodiscard]] float parse_float_token(const std::string& token) {
  if (token == "nan") {
    return std::numeric_limits<float>::quiet_NaN();
  }
  return bits_to_float(parse_hex32(token));
}

[[nodiscard]] std::vector<BlockVector> read_block_vectors() {
  const auto lines = read_non_comment_lines(data_file("quantize_block.tsv"));
  std::vector<BlockVector> vectors;
  std::size_t position = 0;

  const auto read_section = [&](const char* keyword) {
    CHECK_MSG(position < lines.size(), "missing section ", keyword);
    auto tokens = tokens_of(lines[position++]);
    CHECK_MSG(!tokens.empty() && tokens[0] == keyword, "expected section ",
              keyword);
    tokens.erase(tokens.begin());
    return tokens;
  };

  while (position < lines.size()) {
    const auto header = tokens_of(lines[position++]);
    CHECK_MSG(header.size() == 6U && header[0] == "case",
              "bad block case header at line ", position - 1);
    BlockVector vector;
    vector.extent = parse_size(header[1]);
    vector.rows = parse_size(header[2]);
    vector.columns = parse_size(header[3]);
    vector.input_stride = parse_size(header[4]);
    vector.output_stride = parse_size(header[5]);
    const std::size_t blocks = vector.extent == 0
                                   ? 0
                                   : (vector.columns == 0
                                          ? 0
                                          : 1 + (vector.columns - 1) /
                                                    vector.extent);

    const auto input_tokens = read_section("in");
    CHECK(input_tokens.size() == vector.rows * vector.input_stride);
    for (const auto& token : input_tokens) {
      vector.input.push_back(parse_float_token(token));
    }

    const auto scale_tokens = read_section("scales");
    CHECK(scale_tokens.size() == vector.rows * blocks);
    for (const auto& token : scale_tokens) {
      vector.scales.push_back(parse_float_token(token));
    }

    const auto quantized_tokens = read_section("quantized");
    CHECK(quantized_tokens.size() == vector.rows * vector.columns);
    for (const auto& token : quantized_tokens) {
      vector.quantized.push_back(parse_hex8(token));
    }

    const auto dequantized_tokens = read_section("dequantized");
    CHECK(dequantized_tokens.size() == vector.rows * vector.columns);
    for (const auto& token : dequantized_tokens) {
      vector.dequantized.push_back(parse_float_token(token));
    }

    const auto end_tokens = read_section("end");
    CHECK(end_tokens.empty());
    vectors.push_back(std::move(vector));
  }
  return vectors;
}

template <std::size_t Extent, class ExecutionPolicy>
void run_block_vector(const BlockVector& vector) {
  const std::size_t rows = vector.rows;
  const std::size_t columns = vector.columns;
  const std::size_t input_stride = vector.input_stride;
  const std::size_t output_stride = vector.output_stride;
  const std::size_t blocks = per_block_scale<e4m3fn, Extent>::block_count(columns);

  owning_buffer<float> input_storage(rows * input_stride);
  for (std::size_t index = 0; index < input_storage.size(); ++index) {
    input_storage[index] = vector.input[index];
  }
  const auto input = make_view<const float>(input_storage.span(), rows, columns,
                                            input_stride);

  owning_buffer<std::uint8_t> quantized_storage(rows * output_stride);
  for (auto& byte : quantized_storage.span()) {
    byte = output_padding_byte;
  }
  const auto quantized = make_view<std::uint8_t>(quantized_storage.span(), rows,
                                                 columns, output_stride);

  owning_buffer<float> scales(rows * blocks);
  CHECKED((tilecpp::quantize_rows<e4m3fn, per_block_scale<e4m3fn, Extent>,
                                   ExecutionPolicy>(
      input, quantized, scales.span())));

  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t block = 0; block < blocks; ++block) {
      CHECK_MSG(to_bits(scales[row * blocks + block]) ==
                    to_bits(vector.scales[row * blocks + block]),
                "scale mismatch at row ", row, " block ", block);
    }
    for (std::size_t column = 0; column < columns; ++column) {
      CHECK_MSG(quantized_storage[row * output_stride + column] ==
                    vector.quantized[row * columns + column],
                "quantized byte mismatch at row ", row, " column ", column);
    }
    for (std::size_t column = columns; column < output_stride; ++column) {
      CHECK_MSG(quantized_storage[row * output_stride + column] ==
                    output_padding_byte,
                "quantization overwrote output padding at row ", row,
                " column ", column);
    }
  }

  owning_buffer<float> restored_storage(rows * output_stride);
  for (auto& value : restored_storage.span()) {
    value = dequantized_padding_value;
  }
  const auto restored = make_view<float>(restored_storage.span(), rows, columns,
                                         output_stride);
  CHECKED((tilecpp::dequantize_rows<e4m3fn, per_block_scale<e4m3fn, Extent>,
                                     ExecutionPolicy>(
      quantized, scales.span(), restored)));

  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t column = 0; column < columns; ++column) {
      const float actual = restored_storage[row * output_stride + column];
      const float expected = vector.dequantized[row * columns + column];
      if (std::isnan(expected)) {
        CHECK_MSG(std::isnan(actual),
                  "expected NaN dequantized value at row ", row, " column ",
                  column);
      } else {
        CHECK_MSG(to_bits(actual) == to_bits(expected),
                  "dequantized mismatch at row ", row, " column ", column);
      }
    }
    for (std::size_t column = columns; column < output_stride; ++column) {
      CHECK_MSG(restored_storage[row * output_stride + column] ==
                    dequantized_padding_value,
                "dequantization overwrote output padding at row ", row,
                " column ", column);
    }
  }
}

/// Runs the scalar reference and, where compiled in, the NEON backend against
/// the same committed Python vectors.
template <std::size_t Extent>
void run_block_vector_both_backends(const BlockVector& vector) {
  run_block_vector<Extent, tilecpp::sequential>(vector);
#if defined(__aarch64__)
  run_block_vector<Extent, tilecpp::sequential_neon>(vector);
#endif
}

void dispatch_block_vector(const BlockVector& vector) {
  switch (vector.extent) {
    case 1:
      run_block_vector_both_backends<1>(vector);
      break;
    case 2:
      run_block_vector_both_backends<2>(vector);
      break;
    case 3:
      run_block_vector_both_backends<3>(vector);
      break;
    case 4:
      run_block_vector_both_backends<4>(vector);
      break;
    case 5:
      run_block_vector_both_backends<5>(vector);
      break;
    case 7:
      run_block_vector_both_backends<7>(vector);
      break;
    case 8:
      run_block_vector_both_backends<8>(vector);
      break;
    case 16:
      run_block_vector_both_backends<16>(vector);
      break;
    case 32:
      run_block_vector_both_backends<32>(vector);
      break;
    case 128:
      run_block_vector_both_backends<128>(vector);
      break;
    default:
      CHECK_MSG(false, "reference vector uses an uninstantiated block extent ",
                vector.extent);
      break;
  }
}

TILECPP_TEST(reference_quantizes_per_block_rows) {
  const auto vectors = read_block_vectors();
  CHECK(vectors.size() >= 10U);
  for (const auto& vector : vectors) {
    dispatch_block_vector(vector);
  }
}

TILECPP_TEST(block_mdspan_layout_right_matches_layout_stride) {
  constexpr std::size_t rows = 3;
  constexpr std::size_t columns = 64;
  constexpr std::size_t extent = 32;
  constexpr std::size_t blocks = 2;

  owning_buffer<float> input(rows * columns);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>(static_cast<int>(i % 29) - 14) * 0.375F;
  }

  owning_buffer<std::uint8_t> bytes_stride(rows * columns);
  owning_buffer<std::uint8_t> bytes_mdspan(rows * columns);
  owning_buffer<float> scales_stride(rows * blocks);
  owning_buffer<float> scales_mdspan(rows * blocks);
  owning_buffer<float> deq_stride(rows * columns);
  owning_buffer<float> deq_mdspan(rows * columns);

  const auto in_stride =
      make_view<const float>(input.span(), rows, columns, columns);
  const auto out_stride =
      make_view<std::uint8_t>(bytes_stride.span(), rows, columns, columns);
  const auto rest_stride =
      make_view<float>(deq_stride.span(), rows, columns, columns);

  CHECKED((tilecpp::quantize_rows<e4m3fn, per_block_scale<e4m3fn, extent>,
                                  tilecpp::vectorized_sequential>(
      in_stride, out_stride, scales_stride.span())));
  CHECKED((tilecpp::dequantize_rows<e4m3fn, per_block_scale<e4m3fn, extent>,
                                    tilecpp::vectorized_sequential>(
      out_stride, scales_stride.span(), rest_stride)));

  // Direct C++23 std::mdspan<..., std::layout_right> invocation.
  std::mdspan<const float, std::dextents<std::size_t, 2>, std::layout_right>
      in_md(input.data(), rows, columns);
  std::mdspan<std::uint8_t, std::dextents<std::size_t, 2>, std::layout_right>
      out_md(bytes_mdspan.data(), rows, columns);
  std::mdspan<const std::uint8_t, std::dextents<std::size_t, 2>,
              std::layout_right>
      out_md_const(bytes_mdspan.data(), rows, columns);
  std::mdspan<float, std::dextents<std::size_t, 2>, std::layout_right> rest_md(
      deq_mdspan.data(), rows, columns);

  CHECKED((tilecpp::quantize_rows<e4m3fn, per_block_scale<e4m3fn, extent>,
                                  tilecpp::vectorized_sequential>(
      in_md, out_md, scales_mdspan.span())));
  CHECKED((tilecpp::dequantize_rows<e4m3fn, per_block_scale<e4m3fn, extent>,
                                    tilecpp::vectorized_sequential>(
      out_md_const, scales_mdspan.span(), rest_md)));

  for (std::size_t i = 0; i < rows * blocks; ++i) {
    CHECK(to_bits(scales_stride[i]) == to_bits(scales_mdspan[i]));
  }
  for (std::size_t i = 0; i < rows * columns; ++i) {
    CHECK(bytes_stride[i] == bytes_mdspan[i]);
    CHECK(to_bits(deq_stride[i]) == to_bits(deq_mdspan[i]));
  }
}

}  // namespace
