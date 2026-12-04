#pragma once

/// Shared helpers for the asynchronous batch tests.

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "test_harness.hpp"
#include "tilecpp/tilecpp.hpp"

namespace tilecpp_async_test {

namespace async = tilecpp::async;
using tilecpp::e4m3fn;
using tilecpp::matrix_view;

/// Fills a batch with a deterministic mix of finite values and special values.
///
/// The pattern depends only on the seed and logical position, so every mode and
/// every backend receives identical input. Special values exercise the
/// documented scale rule (finite values only) without influencing it.
template <class Policy>
[[nodiscard]] async::batch<Policy> make_batch(std::size_t rows,
                                              std::size_t columns,
                                              std::uint32_t seed) {
  auto created = async::batch<Policy>::create(rows, columns);
  CHECK_MSG(created.has_value(), "batch::create failed: ",
            created.has_value() ? "" : tilecpp::format(created.error()));
  async::batch<Policy> value = std::move(*created);
  auto view = value.input();
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t column = 0; column < columns; ++column) {
      const std::uint32_t mixed =
          static_cast<std::uint32_t>(row * 131U + column * 17U + seed * 977U);
      float element =
          static_cast<float>(static_cast<std::int32_t>(mixed % 2001U) - 1000) /
          37.25F;
      switch (mixed % 29U) {
        case 3:
          element = 0.0F;
          break;
        case 5:
          element = std::numeric_limits<float>::quiet_NaN();
          break;
        case 7:
          element = std::numeric_limits<float>::infinity();
          break;
        case 11:
          element = -std::numeric_limits<float>::infinity();
          break;
        case 13:
          element = std::numeric_limits<float>::denorm_min();
          break;
        case 17:
          element = 448.0F;
          break;
        case 19:
          element = -448.0F;
          break;
        default:
          break;
      }
      view(row, column) = element;
    }
  }
  return value;
}

struct reference_result {
  std::vector<std::uint8_t> bytes;
  std::vector<float> scales;
};

/// Whole-matrix synchronous reference for one batch.
template <class Policy, class Backend>
[[nodiscard]] reference_result reference_quantize(
    const async::batch<Policy>& value) {
  reference_result result;
  result.bytes.resize(value.element_count());
  result.scales.resize(value.scale_count());
  const auto output = CHECKED(matrix_view<std::uint8_t>::create(
      std::span<std::uint8_t>(result.bytes), value.rows(), value.columns(),
      value.columns()))
                          .value();
  CHECKED((tilecpp::quantize_rows<e4m3fn, Policy,
                                  tilecpp::sequential_execution<Backend>>(
      value.input(), output, std::span<float>(result.scales))));
  return result;
}

inline void check_matches_reference(
    const async::batch_outcome& outcome, const reference_result& reference,
    std::string_view label) {
  CHECK_MSG(outcome.is_delivered(), label, ": outcome is not delivered");
  if (!outcome.is_delivered()) {
    return;
  }
  const auto bytes = outcome.result->quantized();
  CHECK_MSG(outcome.result->scales().size() == reference.scales.size(), label,
            ": scale count mismatch");
  for (std::size_t row = 0; row < bytes.rows(); ++row) {
    for (std::size_t column = 0; column < bytes.columns(); ++column) {
      const std::size_t index = row * bytes.columns() + column;
      CHECK_MSG(bytes(row, column) == reference.bytes[index], label,
                ": byte mismatch at ", row, ",", column);
    }
  }
  for (std::size_t index = 0;
       index < std::min(reference.scales.size(),
                        outcome.result->scales().size());
       ++index) {
    CHECK_MSG(std::bit_cast<std::uint32_t>(outcome.result->scales()[index]) ==
                  std::bit_cast<std::uint32_t>(reference.scales[index]),
              label, ": scale mismatch at ", index);
  }
}

/// Builds a batch vector without copying: `batch` is move-only, so a braced
/// initializer list (which requires copy) cannot be used at call sites.
template <class Policy>
[[nodiscard]] std::vector<async::batch<Policy>> make_batch_vector() {
  return {};
}

template <class Policy>
[[nodiscard]] std::vector<async::batch<Policy>> make_batch_vector(
    async::batch<Policy> first) {
  std::vector<async::batch<Policy>> batches;
  batches.push_back(std::move(first));
  return batches;
}

}  // namespace tilecpp_async_test
