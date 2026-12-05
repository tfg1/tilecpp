#pragma once

/// \file
/// Generic scalar quantization kernels.
///
/// Four independent axes meet here:
///  - *numerical* (`NumericalPolicy`, e.g. `e4m3fn`): value encoding/decoding;
///  - *layout* (`matrix_view`): owning storage is separate, rows may be padded;
///  - *scaling* (`ScalePolicy`): how one scale is derived from a row segment;
///  - *execution* (`ExecutionPolicy`): who runs the rows and which conversion
///    backend performs the per-segment arithmetic (`sequential` for the scalar
///    reference, `sequential_neon` for the NEON backend on AArch64).
///
/// Both kernels are row-parallel by construction: every row has disjoint
/// output bytes, scale slots and output padding.  That property is what makes
/// the same code usable by the later thread-pool execution policy.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <mdspan>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "tilecpp/error.hpp"
#include "tilecpp/execution/sequential.hpp"
#include "tilecpp/fp8/e4m3.hpp"
#include "tilecpp/matrix_view.hpp"
#include "tilecpp/quantization/scale_policy.hpp"

namespace tilecpp {

/// Compile-time contract for numerical policies.
template <class Policy>
concept numerical_policy =
    requires(float value, typename Policy::storage_type encoded) {
      typename Policy::storage_type;
      { Policy::encode(value) } -> std::same_as<typename Policy::storage_type>;
      { Policy::decode(encoded) } -> std::same_as<float>;
      { Policy::max_finite } -> std::convertible_to<float>;
      { Policy::name } -> std::convertible_to<std::string_view>;
    };

/// Compile-time contract for execution policies (see sequential.hpp).
template <class Policy>
concept execution_policy =
    requires(const Policy& policy, std::size_t rows,
             void (*function)(std::size_t)) {
      policy.for_each_row(rows, function);
    };

/// Refined concept for execution policies that statically guarantee sequential
/// row execution on the calling thread.
///
/// Kernels use this refinement to keep error state on the stack (zero heap
/// allocations) instead of allocating one error slot per row for concurrent
/// execution policies.
template <class Policy>
concept sequential_execution_policy =
    execution_policy<Policy> &&
    requires { typename std::bool_constant<Policy::is_sequential>; } &&
    Policy::is_sequential;

namespace detail {

[[nodiscard]] inline std::expected<void, error> validate_matching_shapes(
    std::size_t input_rows, std::size_t input_columns, std::size_t output_rows,
    std::size_t output_columns, std::string_view operation) {
  if (input_rows != output_rows || input_columns != output_columns) {
    return std::unexpected(error{
        error_code::invalid_dimensions,
        std::string(operation) + ": input shape " + std::to_string(input_rows) +
            "x" + std::to_string(input_columns) + " differs from output shape " +
            std::to_string(output_rows) + "x" +
            std::to_string(output_columns)});
  }
  return {};
}

/// Number of required scales, validating the scaling policy's layout.
template <class ScalePolicy>
[[nodiscard]] inline std::expected<std::size_t, error> validate_scale_layout(
    std::size_t rows, std::size_t columns, std::string_view operation) {
  const std::size_t blocks = ScalePolicy::block_count(columns);
  if (columns == 0) {
    if (blocks != 0) {
      return std::unexpected(error{
          error_code::unsupported_input,
          std::string(operation) + ": non-empty scale layout for empty rows"});
    }
    return 0;
  }

  const std::size_t extent = ScalePolicy::block_extent(columns);
  if (extent == 0) {
    return std::unexpected(error{
        error_code::unsupported_input,
        std::string(operation) + ": scale policy returned zero block extent"});
  }
  const std::size_t expected_blocks = 1 + (columns - 1) / extent;
  if (blocks != expected_blocks) {
    return std::unexpected(error{
        error_code::unsupported_input,
        std::string(operation) + ": scale policy block count " +
            std::to_string(blocks) + " does not tile " +
            std::to_string(columns) + " columns with extent " +
            std::to_string(extent)});
  }

  constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
  if (blocks != 0 && rows > max / blocks) {
    return std::unexpected(error{
        error_code::invalid_dimensions,
        std::string(operation) + ": scale count overflows size_t"});
  }
  return rows * blocks;
}

[[nodiscard]] inline bool is_valid_scale_value(float scale) noexcept {
  return (scale > 0.0F) && (scale != std::numeric_limits<float>::infinity());
}

[[nodiscard]] inline
#if defined(__clang__) || defined(__GNUC__)
    __attribute__((noinline))
#endif
    error
    make_invalid_scale_error(float scale, std::string_view operation) {
  return error{error_code::invalid_scale,
               std::string(operation) +
                   ": scale must be finite and positive, got " +
                   (std::isnan(scale) ? "NaN" : std::to_string(scale))};
}

[[nodiscard]] inline std::expected<void, error> validate_scale_value(
    float scale, std::string_view operation) {
  if (!is_valid_scale_value(scale)) [[unlikely]] {
    return std::unexpected(make_invalid_scale_error(scale, operation));
  }
  return {};
}

}  // namespace detail

/// Quantizes `input` into FP8 bytes, writing one scale per row segment.
///
/// `scales.size()` must equal `rows * ScalePolicy::block_count(columns)`
/// (for the default per-row policy: one scale per row).  Input and output must
/// have identical logical shapes; either may be padded (stride > columns), in
/// which case padding is neither read nor written.  Empty inputs succeed
/// without touching any output.
///
/// Scale factors are produced by `ScalePolicy` and every scale is validated.
/// The digitization is round-to-nearest-even with saturation; see the
/// numerical policy for special values.
///
/// \returns `std::unexpected(error)` on shape, size or scale violations.
template <class NumericalPolicy = e4m3fn,
          class ScalePolicy = per_row_scale<NumericalPolicy>,
          class ExecutionPolicy = sequential, class InT = const float,
          class InLayout = std::layout_stride,
          class OutLayout = std::layout_stride>
  requires std::same_as<std::remove_const_t<InT>, float> &&
           row_major_layout<InLayout> && row_major_layout<OutLayout> &&
           numerical_policy<NumericalPolicy> &&
           scale_policy<ScalePolicy, NumericalPolicy> &&
           execution_policy<ExecutionPolicy> &&
           conversion_backend<typename ExecutionPolicy::backend,
                              NumericalPolicy, ScalePolicy>
[[nodiscard]] std::expected<void, error> quantize_rows(
    matrix_view<InT, InLayout> input,
    matrix_view<typename NumericalPolicy::storage_type, OutLayout> output,
    std::span<float> scales, ExecutionPolicy execution = {}) {
  auto shapes = detail::validate_matching_shapes(
      input.rows(), input.columns(), output.rows(), output.columns(),
      "quantize_rows");
  if (!shapes) {
    return shapes;
  }

  auto required_scales = detail::validate_scale_layout<ScalePolicy>(
      input.rows(), input.columns(), "quantize_rows");
  if (!required_scales) {
    return std::unexpected(std::move(required_scales.error()));
  }
  if (scales.size() != *required_scales) {
    return std::unexpected(error{
        error_code::invalid_dimensions,
        "quantize_rows: scale buffer has " + std::to_string(scales.size()) +
            " entries, expected " + std::to_string(*required_scales)});
  }
  if (input.empty()) {
    return {};
  }

  const std::size_t columns = input.columns();
  const std::size_t blocks = ScalePolicy::block_count(columns);
  const std::size_t extent = ScalePolicy::block_extent(columns);

  if constexpr (sequential_execution_policy<ExecutionPolicy>) {
    // C++23 `std::mdspan` layout specialization: when both views statically
    // guarantee exhaustive row-major storage (`std::layout_right`) and the
    // scaling policy fixes a compile-time block extent that divides `columns`,
    // collapse the 2D loop into a flat sequence of fixed-extent
    // `std::span<T, kExtent>` tiles (no row-stride arithmetic, no `std::min`,
    // no SIMD tail branch).
    if constexpr (matrix_view<InT, InLayout>::is_always_exhaustive() &&
                  matrix_view<typename NumericalPolicy::storage_type,
                              OutLayout>::is_always_exhaustive() &&
                  static_block_scale_policy<ScalePolicy>) {
      constexpr std::size_t kExtent = ScalePolicy::extent;
      if (columns % kExtent == 0) {
        const std::size_t total_blocks = input.rows() * blocks;
        const float* src = input.data();
        auto* dst = output.data();
        float* const sc = scales.data();
        for (std::size_t block = 0; block < total_blocks; ++block) {
          const std::span<const float, kExtent> in_blk(src, kExtent);
          const std::span<typename NumericalPolicy::storage_type, kExtent>
              out_blk(dst, kExtent);
          const float scale =
              ExecutionPolicy::backend::template segment_scale<
                  NumericalPolicy, ScalePolicy, kExtent>(in_blk);
          if constexpr (!guaranteed_valid_scale_policy<ScalePolicy,
                                                       NumericalPolicy>) {
            if (!detail::is_valid_scale_value(scale)) [[unlikely]] {
              return std::unexpected(
                  detail::make_invalid_scale_error(scale, "quantize_rows"));
            }
          }
          sc[block] = scale;
          ExecutionPolicy::backend::template quantize_block<NumericalPolicy,
                                                            kExtent>(
              in_blk, out_blk, scale);
          src += kExtent;
          dst += kExtent;
        }
        return {};
      }
    }

    // Sequential execution policy: zero heap allocations for error slots, and
    // when the scale policy statically guarantees valid scales, the hot block
    // loop contains no scale-validation branch or std::string cleanup code.
    std::optional<error> failure;
    execution.for_each_row(input.rows(), [&](std::size_t row) {
      if constexpr (!guaranteed_valid_scale_policy<ScalePolicy,
                                                   NumericalPolicy>) {
        if (failure.has_value()) [[unlikely]] {
          return;
        }
      }
      const std::span<const float> source = input.row(row);
      const std::span<typename NumericalPolicy::storage_type> destination =
          output.row(row);
      float* const row_scales = scales.data() + row * blocks;
      for (std::size_t block = 0; block < blocks; ++block) {
        const std::size_t begin = block * extent;
        const std::size_t length = std::min(extent, columns - begin);
        const float scale =
            ExecutionPolicy::backend::template segment_scale<NumericalPolicy,
                                                             ScalePolicy>(
                source.subspan(begin, length));
        if constexpr (!guaranteed_valid_scale_policy<ScalePolicy,
                                                     NumericalPolicy>) {
          if (!detail::is_valid_scale_value(scale)) [[unlikely]] {
            failure = detail::make_invalid_scale_error(scale, "quantize_rows");
            return;
          }
        }
        row_scales[block] = scale;
        ExecutionPolicy::backend::template quantize_block<NumericalPolicy>(
            source.subspan(begin, length), destination.subspan(begin, length),
            scale);
      }
    });
    if (failure.has_value()) [[unlikely]] {
      return std::unexpected(std::move(*failure));
    }
    return {};
  } else {
    // Concurrent execution policy: one error slot per row keeps error
    // reporting data-race free and deterministic (lowest row index wins).
    std::vector<std::optional<error>> failures(input.rows());

    execution.for_each_row(input.rows(), [&](std::size_t row) {
      const std::span<const float> source = input.row(row);
      const std::span<typename NumericalPolicy::storage_type> destination =
          output.row(row);
      float* const row_scales = scales.data() + row * blocks;
      for (std::size_t block = 0; block < blocks; ++block) {
        const std::size_t begin = block * extent;
        const std::size_t length = std::min(extent, columns - begin);
        const float scale =
            ExecutionPolicy::backend::template segment_scale<NumericalPolicy,
                                                             ScalePolicy>(
                source.subspan(begin, length));
        if constexpr (!guaranteed_valid_scale_policy<ScalePolicy,
                                                     NumericalPolicy>) {
          if (!detail::is_valid_scale_value(scale)) [[unlikely]] {
            failures[row] =
                detail::make_invalid_scale_error(scale, "quantize_rows");
            return;
          }
        }
        row_scales[block] = scale;
        ExecutionPolicy::backend::template quantize_block<NumericalPolicy>(
            source.subspan(begin, length), destination.subspan(begin, length),
            scale);
      }
    });

    for (auto& failure : failures) {
      if (failure.has_value()) {
        return std::unexpected(std::move(*failure));
      }
    }
    return {};
  }
}

/// Direct C++23 `std::mdspan` overload for `quantize_rows`.
template <class NumericalPolicy = e4m3fn,
          class ScalePolicy = per_row_scale<NumericalPolicy>,
          class ExecutionPolicy = sequential, class InT = const float,
          class InLayout = std::layout_right,
          class OutLayout = std::layout_right>
  requires std::same_as<std::remove_const_t<InT>, float> &&
           row_major_layout<InLayout> && row_major_layout<OutLayout> &&
           numerical_policy<NumericalPolicy> &&
           scale_policy<ScalePolicy, NumericalPolicy> &&
           execution_policy<ExecutionPolicy> &&
           conversion_backend<typename ExecutionPolicy::backend,
                              NumericalPolicy, ScalePolicy>
[[nodiscard]] std::expected<void, error> quantize_rows(
    std::mdspan<InT, std::dextents<std::size_t, 2>, InLayout> input,
    std::mdspan<typename NumericalPolicy::storage_type,
                std::dextents<std::size_t, 2>, OutLayout>
        output,
    std::span<float> scales, ExecutionPolicy execution = {}) {
  auto in_view = matrix_view<InT, InLayout>::from_mdspan(input);
  if (!in_view) {
    return std::unexpected(std::move(in_view.error()));
  }
  auto out_view =
      matrix_view<typename NumericalPolicy::storage_type,
                  OutLayout>::from_mdspan(output);
  if (!out_view) {
    return std::unexpected(std::move(out_view.error()));
  }
  return quantize_rows<NumericalPolicy, ScalePolicy, ExecutionPolicy>(
      *in_view, *out_view, scales, execution);
}

/// Dequantizes FP8 bytes using the scales produced by `quantize_rows`.
///
/// Layout and scale count follow the same rules as quantization.  Every scale
/// must be finite and strictly positive.  NaN bytes produce NaN; infinities do
/// not exist in the E4M3FN encoding.
template <class NumericalPolicy = e4m3fn,
          class ScalePolicy = per_row_scale<NumericalPolicy>,
          class ExecutionPolicy = sequential,
          class InT = const typename NumericalPolicy::storage_type,
          class InLayout = std::layout_stride,
          class OutLayout = std::layout_stride>
  requires std::same_as<std::remove_const_t<InT>,
                        typename NumericalPolicy::storage_type> &&
           row_major_layout<InLayout> && row_major_layout<OutLayout> &&
           numerical_policy<NumericalPolicy> &&
           scale_policy<ScalePolicy, NumericalPolicy> &&
           execution_policy<ExecutionPolicy> &&
           conversion_backend<typename ExecutionPolicy::backend,
                              NumericalPolicy, ScalePolicy>
[[nodiscard]] std::expected<void, error> dequantize_rows(
    matrix_view<InT, InLayout> input, std::span<const float> scales,
    matrix_view<float, OutLayout> output, ExecutionPolicy execution = {}) {
  auto shapes = detail::validate_matching_shapes(
      input.rows(), input.columns(), output.rows(), output.columns(),
      "dequantize_rows");
  if (!shapes) {
    return shapes;
  }

  auto required_scales = detail::validate_scale_layout<ScalePolicy>(
      input.rows(), input.columns(), "dequantize_rows");
  if (!required_scales) {
    return std::unexpected(std::move(required_scales.error()));
  }
  if (scales.size() != *required_scales) {
    return std::unexpected(error{
        error_code::invalid_dimensions,
        "dequantize_rows: scale buffer has " + std::to_string(scales.size()) +
            " entries, expected " + std::to_string(*required_scales)});
  }
  if (input.empty()) {
    return {};
  }

  const std::size_t columns = input.columns();
  const std::size_t blocks = ScalePolicy::block_count(columns);
  const std::size_t extent = ScalePolicy::block_extent(columns);

  if constexpr (sequential_execution_policy<ExecutionPolicy>) {
    // C++23 `std::mdspan` layout specialization: flat fixed-extent tile loop
    // when both layouts statically guarantee exhaustive row-major storage.
    if constexpr (matrix_view<InT, InLayout>::is_always_exhaustive() &&
                  matrix_view<float, OutLayout>::is_always_exhaustive() &&
                  static_block_scale_policy<ScalePolicy>) {
      constexpr std::size_t kExtent = ScalePolicy::extent;
      if (columns % kExtent == 0) {
        const std::size_t total_blocks = input.rows() * blocks;
        const auto* src = input.data();
        float* dst = output.data();
        const float* const sc = scales.data();
        for (std::size_t block = 0; block < total_blocks; ++block) {
          const float scale = sc[block];
          if (!detail::is_valid_scale_value(scale)) [[unlikely]] {
            return std::unexpected(
                detail::make_invalid_scale_error(scale, "dequantize_rows"));
          }
          ExecutionPolicy::backend::template dequantize_block<NumericalPolicy,
                                                              kExtent>(
              std::span<const typename NumericalPolicy::storage_type, kExtent>(
                  src, kExtent),
              std::span<float, kExtent>(dst, kExtent), scale);
          src += kExtent;
          dst += kExtent;
        }
        return {};
      }
    }

    // Validate caller-supplied scales with a tight branchless check in the hot
    // loop, constructing `error` (and its std::string) only on the cold path.
    std::optional<error> failure;
    execution.for_each_row(input.rows(), [&](std::size_t row) {
      if (failure.has_value()) [[unlikely]] {
        return;
      }
      const std::span<const typename NumericalPolicy::storage_type> source =
          input.row(row);
      const std::span<float> destination = output.row(row);
      const float* const row_scales = scales.data() + row * blocks;
      for (std::size_t block = 0; block < blocks; ++block) {
        const float scale = row_scales[block];
        if (!detail::is_valid_scale_value(scale)) [[unlikely]] {
          failure = detail::make_invalid_scale_error(scale, "dequantize_rows");
          return;
        }
        const std::size_t begin = block * extent;
        const std::size_t length = std::min(extent, columns - begin);
        ExecutionPolicy::backend::template dequantize_block<NumericalPolicy>(
            source.subspan(begin, length), destination.subspan(begin, length),
            scale);
      }
    });
    if (failure.has_value()) [[unlikely]] {
      return std::unexpected(std::move(*failure));
    }
    return {};
  } else {
    // Concurrent execution policy: one error slot per row.
    std::vector<std::optional<error>> failures(input.rows());

    execution.for_each_row(input.rows(), [&](std::size_t row) {
      const std::span<const typename NumericalPolicy::storage_type> source =
          input.row(row);
      const std::span<float> destination = output.row(row);
      const float* const row_scales = scales.data() + row * blocks;
      for (std::size_t block = 0; block < blocks; ++block) {
        const float scale = row_scales[block];
        if (!detail::is_valid_scale_value(scale)) [[unlikely]] {
          failures[row] =
              detail::make_invalid_scale_error(scale, "dequantize_rows");
          return;
        }
        const std::size_t begin = block * extent;
        const std::size_t length = std::min(extent, columns - begin);
        ExecutionPolicy::backend::template dequantize_block<NumericalPolicy>(
            source.subspan(begin, length), destination.subspan(begin, length),
            scale);
      }
    });

    for (auto& failure : failures) {
      if (failure.has_value()) {
        return std::unexpected(std::move(*failure));
      }
    }
    return {};
  }
}

/// Direct C++23 `std::mdspan` overload for `dequantize_rows`.
template <class NumericalPolicy = e4m3fn,
          class ScalePolicy = per_row_scale<NumericalPolicy>,
          class ExecutionPolicy = sequential,
          class InT = const typename NumericalPolicy::storage_type,
          class InLayout = std::layout_right,
          class OutLayout = std::layout_right>
  requires std::same_as<std::remove_const_t<InT>,
                        typename NumericalPolicy::storage_type> &&
           row_major_layout<InLayout> && row_major_layout<OutLayout> &&
           numerical_policy<NumericalPolicy> &&
           scale_policy<ScalePolicy, NumericalPolicy> &&
           execution_policy<ExecutionPolicy> &&
           conversion_backend<typename ExecutionPolicy::backend,
                              NumericalPolicy, ScalePolicy>
[[nodiscard]] std::expected<void, error> dequantize_rows(
    std::mdspan<InT, std::dextents<std::size_t, 2>, InLayout> input,
    std::span<const float> scales,
    std::mdspan<float, std::dextents<std::size_t, 2>, OutLayout> output,
    ExecutionPolicy execution = {}) {
  auto in_view = matrix_view<InT, InLayout>::from_mdspan(input);
  if (!in_view) {
    return std::unexpected(std::move(in_view.error()));
  }
  auto out_view = matrix_view<float, OutLayout>::from_mdspan(output);
  if (!out_view) {
    return std::unexpected(std::move(out_view.error()));
  }
  return dequantize_rows<NumericalPolicy, ScalePolicy, ExecutionPolicy>(
      *in_view, scales, *out_view, execution);
}

}  // namespace tilecpp
