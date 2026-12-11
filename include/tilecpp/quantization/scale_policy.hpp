#pragma once

/// \file
/// Scaling policies.
///
/// Numerically, quantization is `q = round(x / scale)` for a scale chosen from
/// a contiguous segment of a row.  *Which* segment and how the scale is derived
/// from it are policy decisions, separated from the conversion and memory
/// layout.  Milestone 1 ships the per-row policy; milestone 2 adds the
/// per-block policy, which implements the same contract.
///
/// Contract (`scale_policy` concept below):
///  - `block_count(columns)` returns the number of scales per row;
///  - `block_extent(columns)` returns the maximum segment length used to tile
///    `[0, columns)`, i.e. `block_count(columns) == ceil(columns / extent)`
///    for non-empty rows and `0` blocks for empty rows;
///  - `compute(values)` returns a finite, strictly positive scale for one
///    segment; the quantization kernel validates this at runtime;
///  - `name` exposes a readable policy name.
///
/// Scales are stored row-major as `scales[row * block_count + block_index]`.
///
/// The built-in policies use the same per-segment reduction, documented on
/// `detail::max_abs_finite` / `detail::scale_from_max_abs`.  A conversion
/// backend may vectorize that reduction when the policy advertises
/// `max_abs_scale_policy`; custom policies always use their own `compute`.

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <string_view>
#include <type_traits>

namespace tilecpp {

/// Compile-time contract implemented by scaling policies.
template <class Policy, class NumericalPolicy>
concept scale_policy = requires(std::span<const float> values,
                                std::size_t columns) {
  { Policy::compute(values) } -> std::convertible_to<float>;
  { Policy::block_count(columns) } -> std::convertible_to<std::size_t>;
  { Policy::block_extent(columns) } -> std::convertible_to<std::size_t>;
  { Policy::name } -> std::convertible_to<std::string_view>;
  { NumericalPolicy::max_finite } -> std::convertible_to<float>;
};

/// True for built-in policies whose scale is `max_abs_finite(segment) /
/// max_finite`.  Backends may substitute a vectorized reduction for the same
/// rule; the resulting scale must be bit-identical.
template <class Policy>
concept max_abs_scale_policy =
    requires { Policy::uses_max_abs_reduction; } &&
    (Policy::uses_max_abs_reduction);

/// Refined concept for scaling policies that statically guarantee a finite,
/// strictly positive scale (e.g. via `detail::scale_from_max_abs`).
///
/// Kernels can elide per-block runtime scale validation for models of this
/// concept while keeping full `std::expected` validation for custom policies.
template <class Policy, class NumericalPolicy>
concept guaranteed_valid_scale_policy =
    scale_policy<Policy, NumericalPolicy> &&
    requires { typename std::bool_constant<Policy::guarantees_valid_scale>; } &&
    Policy::guarantees_valid_scale;

/// Refined concept for block scaling policies with a compile-time block extent
/// (`per_block_scale<N, Extent>`).  Paired with `std::mdspan` + `layout_right`,
/// this lets kernels flatten contiguous matrices into fixed-extent
/// `std::span<T, Extent>` tiles with zero tail-branch overhead.
template <class Policy>
concept static_block_scale_policy =
    requires {
      { Policy::extent } -> std::convertible_to<std::size_t>;
    } && (Policy::extent > 0);

namespace detail {

/// Largest finite magnitude in `values`.
///
/// Only finite values participate: NaN and infinities are ignored, and an
/// empty/all-non-finite/all-zero segment yields `0`.  This is the exact
/// reduction behind the built-in scale rules, so a backend can replace it with
/// a vectorized maximum and still obtain the same scale.
[[nodiscard]] inline float max_abs_finite(
    std::span<const float> values) noexcept {
  float max_abs = 0.0F;
  for (const float value : values) {
    const float magnitude = std::fabs(value);
    if (std::isfinite(magnitude) && magnitude > max_abs) {
      max_abs = magnitude;
    }
  }
  return max_abs;
}

/// Converts the largest finite magnitude of a segment into the built-in scale:
/// `max_abs / max_finite`, or `1` for an all-zero / all-non-finite segment.
///
/// The division is performed in double precision and rounded once to float;
/// if it underflows to zero (possible only for denormal-sized segments), the
/// smallest positive float is used instead of dividing by zero.  The Python
/// reference mirrors this exact order so the committed vectors stay
/// bit-reproducible.
template <class NumericalPolicy>
[[nodiscard]] inline float scale_from_max_abs(float max_abs) noexcept {
  if (max_abs == 0.0F) {
    return 1.0F;
  }
  const float scale =
      static_cast<float>(static_cast<double>(max_abs) /
                         static_cast<double>(NumericalPolicy::max_finite));
  if (scale == 0.0F) {
    return std::numeric_limits<float>::denorm_min();
  }
  return scale;
}

}  // namespace detail

/// One scale per row: `scale = max_abs(row) / max_finite`.
///
/// `max_abs` considers only finite values and only the logical columns of the
/// row (padded stride elements are ignored).  NaN and infinities therefore do
/// not influence the scale; they are encoded as NaN by the numerical policy.
/// An all-zero, all-NaN or empty row uses `scale = 1`, so zeros encode to
/// signed zero.  If the computed scale underflows to zero (possible only for
/// rows whose largest magnitude is a denormal near the smallest float), the
/// smallest positive float is used instead.
template <class NumericalPolicy>
struct per_row_scale {
  static constexpr std::string_view name = "per-row";
  static constexpr bool uses_max_abs_reduction = true;
  static constexpr bool guarantees_valid_scale = true;

  [[nodiscard]] static constexpr std::size_t block_count(
      std::size_t columns) noexcept {
    return columns == 0 ? 0 : 1;
  }

  [[nodiscard]] static constexpr std::size_t block_extent(
      std::size_t columns) noexcept {
    return columns;
  }

  [[nodiscard]] static float compute(std::span<const float> values) noexcept {
    return detail::scale_from_max_abs<NumericalPolicy>(
        detail::max_abs_finite(values));
  }
};

/// One scale per fixed-size block: segments are `[0, extent)`,
/// `[extent, 2*extent)`, ... with a possibly shorter trailing segment.
///
/// `BlockExtent` is a policy parameter, so the number of scales per row is
/// known at compile time apart from the row width.  A trailing partial block
/// is a normal segment: its scale covers exactly the remaining columns.  Every
/// block follows the same numerical rules as `per_row_scale` (finite values
/// only, scale `1` for all-zero/all-non-finite segments, denormal underflow
/// guard).
///
/// Scales are stored row-major as `scales[row * block_count + block]`.
template <class NumericalPolicy, std::size_t BlockExtent = 128>
struct per_block_scale {
  static_assert(BlockExtent > 0,
                "per_block_scale requires a positive block extent");

  static constexpr std::string_view name = "per-block";
  static constexpr std::size_t extent = BlockExtent;
  static constexpr bool uses_max_abs_reduction = true;
  static constexpr bool guarantees_valid_scale = true;

  [[nodiscard]] static constexpr std::size_t block_count(
      std::size_t columns) noexcept {
    // 1 + (columns - 1) / BlockExtent avoids overflowing columns + extent.
    return columns == 0 ? 0 : 1 + (columns - 1) / BlockExtent;
  }

  [[nodiscard]] static constexpr std::size_t block_extent(
      std::size_t /*columns*/) noexcept {
    return BlockExtent;
  }

  [[nodiscard]] static float compute(std::span<const float> values) noexcept {
    return detail::scale_from_max_abs<NumericalPolicy>(
        detail::max_abs_finite(values));
  }
};

}  // namespace tilecpp
