#pragma once

/// \file
/// Non-owning row-major matrix view backed by C++23 `std::mdspan`.
///
/// `matrix_view<T, LayoutPolicy>` wraps
/// `std::mdspan<T, std::dextents<std::size_t, 2>, LayoutPolicy>` with validated
/// construction via `std::expected`:
///  - `matrix_view<T>` (default `LayoutPolicy = std::layout_stride`) supports
///    both contiguous and padded row-major views (`stride >= columns`);
///  - `contiguous_matrix_view<T>` (`matrix_view<T, std::layout_right>`) encodes
///    zero-padding contiguity in the type system (`is_always_exhaustive() ==
///    true`), drops the runtime stride field and unlocks flat fixed-extent
///    kernel fast paths.
///
/// All invariants are checked once, in `create`, and the resulting view is
/// cheap to copy and interoperates directly with `std::mdspan`.

#include <array>
#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <mdspan>
#include <span>
#include <string>
#include <type_traits>

#include "tilecpp/error.hpp"

namespace tilecpp {

/// Compile-time constraint for row-major `std::mdspan` layouts supported by
/// TileCpp (`std::layout_right` for contiguous rows, `std::layout_stride` for
/// optionally padded rows).
template <class LayoutPolicy>
concept row_major_layout = std::same_as<LayoutPolicy, std::layout_right> ||
                           std::same_as<LayoutPolicy, std::layout_stride>;

/// Non-owning, validated row-major view over `rows x columns` elements of `T`,
/// backed by C++23 `std::mdspan`.
///
/// `T` may be const-qualified (`matrix_view<const float>` for read-only input).
template <class T, class LayoutPolicy = std::layout_stride>
  requires row_major_layout<LayoutPolicy>
class matrix_view {
 public:
  using element_type = T;
  using value_type = std::remove_const_t<T>;
  using extents_type = std::dextents<std::size_t, 2>;
  using layout_type = LayoutPolicy;
  using mapping_type = typename LayoutPolicy::template mapping<extents_type>;
  using mdspan_type = std::mdspan<T, extents_type, LayoutPolicy>;

  matrix_view(const matrix_view&) noexcept = default;
  matrix_view(matrix_view&&) noexcept = default;
  matrix_view& operator=(const matrix_view&) noexcept = default;
  matrix_view& operator=(matrix_view&&) noexcept = default;

  /// Adds constness and/or widens `std::layout_right` to `std::layout_stride`
  /// when converting (e.g. `matrix_view<float, std::layout_right>` to
  /// `matrix_view<const float, std::layout_stride>`); the reverse conversions
  /// are rejected at compile time.
  template <class U, class OtherLayout>
    requires std::convertible_to<U*, T*> &&
             (std::same_as<OtherLayout, LayoutPolicy> ||
              (std::same_as<OtherLayout, std::layout_right> &&
               std::same_as<LayoutPolicy, std::layout_stride>))
  matrix_view(const matrix_view<U, OtherLayout>& other) noexcept
      : mdspan_(convert_mdspan(other.as_mdspan())),
        logical_stride_(make_stride_storage(other.stride())) {}

  /// Validates and constructs a view over `storage` with explicit row `stride`.
  ///
  /// Required storage for a non-empty view is
  /// `(rows - 1) * stride + columns`; rows before the last one are fully
  /// padded, the last row only needs its logical columns.  Empty views
  /// (`rows == 0` or `columns == 0`) require no storage.
  ///
  /// Errors:
  ///  - `invalid_stride` when `stride < columns` (or `stride != columns` for
  ///    `std::layout_right` on non-empty matrices);
  ///  - `invalid_dimensions` when the required size overflows `size_t`;
  ///  - `insufficient_storage` when `storage.size()` is too small.
  [[nodiscard]] static std::expected<matrix_view, error> create(
      std::span<T> storage, std::size_t rows, std::size_t columns,
      std::size_t stride) {
    if (stride < columns) {
      return std::unexpected(error{
          error_code::invalid_stride,
          "matrix_view: row stride " + std::to_string(stride) +
              " is smaller than column count " + std::to_string(columns)});
    }
    if constexpr (std::same_as<LayoutPolicy, std::layout_right>) {
      if (rows != 0 && columns != 0 && stride != columns) {
        return std::unexpected(error{
            error_code::invalid_stride,
            "matrix_view<layout_right>: contiguous view requires stride (" +
                std::to_string(stride) + ") == columns (" +
                std::to_string(columns) + ")"});
      }
    }

    std::size_t required = 0;
    if (rows != 0 && columns != 0) {
      constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
      // Rows are 1-based in the formula; compute without underflow risk.
      if (rows - 1 > (max - columns) / stride) {
        return std::unexpected(error{
            error_code::invalid_dimensions,
            "matrix_view: storage requirement for shape " +
                std::to_string(rows) + "x" + std::to_string(columns) +
                " with stride " + std::to_string(stride) + " overflows size_t"});
      }
      required = (rows - 1) * stride + columns;
    }

    if (storage.size() < required) {
      return std::unexpected(error{
          error_code::insufficient_storage,
          "matrix_view: shape " + std::to_string(rows) + "x" +
              std::to_string(columns) + " with stride " + std::to_string(stride) +
              " needs " + std::to_string(required) + " elements, storage has " +
              std::to_string(storage.size())});
    }

    return matrix_view(make_mdspan(storage.data(), rows, columns, stride),
                       stride);
  }

  /// Validates and constructs a contiguous (`stride == columns`) view over
  /// `storage`.
  [[nodiscard]] static std::expected<matrix_view, error> create(
      std::span<T> storage, std::size_t rows, std::size_t columns) {
    return create(storage, rows, columns, columns);
  }

  /// Wraps an already-valid `std::mdspan` (precondition: row-major with column
  /// stride 1 when `LayoutPolicy` is `std::layout_stride`).
  [[nodiscard]] static std::expected<matrix_view, error> from_mdspan(
      mdspan_type span) {
    if constexpr (std::same_as<LayoutPolicy, std::layout_stride>) {
      if (span.extent(0) != 0 && span.extent(1) != 0) {
        if (span.stride(1) != 1) {
          return std::unexpected(error{
              error_code::unsupported_input,
              "matrix_view::from_mdspan: row-major view requires column stride "
              "1"});
        }
        if (span.stride(0) < span.extent(1)) {
          return std::unexpected(error{
              error_code::invalid_stride,
              "matrix_view::from_mdspan: row stride is smaller than column "
              "count"});
        }
      }
      const std::size_t logical =
          span.extent(1) == 0 ? 0 : span.stride(0);
      return matrix_view(span, logical);
    } else {
      return matrix_view(span, span.extent(1));
    }
  }

  /// Compile-time contiguity query forwarded from `std::mdspan`.
  [[nodiscard]] static constexpr bool is_always_exhaustive() noexcept {
    return mdspan_type::is_always_exhaustive();
  }

  /// Exposes the underlying C++23 `std::mdspan`.
  [[nodiscard]] mdspan_type as_mdspan() const noexcept { return mdspan_; }

  [[nodiscard]] T* data() const noexcept { return mdspan_.data_handle(); }
  [[nodiscard]] std::size_t rows() const noexcept { return mdspan_.extent(0); }
  [[nodiscard]] std::size_t columns() const noexcept {
    return mdspan_.extent(1);
  }
  [[nodiscard]] std::size_t stride() const noexcept {
    if constexpr (std::same_as<LayoutPolicy, std::layout_right>) {
      return mdspan_.extent(1);
    } else {
      return logical_stride_;
    }
  }
  [[nodiscard]] bool empty() const noexcept { return mdspan_.empty(); }

  /// Number of logical elements (padding excluded).
  [[nodiscard]] std::size_t element_count() const noexcept {
    return mdspan_.size();
  }

  /// Flat contiguous span over all `rows * columns` elements.
  /// Only available when the `std::mdspan` layout statically guarantees
  /// exhaustive storage (`std::layout_right`).
  [[nodiscard]] std::span<T> flat_span() const noexcept
    requires(mdspan_type::is_always_exhaustive())
  {
    return {mdspan_.data_handle(), mdspan_.size()};
  }

  /// Logical elements of one row; excludes padding.
  [[nodiscard]] std::span<T> row(std::size_t index) const noexcept {
    if (columns() == 0) {
      return {};
    }
    return {mdspan_.data_handle() + index * stride(), columns()};
  }

  /// C++23 multidimensional subscript access (`view[row, column]`).
  [[nodiscard]] T& operator[](std::size_t row_index,
                              std::size_t column_index) const noexcept {
    return mdspan_[row_index, column_index];
  }

  /// Element access with row-major indexing.
  [[nodiscard]] T& operator()(std::size_t row_index,
                              std::size_t column_index) const noexcept {
    return mdspan_[row_index, column_index];
  }

 private:
  template <class U, class OtherLayout>
    requires row_major_layout<OtherLayout>
  friend class matrix_view;

  [[nodiscard]] static mdspan_type make_mdspan(T* data, std::size_t rows,
                                               std::size_t columns,
                                               std::size_t stride) noexcept {
    const extents_type extents{rows, columns};
    if constexpr (std::same_as<LayoutPolicy, std::layout_right>) {
      return mdspan_type{data, extents};
    } else {
      // C++23 `layout_stride::mapping` requires strictly positive strides;
      // substitute 1 for an empty view's zero stride while keeping the logical
      // stride in `logical_stride_`.
      const std::array<std::size_t, 2> strides{
          stride == 0 ? std::size_t{1} : stride, std::size_t{1}};
      return mdspan_type{data, mapping_type{extents, strides}};
    }
  }

  template <class U, class OtherLayout>
  [[nodiscard]] static mdspan_type convert_mdspan(
      std::mdspan<U, extents_type, OtherLayout> other) noexcept {
    if constexpr (std::same_as<OtherLayout, LayoutPolicy>) {
      return mdspan_type{other.data_handle(), other.mapping()};
    } else {
      // Widening `std::layout_right` -> `std::layout_stride`.
      const std::size_t cols = other.extent(1);
      const std::array<std::size_t, 2> strides{
          cols == 0 ? std::size_t{1} : cols, std::size_t{1}};
      return mdspan_type{other.data_handle(),
                         mapping_type{other.extents(), strides}};
    }
  }

  struct empty_stride_slot {};
  using stride_storage = std::conditional_t<
      std::same_as<LayoutPolicy, std::layout_right>, empty_stride_slot,
      std::size_t>;

  matrix_view(mdspan_type mdspan, std::size_t stride) noexcept
      : mdspan_(mdspan), logical_stride_(make_stride_storage(stride)) {}

  [[nodiscard]] static constexpr stride_storage make_stride_storage(
      std::size_t stride) noexcept {
    if constexpr (std::same_as<LayoutPolicy, std::layout_right>) {
      (void)stride;
      return {};
    } else {
      return stride;
    }
  }

  mdspan_type mdspan_;
  [[no_unique_address]] stride_storage logical_stride_;
};

/// Contiguous row-major matrix view (`std::layout_right`, statically
/// exhaustive, no runtime stride overhead).
template <class T>
using contiguous_matrix_view = matrix_view<T, std::layout_right>;

}  // namespace tilecpp
