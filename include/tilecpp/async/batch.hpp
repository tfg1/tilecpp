#pragma once

/// \file
/// Owning quantization batch and its delivered result.
///
/// A batch is the unit of asynchronous work: it owns the input matrix, the
/// quantized output bytes and the scale buffer. The asynchronous operation
/// moves the batch in, keeps it alive until every work unit has completed, and
/// only then constructs a `batch_result`. A failed or cancelled batch never
/// produces a `batch_result`; the enclosing `batch_outcome` records the error
/// or the stopped outcome instead, and the storage is released with it.
///
/// The scaled storage is laid out exactly like the synchronous kernels:
/// row-major, `rows * columns` input/output elements and `rows *
/// ScalePolicy::block_count(columns)` scales. The batch layer does not change
/// any numerical rule; it reuses `quantize_rows` for row units and the same
/// conversion backend for block units.

#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "tilecpp/buffer.hpp"
#include "tilecpp/error.hpp"
#include "tilecpp/fp8/e4m3.hpp"
#include "tilecpp/matrix_view.hpp"
#include "tilecpp/quantization/quantize.hpp"
#include "tilecpp/quantization/scale_policy.hpp"

namespace tilecpp::async {

namespace detail {

/// Shared owning storage behind a batch, its result and its running operation.
///
/// A single `shared_ptr` keeps the three buffers alive for as long as the
/// coroutine frame, sender operation state or delivered result references
/// them. All three buffers are sized when the batch is created, before any
/// asynchronous work is started, so running an operation never reallocates
/// storage.
struct batch_storage {
  batch_storage(std::size_t rows_in, std::size_t columns_in,
                std::size_t blocks_in, std::size_t elements,
                std::size_t scale_count,
                std::pmr::memory_resource* resource = nullptr,
                bool input_for_overwrite = false)
      : input(input_for_overwrite
                  ? owning_buffer<float>::for_overwrite(elements, resource)
                  : owning_buffer<float>(elements, resource)),
        output(owning_buffer<std::uint8_t>::for_overwrite(elements, resource)),
        scales(owning_buffer<float>::for_overwrite(scale_count, resource)),
        rows(rows_in),
        columns(columns_in),
        blocks(blocks_in) {}

  owning_buffer<float> input;
  owning_buffer<std::uint8_t> output;
  owning_buffer<float> scales;
  std::size_t rows = 0;
  std::size_t columns = 0;
  std::size_t blocks = 0;
};

template <class T>
[[nodiscard]] inline matrix_view<T> empty_view() {
  return *matrix_view<T>::create(std::span<T>{}, 0, 0, 0);
}

template <class T>
[[nodiscard]] inline matrix_view<T> make_view(std::span<T> storage,
                                              std::size_t rows,
                                              std::size_t columns) {
  // The storage was sized and validated when the batch was created, so this
  // cannot fail for a live batch.
  return *matrix_view<T>::create(storage, rows, columns, columns);
}

struct batch_access;

}  // namespace detail

/// Immutable view of a successfully quantized batch.
///
/// The result shares ownership of the batch storage, so it remains valid after
/// the `batch` object that produced it is gone and after the asynchronous run
/// returns. It exposes only read-only views: worker threads wrote disjoint
/// output regions, and no caller may mutate the delivered bytes through it.
class batch_result {
 public:
  [[nodiscard]] std::size_t rows() const noexcept { return storage_->rows; }
  [[nodiscard]] std::size_t columns() const noexcept {
    return storage_->columns;
  }
  [[nodiscard]] std::size_t blocks() const noexcept { return storage_->blocks; }
  [[nodiscard]] std::size_t block_count() const noexcept {
    return storage_->blocks;
  }
  [[nodiscard]] std::size_t element_count() const noexcept {
    return storage_->rows * storage_->columns;
  }
  [[nodiscard]] std::size_t scale_count() const noexcept {
    return storage_->rows * storage_->blocks;
  }

  /// Quantized E4M3FN bytes, row-major, one byte per logical element.
  [[nodiscard]] matrix_view<const std::uint8_t> quantized() const noexcept {
    return detail::make_view<const std::uint8_t>(storage_->output.span(),
                                                 storage_->rows,
                                                 storage_->columns);
  }

  /// Scale factors, row-major: `scales[row * blocks + block]`.
  [[nodiscard]] std::span<const float> scales() const noexcept {
    return storage_->scales.span();
  }

 private:
  friend struct detail::batch_access;

  explicit batch_result(std::shared_ptr<detail::batch_storage> storage) noexcept
      : storage_(std::move(storage)) {}

  std::shared_ptr<detail::batch_storage> storage_;
};

/// Terminal state of one asynchronous batch operation.
enum class batch_status {
  /// The batch completed and its result is available.
  delivered,
  /// A stage reported a validation error; no result is delivered.
  failed,
  /// Cancellation was observed before delivery; no result is delivered.
  stopped,
};

/// Outcome of one batch: delivered result, error, or distinct stopped outcome.
///
/// The invariants are: `delivered` has a result and no failure; `failed` has a
/// failure and no result; `stopped` has neither. A cancelled or failed batch is
/// never represented as a successful result.
struct batch_outcome {
  batch_status status = batch_status::stopped;
  std::optional<batch_result> result{};
  std::optional<error> failure{};

  [[nodiscard]] static batch_outcome delivered(batch_result value) {
    batch_outcome outcome;
    outcome.status = batch_status::delivered;
    outcome.result = std::move(value);
    return outcome;
  }

  [[nodiscard]] static batch_outcome failed(error value) {
    batch_outcome outcome;
    outcome.status = batch_status::failed;
    outcome.failure = std::move(value);
    return outcome;
  }

  [[nodiscard]] static batch_outcome stopped() {
    batch_outcome outcome;
    outcome.status = batch_status::stopped;
    return outcome;
  }

  [[nodiscard]] bool is_delivered() const noexcept {
    return status == batch_status::delivered;
  }
  [[nodiscard]] bool is_failed() const noexcept {
    return status == batch_status::failed;
  }
  [[nodiscard]] bool is_stopped() const noexcept {
    return status == batch_status::stopped;
  }
};

/// Owning quantization batch.
///
/// `ScalePolicy` selects the scaling layout (per-row or per-block) exactly as in
/// the synchronous kernels; the numerical policy is the library's E4M3FN policy.
/// The batch is move-only: creating it transfers exclusive ownership to the
/// operation that runs it, and the operation retains that ownership until all
/// of its work units have completed.
template <class ScalePolicy = per_row_scale<e4m3fn>>
class batch {
 public:
  /// Allocates a `rows x columns` batch with the scale layout of `ScalePolicy`.
  ///
  /// Empty shapes are valid and produce an empty batch that succeeds without
  /// scheduling work. Dimension overflow and an inconsistent scaling layout are
  /// reported through the normal error model.
  [[nodiscard]] static result<batch> create(
      std::size_t rows, std::size_t columns,
      std::pmr::memory_resource* resource = nullptr) {
    return create_impl(rows, columns, resource, /*input_for_overwrite=*/false);
  }

  /// Like `create()`, but leaves the FP32 input buffer uninitialized (C++20
  /// `for_overwrite` semantics) when the caller will overwrite every element
  /// before submission, optionally drawing storage from a
  /// `std::pmr::memory_resource` pool.
  [[nodiscard]] static result<batch> create_for_overwrite(
      std::size_t rows, std::size_t columns,
      std::pmr::memory_resource* resource = nullptr) {
    return create_impl(rows, columns, resource, /*input_for_overwrite=*/true);
  }

 private:
  [[nodiscard]] static result<batch> create_impl(
      std::size_t rows, std::size_t columns,
      std::pmr::memory_resource* resource, bool input_for_overwrite) {
    auto scale_count = tilecpp::detail::validate_scale_layout<ScalePolicy>(
        rows, columns, "batch::create");
    if (!scale_count) {
      return std::unexpected(std::move(scale_count.error()));
    }

    std::size_t elements = 0;
    if (rows != 0 && columns != 0) {
      constexpr std::size_t maximum = std::numeric_limits<std::size_t>::max();
      if (rows > maximum / columns) {
        return std::unexpected(error{
            error_code::invalid_dimensions,
            "batch::create: element count for shape " + std::to_string(rows) +
                "x" + std::to_string(columns) + " overflows size_t"});
      }
      elements = rows * columns;
    }

    const std::size_t blocks = ScalePolicy::block_count(columns);
    auto storage = std::make_shared<detail::batch_storage>(
        rows, columns, blocks, elements, *scale_count, resource,
        input_for_overwrite);
    return batch{std::move(storage)};
  }

 public:

  batch(const batch&) = delete;
  batch& operator=(const batch&) = delete;
  batch(batch&& other) noexcept : storage_(std::move(other.storage_)) {}
  batch& operator=(batch&& other) noexcept {
    if (this != &other) {
      storage_ = std::move(other.storage_);
    }
    return *this;
  }
  ~batch() = default;

  /// True unless the batch was moved from.
  [[nodiscard]] bool valid() const noexcept {
    return static_cast<bool>(storage_);
  }

  [[nodiscard]] std::size_t rows() const noexcept {
    return storage_ ? storage_->rows : 0;
  }
  [[nodiscard]] std::size_t columns() const noexcept {
    return storage_ ? storage_->columns : 0;
  }
  [[nodiscard]] std::size_t blocks() const noexcept {
    return storage_ ? storage_->blocks : 0;
  }
  [[nodiscard]] std::size_t element_count() const noexcept {
    return rows() * columns();
  }
  [[nodiscard]] std::size_t scale_count() const noexcept {
    return rows() * blocks();
  }

  /// Mutable input view for filling the batch before it is submitted.
  ///
  /// The operation keeps reading through a const view: inputs are immutable
  /// while the batch is in flight.
  [[nodiscard]] matrix_view<float> input() noexcept {
    if (!storage_) {
      return detail::empty_view<float>();
    }
    return detail::make_view<float>(storage_->input.span(), storage_->rows,
                                    storage_->columns);
  }

  /// Read-only input view; also what worker threads see.
  [[nodiscard]] matrix_view<const float> input() const noexcept {
    if (!storage_) {
      return detail::empty_view<const float>();
    }
    return detail::make_view<const float>(storage_->input.span(),
                                          storage_->rows, storage_->columns);
  }

  /// Read-only view of the (possibly partially written) output bytes.
  ///
  /// Only meaningful after a delivered result, which exposes the same bytes
  /// through `batch_result::quantized()`.
  [[nodiscard]] matrix_view<const std::uint8_t> quantized() const noexcept {
    if (!storage_) {
      return detail::empty_view<const std::uint8_t>();
    }
    return detail::make_view<const std::uint8_t>(storage_->output.span(),
                                                 storage_->rows,
                                                 storage_->columns);
  }

  [[nodiscard]] std::span<const float> scales() const noexcept {
    return storage_ ? storage_->scales.span() : std::span<const float>{};
  }

 private:
  friend struct detail::batch_access;

  explicit batch(std::shared_ptr<detail::batch_storage> storage) noexcept
      : storage_(std::move(storage)) {}

  std::shared_ptr<detail::batch_storage> storage_;
};

namespace detail {

/// Narrow internal access between the batch type and the execution layer.
struct batch_access {
  template <class ScalePolicy>
  [[nodiscard]] static std::shared_ptr<batch_storage> take(
      batch<ScalePolicy>&& value) noexcept {
    return std::move(value.storage_);
  }

  [[nodiscard]] static batch_result make_result(
      std::shared_ptr<batch_storage> storage) noexcept {
    return batch_result{std::move(storage)};
  }
};

}  // namespace detail
}  // namespace tilecpp::async
