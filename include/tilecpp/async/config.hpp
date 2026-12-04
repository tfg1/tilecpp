#pragma once

/// \file
/// Configuration types shared by the asynchronous batch layer.
///
/// The asynchronous interface adds a single execution axis on top of the
/// milestone-1/2 kernels: *where* and *how much* work runs concurrently. The
/// numerical and scaling rules are unchanged, and the work-unit size is the
/// only scheduling granularity knob.

#include <cstddef>
#include <functional>

#include "tilecpp/error.hpp"

namespace tilecpp::async {

/// Unit of work handed to one scheduler task.
///
/// `row` units contain complete rows: `unit_size` rows per unit, each with all
/// of its quantization blocks. `block` units contain `unit_size` complete
/// quantization blocks (the `ScalePolicy` block, not a cache-line block); a
/// unit never mixes scale blocks from different rows, because each block is
/// processed independently. Both choices give every work unit disjoint output
/// bytes and scale slots.
enum class work_granularity {
  row,
  block,
};

/// Stage boundary of a batch operation, used by the instrumentation hook.
enum class stage {
  prepare,
  quantize,
  deliver,
};

/// How a group of batches is driven.
enum class run_mode {
  /// The reference path: the same work units, one after another.
  sequential,
  /// A stdexec sender pipeline per batch, scheduled on the thread pool.
  sender,
  /// A sender-aware coroutine task (`exec::task`) per batch.
  coroutine,
};

/// Optional stage observer, invoked at the start of every stage.
///
/// It runs on whichever thread executes that stage (a pool worker for the
/// asynchronous modes, the caller for sequential execution) and is intended for
/// tests and measurement instrumentation. With more than one batch in flight
/// the same observer object may be invoked concurrently from several workers,
/// so it must be thread-safe; it must not throw and must not outlive the run it
/// was passed to.
using stage_observer = std::function<void(stage)>;

/// Execution parameters for one batch or one group of batches.
struct execution_options {
  /// Worker threads in the CPU pool. A run needs at least one.
  std::size_t workers = 1;
  /// Work-unit granularity (complete rows or complete quantization blocks).
  work_granularity granularity = work_granularity::row;
  /// Rows per unit for `row` granularity, blocks per unit for `block`.
  std::size_t unit_size = 1;
  /// Maximum number of batch operations started but not yet completed.
  std::size_t max_batches_in_flight = 1;
  /// Optional stage instrumentation (see stage_observer).
  stage_observer observe{};
};

namespace detail {

/// Validates execution options before any work is scheduled.
///
/// Zero workers, a zero unit size or a zero in-flight limit cannot be honoured,
/// so they are rejected through the normal error model instead of being
/// silently clamped.
[[nodiscard]] inline result<void> validate_options(
    const execution_options& options) {
  if (options.workers == 0) {
    return std::unexpected(error{
        error_code::unsupported_input,
        "execution options: worker count must be positive"});
  }
  if (options.unit_size == 0) {
    return std::unexpected(error{
        error_code::unsupported_input,
        "execution options: work-unit size must be positive"});
  }
  if (options.max_batches_in_flight == 0) {
    return std::unexpected(error{
        error_code::unsupported_input,
        "execution options: max_batches_in_flight must be positive"});
  }
  return {};
}

/// Number of scheduled units for a total amount of row or block units.
///
/// `total` is the row count for row granularity or the total block count for
/// block granularity; zero means no work. The computation avoids overflowing
/// `total + unit_size - 1`.
[[nodiscard]] inline std::size_t unit_count(std::size_t total,
                                            std::size_t unit_size) {
  if (total == 0 || unit_size == 0) {
    return 0;
  }
  return 1 + (total - 1) / unit_size;
}

}  // namespace detail
}  // namespace tilecpp::async
