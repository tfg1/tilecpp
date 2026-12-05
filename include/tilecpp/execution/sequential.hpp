#pragma once

/// \file
/// Execution policies.
///
/// The quantize/dequantize kernels are written against the small
/// `for_each_row` contract below.  An execution policy also names a conversion
/// backend through the `backend` type alias: this is the axis through which the
/// scalar reference backend (always) and the NEON backend (AArch64 build) are
/// selected, without changing the kernel.  Milestone 3's thread-pool policy can
/// be parameterized by the same backend.
///
/// A conforming policy must invoke the callback for every row index in
/// `[0, rows)` exactly once and return only after all invocations finished.
/// Each invocation owns a distinct output row, scale slots and output padding,
/// so rows may run concurrently.

#include <cstddef>
#include <string_view>
#include <utility>

#include "tilecpp/execution/backend.hpp"

namespace tilecpp {

/// Sequential row dispatch over a conversion backend.
///
/// `sequential` is the scalar reference configuration; `sequential_neon`
/// (AArch64 only, see `neon.hpp`) is the SIMD configuration.
template <class Backend>
struct sequential_execution {
  using backend = Backend;

  static constexpr std::string_view name = "sequential";
  /// Statically attests that rows execute one at a time on the calling thread,
  /// allowing kernels constrained on `sequential_execution_policy` to avoid
  /// allocating per-row error-slot vectors on the heap.
  static constexpr bool is_sequential = true;

  template <class Function>
  void for_each_row(std::size_t rows, Function&& function) const {
    for (std::size_t row = 0; row < rows; ++row) {
      std::forward<Function>(function)(row);
    }
  }
};

/// Scalar reference execution policy.
using sequential = sequential_execution<scalar_backend>;

}  // namespace tilecpp
