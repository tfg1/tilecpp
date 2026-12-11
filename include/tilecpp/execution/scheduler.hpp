#pragma once

/// \file
/// P2300 (`stdexec::scheduler`) execution policy for synchronous TileCpp
/// kernels.
///
/// `scheduler_execution<Scheduler, Backend>` plugs any C++26 P2300 scheduler
/// (such as `tilecpp::async::thread_pool::scheduler_type`) directly into
/// `quantize_rows` and `dequantize_rows` via `stdexec::bulk`, without altering
/// a single line of kernel code.
///
/// Unlike `sequential_execution`, `scheduler_execution` does NOT model
/// `sequential_execution_policy`, so kernels automatically select their
/// data-race-free row-local error-slot path.

#include <algorithm>
#include <cstddef>
#include <string_view>

#include <stdexec/execution.hpp>

#include "tilecpp/execution/neon.hpp"

namespace tilecpp {

/// Parallel row execution policy backed by a P2300 `stdexec::scheduler`.
template <stdexec::scheduler Scheduler,
          class Backend = typename vectorized_sequential::backend>
struct scheduler_execution {
  using backend = Backend;

  static constexpr std::string_view name = "stdexec-scheduler";
  static constexpr bool is_sequential = false;

  Scheduler scheduler;
  /// Number of contiguous rows processed per `stdexec::bulk` work chunk.
  std::size_t chunk_size = 8;

  template <class Function>
  void for_each_row(std::size_t rows, Function&& function) const {
    if (rows == 0) {
      return;
    }
    const std::size_t step = chunk_size == 0 ? 1 : chunk_size;
    const std::size_t chunks = 1 + (rows - 1) / step;
    stdexec::sync_wait(
        stdexec::schedule(scheduler) |
        stdexec::bulk(stdexec::par, chunks,
                      [&function, rows, step](std::size_t chunk) {
                        const std::size_t first = chunk * step;
                        const std::size_t last =
                            std::min(first + step, rows);
                        for (std::size_t row = first; row < last; ++row) {
                          function(row);
                        }
                      }));
  }
};

template <stdexec::scheduler Scheduler>
scheduler_execution(Scheduler)
    -> scheduler_execution<Scheduler, typename vectorized_sequential::backend>;

template <stdexec::scheduler Scheduler>
scheduler_execution(Scheduler, std::size_t)
    -> scheduler_execution<Scheduler, typename vectorized_sequential::backend>;

}  // namespace tilecpp
