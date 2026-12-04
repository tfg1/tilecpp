#pragma once

/// \file
/// Fixed-size CPU thread pool used as the asynchronous scheduler.
///
/// TileCpp uses NVIDIA stdexec's `exec::static_thread_pool`: a fixed set of
/// worker threads exposing a P2300 scheduler. The pool is created with an
/// explicit worker count (never "however many cores happen to be available"),
/// so a run's concurrency is a configuration value rather than a platform
/// property. The sender pipeline schedules bulk work on this pool; stdexec's
/// pool domain distributes the bulk shape over the workers.
///
/// The pool object must outlive every operation scheduled on it. The batch
/// runner in `quantize_pipeline.hpp` follows that rule: it returns only after
/// every batch operation has completed.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#include <exec/static_thread_pool.hpp>

namespace tilecpp::async {

/// Fixed-size CPU thread pool with a P2300 scheduler.
class thread_pool {
 public:
  using scheduler_type = exec::static_thread_pool::scheduler;

  /// Creates a pool with `worker_count` threads (at least one).
  explicit thread_pool(std::size_t worker_count = 1)
      : worker_count_(normalise_workers(worker_count)),
        pool_(static_cast<std::uint32_t>(worker_count_)) {}

  thread_pool(const thread_pool&) = delete;
  thread_pool& operator=(const thread_pool&) = delete;
  thread_pool(thread_pool&&) = delete;
  thread_pool& operator=(thread_pool&&) = delete;
  ~thread_pool() = default;

  /// Scheduler that submits work to this pool.
  [[nodiscard]] scheduler_type scheduler() noexcept {
    return pool_.get_scheduler();
  }

  /// Number of worker threads actually created.
  [[nodiscard]] std::size_t worker_count() const noexcept {
    return worker_count_;
  }

 private:
  [[nodiscard]] static std::size_t normalise_workers(
      std::size_t worker_count) noexcept {
    if (worker_count == 0) {
      return 1;
    }
    constexpr std::size_t maximum =
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
    return worker_count > maximum ? maximum : worker_count;
  }

  std::size_t worker_count_;
  exec::static_thread_pool pool_;
};

}  // namespace tilecpp::async
