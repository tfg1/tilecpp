/// Milestone-3 concurrency semantics tests.
///
/// These tests inject controlled delays, errors and cancellation at specific
/// stage boundaries and work units, then check the invariants the proposal
/// names: storage valid until completion, unsuccessful batches withheld, late
/// results dropped, no child surviving its parent, the in-flight limit, and
/// distinct stopped outcomes. All synchronization is deterministic (latches,
/// condition variables and fixed work counts); there are no timing assertions.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <cstddef>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stop_token>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "async_test_utils.hpp"
#include "test_harness.hpp"
#include "tilecpp/tilecpp.hpp"

namespace {

namespace async = tilecpp::async;
using tilecpp::e4m3fn;
using tilecpp::error_code;
using tilecpp::per_block_scale;
using tilecpp::per_row_scale;
using tilecpp_async_test::make_batch;
using tilecpp_async_test::make_batch_vector;
using tilecpp_async_test::reference_quantize;

/// Built-in per-row scale rule with a thread-id record.
struct thread_recording_policy {
  [[maybe_unused]] static constexpr std::string_view name = "thread-recording";
  [[maybe_unused]] static constexpr bool uses_max_abs_reduction = false;

  [[nodiscard]] static std::size_t block_count(std::size_t columns) {
    return columns == 0 ? 0 : 1;
  }
  [[nodiscard]] static std::size_t block_extent(std::size_t columns) {
    return columns;
  }
  [[nodiscard]] static float compute(std::span<const float> values) {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      threads_.insert(std::this_thread::get_id());
    }
    return tilecpp::detail::scale_from_max_abs<e4m3fn>(
        tilecpp::detail::max_abs_finite(values));
  }

  static void reset() {
    const std::lock_guard<std::mutex> lock(mutex_);
    threads_.clear();
  }
  [[nodiscard]] static std::size_t thread_count() {
    const std::lock_guard<std::mutex> lock(mutex_);
    return threads_.size();
  }

 private:
  static inline std::mutex mutex_{};
  static inline std::set<std::thread::id> threads_{};
};

/// Per-row scale policy that blocks the first work unit until the test releases
/// it. Used to cancel while a child unit is genuinely in flight and to check
/// that the parent waits for it.
struct gated_policy {
  [[maybe_unused]] static constexpr std::string_view name = "gated";
  [[maybe_unused]] static constexpr bool uses_max_abs_reduction = false;

  [[nodiscard]] static std::size_t block_count(std::size_t columns) {
    return columns == 0 ? 0 : 1;
  }
  [[nodiscard]] static std::size_t block_extent(std::size_t columns) {
    return columns;
  }

  [[nodiscard]] static float compute(std::span<const float> values) {
    active_.fetch_add(1, std::memory_order_relaxed);
    {
      std::unique_lock<std::mutex> lock(mutex_);
      if (!entered_) {
        entered_ = true;
        cv_.notify_all();
      }
      cv_.wait(lock, []() { return released_; });
    }
    const float scale = tilecpp::detail::scale_from_max_abs<e4m3fn>(
        tilecpp::detail::max_abs_finite(values));
    completed_.fetch_add(1, std::memory_order_relaxed);
    active_.fetch_sub(1, std::memory_order_relaxed);
    return scale;
  }

  static void reset(bool released) {
    const std::lock_guard<std::mutex> lock(mutex_);
    entered_ = false;
    released_ = released;
    active_.store(0);
    completed_.store(0);
  }

  static void wait_until_entered() {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, []() { return entered_; });
  }

  static void release() {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      released_ = true;
    }
    cv_.notify_all();
  }

  [[nodiscard]] static int active() {
    return active_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] static int completed() {
    return completed_.load(std::memory_order_relaxed);
  }

 private:
  static inline std::mutex mutex_{};
  static inline std::condition_variable cv_{};
  static inline bool entered_ = false;
  static inline bool released_ = false;
  static inline std::atomic<int> active_{0};
  static inline std::atomic<int> completed_{0};
};

/// Per-row scale policy that rejects a segment containing a magic value.
struct magic_error_policy {
  [[maybe_unused]] static constexpr std::string_view name = "magic-error";
  [[maybe_unused]] static constexpr bool uses_max_abs_reduction = false;
  static constexpr float magic = 12345.0F;

  [[nodiscard]] static std::size_t block_count(std::size_t columns) {
    return columns == 0 ? 0 : 1;
  }
  [[nodiscard]] static std::size_t block_extent(std::size_t columns) {
    return columns;
  }
  [[nodiscard]] static float compute(std::span<const float> values) {
    for (const float value : values) {
      if (value == magic) {
        return std::numeric_limits<float>::quiet_NaN();
      }
    }
    return tilecpp::detail::scale_from_max_abs<e4m3fn>(
        tilecpp::detail::max_abs_finite(values));
  }
};

/// A normal batch of constant values, optionally carrying one magic error
/// marker in its first row.
template <class Policy>
[[nodiscard]] async::batch<Policy> make_uniform_batch(std::size_t rows,
                                                      std::size_t columns,
                                                      bool inject_error) {
  auto created = async::batch<Policy>::create(rows, columns);
  CHECK(created.has_value());
  async::batch<Policy> value = std::move(*created);
  auto view = value.input();
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t column = 0; column < columns; ++column) {
      view(row, column) =
          static_cast<float>(static_cast<int>(row) - 2) / 4.0F;
    }
  }
  if (inject_error) {
    view(0, 0) = 12345.0F;
  }
  return value;
}

[[nodiscard]] async::execution_options base_options() {
  async::execution_options options;
  options.workers = 3;
  options.unit_size = 1;
  options.max_batches_in_flight = 2;
  return options;
}

// ---------------------------------------------------------------------------
// In-flight limit and worker count
// ---------------------------------------------------------------------------

TILECPP_TEST(async_in_flight_limit_is_respected) {
  async::thread_pool pool(3);
  for (const std::size_t limit : {std::size_t{1}, std::size_t{2},
                                  std::size_t{3}}) {
    for (const auto mode :
         {async::run_mode::sender, async::run_mode::coroutine}) {
      auto options = base_options();
      options.max_batches_in_flight = limit;
      std::vector<async::batch<per_row_scale<e4m3fn>>> batches;
      for (std::uint32_t index = 0; index < 6; ++index) {
        batches.push_back(
            make_batch<per_row_scale<e4m3fn>>(24, 128, index + 4U));
      }
      auto report = async::run_batches<per_row_scale<e4m3fn>>(
          pool, std::move(batches), options, mode);
      CHECK(report.outcomes.size() == 6);
      CHECK_MSG(report.peak_in_flight <= limit,
                "in-flight peak ", report.peak_in_flight, " exceeds limit ",
                limit);
      for (const auto& outcome : report.outcomes) {
        CHECK(outcome.is_delivered());
      }
      if (limit == 1) {
        CHECK(report.peak_in_flight == 1);
      }
    }
  }
}

TILECPP_TEST(async_worker_count_bounds_policy_threads) {
  constexpr std::size_t rows = 64;
  constexpr std::size_t columns = 32;

  for (const std::size_t workers : {std::size_t{1}, std::size_t{3}}) {
    async::thread_pool pool(workers);
    thread_recording_policy::reset();
    auto options = base_options();
    options.workers = workers;
    options.max_batches_in_flight = 1;
    auto report = async::run_batches<thread_recording_policy>(
        pool, make_batch_vector(make_batch<thread_recording_policy>(
                  rows, columns, 7U)),
        options, async::run_mode::sender);
    CHECK(report.outcomes[0].is_delivered());
    CHECK_MSG(thread_recording_policy::thread_count() <= workers,
              "work units ran on ", thread_recording_policy::thread_count(),
              " threads, pool has ", workers);
    CHECK_MSG(thread_recording_policy::thread_count() >= 1,
              "scale policy was never invoked");
    if (workers == 1) {
      CHECK(thread_recording_policy::thread_count() == 1);
    }
  }
}

// ---------------------------------------------------------------------------
// Cancellation at each stage
// ---------------------------------------------------------------------------

TILECPP_TEST(async_cancel_at_prepare_skips_all_units) {
  for (const auto mode :
       {async::run_mode::sender, async::run_mode::coroutine}) {
    gated_policy::reset(/*released=*/true);
    async::thread_pool pool(2);
    std::stop_source source;
    auto options = base_options();
    options.workers = 2;
    std::atomic<bool> quantize_seen{false};
    std::atomic<bool> deliver_seen{false};
    options.observe = [&](async::stage value) {
      if (value == async::stage::prepare) {
        source.request_stop();
      } else if (value == async::stage::quantize) {
        quantize_seen.store(true);
      } else {
        deliver_seen.store(true);
      }
    };

    auto report = async::run_batches<gated_policy>(
        pool, make_batch_vector(make_batch<gated_policy>(8, 16, 9U)), options,
        mode, source.get_token());
    CHECK(report.outcomes[0].is_stopped());
    CHECK(!report.outcomes[0].result.has_value());
    CHECK(!quantize_seen.load());
    CHECK(!deliver_seen.load());
    CHECK_MSG(gated_policy::completed() == 0,
              "no work unit may run after cancellation at prepare");
    CHECK(gated_policy::active() == 0);
  }
}

TILECPP_TEST(async_cancel_during_quantize_waits_for_child) {
  for (const auto mode :
       {async::run_mode::sender, async::run_mode::coroutine}) {
    gated_policy::reset(/*released=*/false);
    async::thread_pool pool(3);
    std::stop_source source;
    auto options = base_options();

    std::optional<async::batch_run_report> report;
    std::thread runner([&]() {
      report = async::run_batches<gated_policy>(
          pool, make_batch_vector(make_batch<gated_policy>(12, 16, 10U)),
          options, mode, source.get_token());
    });

    // The first work unit is inside the scale policy. Cancel while it is in
    // flight, then let it finish: the operation must wait for the child,
    // observe the stop request between units, and withhold the result.
    gated_policy::wait_until_entered();
    source.request_stop();
    gated_policy::release();
    runner.join();

    CHECK(report.has_value());
    if (report.has_value()) {
      CHECK(report->outcomes[0].is_stopped());
      CHECK(!report->outcomes[0].result.has_value());
    }
    CHECK_MSG(gated_policy::active() == 0,
              "a child work unit survived its parent");
    CHECK_MSG(gated_policy::completed() >= 1,
              "the in-flight unit should have completed before cancellation "
              "was observed");
    CHECK_MSG(gated_policy::completed() < 12,
              "cancellation must stop later units");
  }
}

TILECPP_TEST(async_cancel_at_deliver_drops_late_result) {
  for (const auto mode :
       {async::run_mode::sender, async::run_mode::coroutine}) {
    gated_policy::reset(/*released=*/true);
    async::thread_pool pool(2);
    std::stop_source source;
    auto options = base_options();
    options.workers = 2;
    std::atomic<bool> quantize_seen{false};
    options.observe = [&](async::stage value) {
      if (value == async::stage::quantize) {
        quantize_seen.store(true);
      }
      if (value == async::stage::deliver) {
        source.request_stop();
      }
    };

    auto report = async::run_batches<gated_policy>(
        pool, make_batch_vector(make_batch<gated_policy>(6, 16, 11U)), options,
        mode, source.get_token());
    CHECK(quantize_seen.load());
    CHECK(report.outcomes[0].is_stopped());
    CHECK_MSG(!report.outcomes[0].result.has_value(),
              "a late result must not be delivered after cancellation");
    CHECK(gated_policy::completed() == 6);
  }
}

TILECPP_TEST(async_pre_cancelled_token_produces_stopped_for_all_modes) {
  thread_recording_policy::reset();
  async::thread_pool pool(2);
  std::stop_source source;
  source.request_stop();
  auto options = base_options();

  for (const auto mode :
       {async::run_mode::sender, async::run_mode::coroutine}) {
    auto report = async::run_batches<thread_recording_policy>(
        pool,
        make_batch_vector(make_batch<thread_recording_policy>(4, 8, 12U)),
        options, mode,
        source.get_token());
    CHECK(report.outcomes[0].is_stopped());
    CHECK(!report.outcomes[0].result.has_value());
    CHECK(!report.outcomes[0].failure.has_value());
  }
  CHECK_MSG(thread_recording_policy::thread_count() == 0,
            "pre-cancelled batches must not run any unit");
}

// ---------------------------------------------------------------------------
// Error handling and withholding
// ---------------------------------------------------------------------------

TILECPP_TEST(async_failed_batch_withheld_other_batches_delivered) {
  async::thread_pool pool(2);
  auto options = base_options();
  options.max_batches_in_flight = 2;

  const auto good_reference =
      reference_quantize<magic_error_policy, tilecpp::scalar_backend>(
          make_uniform_batch<magic_error_policy>(4, 16, false));

  for (const auto mode :
       {async::run_mode::sender, async::run_mode::coroutine}) {
    // Recreate the vector: batches are consumed by a run.
    std::vector<async::batch<magic_error_policy>> fresh;
    fresh.push_back(make_uniform_batch<magic_error_policy>(4, 16, true));
    fresh.push_back(make_uniform_batch<magic_error_policy>(4, 16, false));

    auto report = async::run_batches<magic_error_policy>(
        pool, std::move(fresh), options, mode);
    CHECK(report.outcomes.size() == 2);
    CHECK_MSG(report.outcomes[0].is_failed(),
              "the failing batch must not be delivered");
    CHECK_MSG(!report.outcomes[0].result.has_value(),
              "a failed batch must not expose a result");
    if (report.outcomes[0].is_failed()) {
      CHECK(report.outcomes[0].failure->code == error_code::invalid_scale);
    }
    CHECK_MSG(report.outcomes[1].is_delivered(),
              "a failed batch must not stop later batches");
    if (report.outcomes[1].is_delivered()) {
      tilecpp_async_test::check_matches_reference(
          report.outcomes[1], good_reference, "later batch");
    }
  }
}

TILECPP_TEST(async_error_does_not_release_partial_result) {
  async::thread_pool pool(1);
  auto options = base_options();
  options.workers = 1;
  auto report = async::run_batches<magic_error_policy>(
      pool,
      make_batch_vector(make_uniform_batch<magic_error_policy>(3, 8, true)),
      options,
      async::run_mode::sender);
  CHECK(report.outcomes[0].is_failed());
  CHECK(!report.outcomes[0].result.has_value());
  CHECK(!report.outcomes[0].failure->message.empty());
}

// ---------------------------------------------------------------------------
// Structured concurrency and storage lifetime
// ---------------------------------------------------------------------------

TILECPP_TEST(async_no_child_survives_normal_completion) {
  gated_policy::reset(/*released=*/true);
  async::thread_pool pool(3);
  auto options = base_options();
  constexpr int rows = 15;
  auto report = async::run_batches<gated_policy>(
      pool, make_batch_vector(make_batch<gated_policy>(rows, 8, 13U)),
      options,
      async::run_mode::coroutine);
  CHECK(report.outcomes[0].is_delivered());
  CHECK_MSG(gated_policy::active() == 0,
            "a child work unit survived its parent");
  CHECK_MSG(gated_policy::completed() == rows,
            "every row unit must run exactly once, ran ",
            gated_policy::completed());
}

TILECPP_TEST(async_oversized_unit_size_still_processes_every_block) {
  // A unit size larger than the batch must not be clamped with an overflowing
  // addition; every block still has to be processed exactly once.
  async::thread_pool pool(2);
  async::execution_options options;
  options.workers = 2;
  options.unit_size = std::numeric_limits<std::size_t>::max();
  options.granularity = async::work_granularity::block;
  options.max_batches_in_flight = 1;

  const auto reference =
      reference_quantize<per_block_scale<e4m3fn, 8>,
                         tilecpp::scalar_backend>(
          make_batch<per_block_scale<e4m3fn, 8>>(4, 21, 16U));
  auto report = async::run_batches<per_block_scale<e4m3fn, 8>>(
      pool,
      make_batch_vector(make_batch<per_block_scale<e4m3fn, 8>>(4, 21, 16U)),
      options, async::run_mode::sender);
  CHECK(report.outcomes[0].is_delivered());
  tilecpp_async_test::check_matches_reference(report.outcomes[0], reference,
                                              "oversized block unit");
}

TILECPP_TEST(async_sequential_mode_uses_same_units_and_cancellation) {
  // Sequential mode is the reference for the asynchronous layer: it must honour
  // the same stage observer and the same stopped outcome without scheduling.
  std::stop_source source;
  int stages_seen = 0;
  async::execution_options options;
  options.unit_size = 2;
  options.workers = 1;
  options.observe = [&](async::stage value) {
    if (value == async::stage::prepare) {
      ++stages_seen;
      source.request_stop();
    }
  };
  async::thread_pool pool(1);
  auto report = async::run_batches<per_row_scale<e4m3fn>>(
      pool, make_batch_vector(make_batch<per_row_scale<e4m3fn>>(4, 4, 14U)),
      options,
      async::run_mode::sequential, source.get_token());
  CHECK(report.outcomes[0].is_stopped());
  CHECK(stages_seen == 1);
  CHECK(report.peak_in_flight == 1);
}

TILECPP_TEST(async_block_granularity_units_do_not_overlap_scales) {
  // Block units write one scale slot each; overlapping units would show up as a
  // mismatch against the synchronous reference under ASan/TSan, so verify the
  // bytes and scales for a wider trailing-block shape with several workers.
  async::thread_pool pool(4);
  async::execution_options options;
  options.workers = 4;
  options.unit_size = 1;
  options.granularity = async::work_granularity::block;
  options.max_batches_in_flight = 2;

  const auto reference =
      reference_quantize<per_block_scale<e4m3fn, 8>,
                         tilecpp::scalar_backend>(
          make_batch<per_block_scale<e4m3fn, 8>>(5, 37, 15U));
  auto report = async::run_batches<per_block_scale<e4m3fn, 8>>(
      pool,
      make_batch_vector(make_batch<per_block_scale<e4m3fn, 8>>(5, 37, 15U)),
      options,
      async::run_mode::sender);
  CHECK(report.outcomes[0].is_delivered());
  tilecpp_async_test::check_matches_reference(report.outcomes[0], reference,
                                              "block units");
}

TILECPP_TEST(scheduler_execution_policy_runs_kernels_in_parallel) {
  using sched_exec = tilecpp::scheduler_execution<
      async::thread_pool::scheduler_type,
      typename tilecpp::vectorized_sequential::backend>;
  static_assert(tilecpp::execution_policy<sched_exec>);
  static_assert(!tilecpp::sequential_execution_policy<sched_exec>);

  constexpr std::size_t rows = 64;
  constexpr std::size_t columns = 128;
  tilecpp::owning_buffer<float> input(rows * columns);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>(static_cast<int>(i % 41) - 20) * 0.25F;
  }
  const auto in_view =
      CHECKED(tilecpp::contiguous_matrix_view<const float>::create(
                  input.span(), rows, columns))
          .value();

  tilecpp::owning_buffer<std::uint8_t> seq_bytes(rows * columns);
  tilecpp::owning_buffer<float> seq_scales(rows);
  const auto seq_out =
      CHECKED(tilecpp::contiguous_matrix_view<std::uint8_t>::create(
                  seq_bytes.span(), rows, columns))
          .value();
  CHECKED((tilecpp::quantize_rows<e4m3fn, per_row_scale<e4m3fn>,
                                  tilecpp::vectorized_sequential>(
      in_view, seq_out, seq_scales.span())));

  async::thread_pool pool(4);
  tilecpp::owning_buffer<std::uint8_t> par_bytes(rows * columns);
  tilecpp::owning_buffer<float> par_scales(rows);
  const auto par_out =
      CHECKED(tilecpp::contiguous_matrix_view<std::uint8_t>::create(
                  par_bytes.span(), rows, columns))
          .value();
  sched_exec exec{pool.scheduler(), 4};
  CHECKED((tilecpp::quantize_rows<e4m3fn, per_row_scale<e4m3fn>, sched_exec>(
      in_view, par_out, par_scales.span(), exec)));

  for (std::size_t i = 0; i < rows * columns; ++i) {
    CHECK(seq_bytes[i] == par_bytes[i]);
  }
  for (std::size_t i = 0; i < rows; ++i) {
    CHECK(seq_scales[i] == par_scales[i]);
  }

  // Verify dequantize_rows also accepts the parallel P2300 scheduler policy
  // and rejects invalid scales cleanly without data races.
  tilecpp::owning_buffer<float> par_deq(rows * columns);
  const auto par_deq_view =
      CHECKED(tilecpp::contiguous_matrix_view<float>::create(
                  par_deq.span(), rows, columns))
          .value();
  CHECKED((tilecpp::dequantize_rows<e4m3fn, per_row_scale<e4m3fn>, sched_exec>(
      par_out, par_scales.span(), par_deq_view, exec)));

  par_scales[17] = -1.0F;
  CHECK_ERROR(
      (tilecpp::dequantize_rows<e4m3fn, per_row_scale<e4m3fn>, sched_exec>(
          par_out, par_scales.span(), par_deq_view, exec)),
      error_code::invalid_scale);
}

async::generator<async::batch<per_row_scale<e4m3fn>>> yield_test_batches(
    std::size_t count, std::size_t rows, std::size_t columns,
    std::atomic<std::size_t>& yielded) {
  for (std::size_t i = 0; i < count; ++i) {
    yielded.fetch_add(1, std::memory_order_relaxed);
    co_yield make_batch<per_row_scale<e4m3fn>>(rows, columns, 42U);
  }
}

TILECPP_TEST(streaming_generator_bounds_in_flight_and_matches_reference) {
  using policy = per_row_scale<e4m3fn>;
  constexpr std::size_t total_batches = 6;
  constexpr std::size_t rows = 16;
  constexpr std::size_t columns = 64;

  const auto expected = reference_quantize<policy, tilecpp::scalar_backend>(
      make_batch<policy>(rows, columns, 42U));

  for (const auto mode : {async::run_mode::sequential, async::run_mode::sender,
                          async::run_mode::coroutine}) {
    async::thread_pool pool(3);
    std::atomic<std::size_t> yielded{0};
    auto stream = yield_test_batches(total_batches, rows, columns, yielded);

    async::execution_options opts;
    opts.workers = 3;
    opts.unit_size = 4;
    opts.max_batches_in_flight = 2;

    std::size_t consumed = 0;
    const auto summary = async::run_streaming_batches<policy>(
        pool, std::move(stream),
        [&](std::size_t /*index*/, async::batch_outcome outcome) {
          CHECK(outcome.is_delivered());
          tilecpp_async_test::check_matches_reference(outcome, expected,
                                                      "streaming batch");
          ++consumed;
        },
        opts, mode);

    CHECK(summary.batches_processed == total_batches);
    CHECK(summary.delivered == total_batches);
    CHECK(summary.failed == 0U);
    CHECK(summary.stopped == 0U);
    CHECK(summary.peak_in_flight <= opts.max_batches_in_flight);
    CHECK(yielded.load() == total_batches);
    CHECK(consumed == total_batches);
  }
}

}  // namespace
