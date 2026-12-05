/// Milestone-3 batch and pipeline correctness tests.
///
/// These tests treat the whole-matrix synchronous kernel (`quantize_rows`) as
/// the reference and require the sequential batch path, the sender pipeline and
/// the coroutine task to reproduce its bytes and scales exactly, for per-row
/// and per-block scaling, scalar and SIMD backends, row and block work-unit
/// granularity. Concurrency semantics (in-flight limits, cancellation, error
/// injection, child lifetime) are in `test_async_concurrency.cpp`.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stop_token>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "async_test_utils.hpp"
#include "test_harness.hpp"
#include "tilecpp/tilecpp.hpp"

namespace {

namespace async = tilecpp::async;
using tilecpp::e4m3fn;
using tilecpp::error_code;
using tilecpp::matrix_view;
using tilecpp::per_block_scale;
using tilecpp::per_row_scale;

using scalar_batch = async::batch<per_row_scale<e4m3fn>>;
using scalar_scheduler = async::thread_pool::scheduler_type;
using tilecpp_async_test::check_matches_reference;
using tilecpp_async_test::make_batch_vector;
using tilecpp_async_test::make_batch;
using tilecpp_async_test::reference_quantize;

// The public asynchronous entry points are senders/tasks.
static_assert(stdexec::sender<decltype(async::quantize_batch_sender<
                  per_row_scale<e4m3fn>>(
    std::declval<scalar_scheduler>(), std::declval<scalar_batch>(),
    std::declval<async::execution_options>(),
    std::declval<std::stop_token>()))>);
static_assert(stdexec::sender<decltype(async::quantize_batch_task<
                  per_row_scale<e4m3fn>>(
    std::declval<scalar_scheduler>(), std::declval<scalar_batch>(),
    std::declval<async::execution_options>(),
    std::declval<std::stop_token>()))>);


/// A policy whose block layout does not tile the columns; batch creation must
/// reject it before allocating work.
struct broken_layout_policy {
  [[maybe_unused]] static constexpr std::string_view name = "broken";
  static std::size_t block_count(std::size_t columns) {
    return columns == 0 ? 0 : columns + 1;
  }
  static std::size_t block_extent(std::size_t) { return 1; }
  static float compute(std::span<const float>) { return 1.0F; }
};

/// A policy that always returns an invalid (negative) scale.
struct failing_scale_policy {
  [[maybe_unused]] static constexpr std::string_view name = "failing";
  [[maybe_unused]] static constexpr bool uses_max_abs_reduction = false;
  static std::size_t block_count(std::size_t columns) {
    return columns == 0 ? 0 : 1;
  }
  static std::size_t block_extent(std::size_t columns) { return columns; }
  static float compute(std::span<const float>) { return -1.0F; }
};

template <class Policy, class Backend>
void check_modes_match_reference(std::size_t rows, std::size_t columns,
                                 std::uint32_t seed,
                                 async::execution_options options) {
  async::thread_pool pool(options.workers);

  const auto reference =
      reference_quantize<Policy, Backend>(make_batch<Policy>(rows, columns, seed));

  // Sequential mode.
  {
    auto report = async::run_batches<Policy, Backend>(
        pool, make_batch_vector(make_batch<Policy>(rows, columns, seed)), options,
        async::run_mode::sequential);
    CHECK_MSG(report.outcomes.size() == 1, "sequential outcome count");
    check_matches_reference(report.outcomes[0], reference,
                                           "sequential");
  }

  // Sender pipeline and coroutine task, at several in-flight limits.
  for (const auto mode : {async::run_mode::sender, async::run_mode::coroutine}) {
    for (const std::size_t in_flight : {std::size_t{1}, std::size_t{3}}) {
      options.max_batches_in_flight = in_flight;
      auto report = async::run_batches<Policy, Backend>(
          pool, make_batch_vector(make_batch<Policy>(rows, columns, seed)), options, mode);
      CHECK_MSG(report.outcomes.size() == 1, "asynchronous outcome count");
      check_matches_reference(
          report.outcomes[0], reference,
          mode == async::run_mode::sender ? "sender" : "coroutine");
    }
  }
}

// ---------------------------------------------------------------------------
// Batch layout and validation
// ---------------------------------------------------------------------------

TILECPP_TEST(async_batch_layout) {
  {
    auto created = scalar_batch::create(3, 5);
    CHECK(created.has_value());
    scalar_batch value = std::move(*created);
    CHECK(value.valid());
    CHECK(value.rows() == 3);
    CHECK(value.columns() == 5);
    CHECK(value.blocks() == 1);
    CHECK(value.element_count() == 15);
    CHECK(value.scale_count() == 3);
    CHECK(value.input().rows() == 3);
    CHECK(value.input().columns() == 5);
    CHECK(value.quantized().rows() == 3);
    CHECK(value.quantized().columns() == 5);
    CHECK(value.scales().size() == 3);
  }
  {
    auto created = async::batch<per_block_scale<e4m3fn, 4>>::create(3, 10);
    CHECK(created.has_value());
    auto value = std::move(*created);
    CHECK(value.blocks() == 3);
    CHECK(value.scale_count() == 9);
    CHECK(value.element_count() == 30);
  }
  {
    for (const auto& [rows, columns] :
         {std::pair<std::size_t, std::size_t>{0, 5},
          std::pair<std::size_t, std::size_t>{4, 0},
          std::pair<std::size_t, std::size_t>{0, 0}}) {
      auto created = scalar_batch::create(rows, columns);
      CHECK(created.has_value());
      CHECK(created->element_count() == 0);
      CHECK(created->scale_count() == 0);
      CHECK(created->valid());
    }
  }
  {
    scalar_batch moved = make_batch<per_row_scale<e4m3fn>>(2, 2, 1);
    scalar_batch empty = std::move(moved);
    CHECK(!moved.valid());
    CHECK(moved.rows() == 0);
    CHECK(moved.columns() == 0);
    CHECK(empty.valid());
  }
}

TILECPP_TEST(async_batch_dimension_overflow_rejected) {
  constexpr std::size_t maximum = std::numeric_limits<std::size_t>::max();
  CHECK_ERROR(scalar_batch::create(maximum, 2),
              error_code::invalid_dimensions);
  CHECK_ERROR(scalar_batch::create(2, maximum / 2 + 2),
              error_code::invalid_dimensions);
  CHECK_ERROR(scalar_batch::create(maximum / 2 + 1, 4),
              error_code::invalid_dimensions);
}

TILECPP_TEST(async_batch_inconsistent_scale_layout_rejected) {
  // A policy whose block count does not tile the columns is rejected when the
  // batch allocates its scale storage, before any work can run.
  CHECK_ERROR(async::batch<broken_layout_policy>::create(2, 4),
              error_code::unsupported_input);
}

// ---------------------------------------------------------------------------
// Correctness against the synchronous reference
// ---------------------------------------------------------------------------

TILECPP_TEST(async_sequential_matches_reference_per_row) {
  async::execution_options options;
  options.unit_size = 2;
  options.workers = 2;
  check_modes_match_reference<per_row_scale<e4m3fn>, tilecpp::scalar_backend>(
      7, 70, 11U, options);
}

TILECPP_TEST(async_sequential_matches_reference_per_block) {
  async::execution_options options;
  options.unit_size = 2;
  options.workers = 2;
  check_modes_match_reference<per_block_scale<e4m3fn, 16>,
                              tilecpp::scalar_backend>(6, 70, 23U, options);
}

TILECPP_TEST(async_sequential_matches_reference_scalar_per_block_32) {
  async::execution_options options;
  options.unit_size = 1;
  options.workers = 3;
  check_modes_match_reference<per_block_scale<e4m3fn, 32>,
                              tilecpp::scalar_backend>(5, 100, 37U, options);
}

TILECPP_TEST(async_block_granularity_matches_reference) {
  async::execution_options options;
  options.granularity = async::work_granularity::block;
  options.unit_size = 3;
  options.workers = 3;
  options.max_batches_in_flight = 2;
  check_modes_match_reference<per_block_scale<e4m3fn, 8>,
                              tilecpp::scalar_backend>(7, 45, 41U, options);
}

TILECPP_TEST(async_simd_backend_matches_reference) {
  using vector_backend = typename tilecpp::vectorized_sequential::backend;
  async::execution_options options;
  options.unit_size = 2;
  options.workers = 3;
  options.max_batches_in_flight = 2;
  check_modes_match_reference<per_row_scale<e4m3fn>, vector_backend>(
      9, 130, 53U, options);
  check_modes_match_reference<per_block_scale<e4m3fn, 64>, vector_backend>(
      9, 130, 59U, options);
}

TILECPP_TEST(async_empty_and_single_row_batches) {
  async::thread_pool pool(2);
  async::execution_options options;
  options.workers = 2;
  options.unit_size = 4;

  for (const auto mode : {async::run_mode::sequential, async::run_mode::sender,
                          async::run_mode::coroutine}) {
    auto empty_report = async::run_batches<per_row_scale<e4m3fn>>(
        pool, make_batch_vector(make_batch<per_row_scale<e4m3fn>>(0, 0, 1)),
        options, mode);
    CHECK(empty_report.outcomes.size() == 1);
    CHECK(empty_report.outcomes[0].is_delivered());
    if (empty_report.outcomes[0].is_delivered()) {
      CHECK(empty_report.outcomes[0].result->element_count() == 0);
      CHECK(empty_report.outcomes[0].result->scale_count() == 0);
    }

    auto single_report = async::run_batches<per_row_scale<e4m3fn>>(
        pool, make_batch_vector(make_batch<per_row_scale<e4m3fn>>(1, 9, 2)),
        options, mode);
    CHECK(single_report.outcomes.size() == 1);
    CHECK(single_report.outcomes[0].is_delivered());
  }
}

TILECPP_TEST(async_result_owns_storage_after_run) {
  async::thread_pool pool(2);
  async::execution_options options;
  options.workers = 2;
  options.unit_size = 2;

  std::optional<async::batch_result> delivered;
  {
    auto report = async::run_batches<per_row_scale<e4m3fn>>(
        pool, make_batch_vector(make_batch<per_row_scale<e4m3fn>>(4, 12, 3)),
        options,
        async::run_mode::coroutine);
    CHECK(report.outcomes[0].is_delivered());
    delivered = std::move(report.outcomes[0].result);
    // `report` and the moved-from batch storage go out of scope here; the
    // delivered result shares (and therefore retains) the backing storage.
  }
  CHECK(delivered.has_value());
  if (delivered.has_value()) {
    CHECK(delivered->rows() == 4);
    CHECK(delivered->columns() == 12);
    CHECK(delivered->quantized().rows() == 4);
    CHECK(delivered->scales().size() == 4);
    for (std::size_t row = 0; row < 4; ++row) {
      for (std::size_t column = 0; column < 12; ++column) {
        CHECK(delivered->quantized()(row, column) <= 0xFEU);
      }
    }
  }
}

TILECPP_TEST(async_multiple_batches_keep_submission_order) {
  async::thread_pool pool(2);
  async::execution_options options;
  options.workers = 2;
  options.unit_size = 1;
  options.max_batches_in_flight = 2;

  std::vector<scalar_batch> batches;
  batches.push_back(make_batch<per_row_scale<e4m3fn>>(2, 5, 1));
  batches.push_back(make_batch<per_row_scale<e4m3fn>>(3, 4, 2));
  batches.push_back(make_batch<per_row_scale<e4m3fn>>(4, 3, 3));
  auto report = async::run_batches<per_row_scale<e4m3fn>>(
      pool, std::move(batches), options, async::run_mode::sender);
  CHECK(report.outcomes.size() == 3);
  for (const auto& outcome : report.outcomes) {
    CHECK(outcome.is_delivered());
  }
  CHECK(report.outcomes[0].result->rows() == 2);
  CHECK(report.outcomes[1].result->rows() == 3);
  CHECK(report.outcomes[2].result->rows() == 4);
}

// ---------------------------------------------------------------------------
// Public sender/task API and asynchronous error/stopped channels
// ---------------------------------------------------------------------------

TILECPP_TEST(async_sender_and_task_public_api) {
  async::thread_pool pool(2);
  async::execution_options options;
  options.workers = 2;
  options.unit_size = 2;

  const auto reference = reference_quantize<per_row_scale<e4m3fn>,
                                             tilecpp::scalar_backend>(
      make_batch<per_row_scale<e4m3fn>>(5, 6, 71U));

  {
    auto sender = async::quantize_batch_sender<per_row_scale<e4m3fn>>(
        pool.scheduler(), make_batch<per_row_scale<e4m3fn>>(5, 6, 71U),
        options);
    auto value = stdexec::sync_wait(std::move(sender));
    CHECK(value.has_value());
    if (value.has_value()) {
      auto& result = std::get<0>(*value);
      CHECK(result.rows() == 5);
      check_matches_reference(async::batch_outcome::delivered(result),
                              reference, "sync_wait sender");
    }
  }
  {
    auto task = async::quantize_batch_task<per_row_scale<e4m3fn>>(
        pool.scheduler(), make_batch<per_row_scale<e4m3fn>>(5, 6, 71U),
        options);
    auto value = stdexec::sync_wait(std::move(task));
    CHECK(value.has_value());
    if (value.has_value()) {
      auto& outcome = std::get<0>(*value);
      CHECK(outcome.is_delivered());
      check_matches_reference(outcome, reference, "sync_wait task");
    }
  }
}

TILECPP_TEST(async_sender_reports_validation_error) {
  async::thread_pool pool(1);
  async::execution_options options;
  options.workers = 1;
  options.unit_size = 1;
  auto sender = async::quantize_batch_sender<failing_scale_policy>(
      pool.scheduler(), make_batch<failing_scale_policy>(2, 3, 5U), options);
  try {
    stdexec::sync_wait(std::move(sender));
    CHECK_MSG(false, "failing scale policy must surface an asynchronous error");
  } catch (const tilecpp::error& failure) {
    CHECK(failure.code == error_code::invalid_scale);
  }
}

TILECPP_TEST(async_sender_and_task_report_cancellation_distinctly) {
  async::thread_pool pool(1);
  async::execution_options options;
  options.workers = 1;
  options.unit_size = 1;
  std::stop_source source;
  source.request_stop();

  {
    auto sender = async::quantize_batch_sender<per_row_scale<e4m3fn>>(
        pool.scheduler(), make_batch<per_row_scale<e4m3fn>>(2, 3, 5U), options,
        source.get_token());
    auto value = stdexec::sync_wait(std::move(sender));
    CHECK_MSG(!value.has_value(), "cancelled sender must complete stopped");
  }
  {
    auto task = async::quantize_batch_task<per_row_scale<e4m3fn>>(
        pool.scheduler(), make_batch<per_row_scale<e4m3fn>>(2, 3, 5U), options,
        source.get_token());
    auto value = stdexec::sync_wait(std::move(task));
    CHECK_MSG(!value.has_value(), "cancelled task must complete stopped");
  }
}

TILECPP_TEST(async_moved_from_batch_rejected_as_error) {
  async::thread_pool pool(1);
  async::execution_options options;
  scalar_batch moved = make_batch<per_row_scale<e4m3fn>>(2, 2, 1);
  scalar_batch owner = std::move(moved);
  (void)owner;

  auto sender = async::quantize_batch_sender<per_row_scale<e4m3fn>>(
      pool.scheduler(), std::move(moved), options);
  try {
    stdexec::sync_wait(std::move(sender));
    CHECK_MSG(false, "a moved-from batch must be rejected");
  } catch (const tilecpp::error& failure) {
    CHECK(failure.code == error_code::unsupported_input);
  }
}

TILECPP_TEST(async_invalid_options_rejected) {
  async::thread_pool pool(1);
  async::execution_options options;
  options.unit_size = 0;
  auto report = async::run_batches<per_row_scale<e4m3fn>>(
      pool, make_batch_vector(make_batch<per_row_scale<e4m3fn>>(2, 2, 1)),
      options,
      async::run_mode::sender);
  CHECK(report.outcomes.size() == 1);
  CHECK(report.outcomes[0].is_failed());
  if (report.outcomes[0].is_failed()) {
    CHECK(report.outcomes[0].failure->code == error_code::unsupported_input);
  }

  options = {};
  options.max_batches_in_flight = 0;
  auto report_two = async::run_batches<per_row_scale<e4m3fn>>(
      pool, make_batch_vector(make_batch<per_row_scale<e4m3fn>>(2, 2, 1)),
      options,
      async::run_mode::coroutine);
  CHECK(report_two.outcomes[0].is_failed());
}

}  // namespace
