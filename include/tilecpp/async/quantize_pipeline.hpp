#pragma once

/// \file
/// Asynchronous quantization: sender pipeline, coroutine task and batch runner.
///
/// Three execution modes run the same numerical work:
///
///  - `run_mode::sequential` runs the work units one after another, with the
///    same unit boundary and the same kernels as the asynchronous modes. The
///    plain `quantize_rows` call remains the correctness reference.
///  - `run_mode::sender` builds a single-schedule P2300 stdexec sender
///    pipeline per batch:
///    `schedule(pool) | then(prepare+quantize) | bulk(par) | let_value(deliver)`.
///    Staying on the pool's completion scheduler avoids redundant thread-pool
///    hops between stages. Batches are driven concurrently up to
///    `execution_options::max_batches_in_flight`.
///  - `run_mode::coroutine` runs an `stdexec::task<batch_outcome>` per batch
///    that `co_await`s the same P2300 pipeline sender.
///
/// Lifetime: a batch operation owns the batch storage from the moment the batch
/// is moved into the operation until the terminal receiver completes. Work
/// units write disjoint output regions and scale slots; inputs are read through
/// const views only. The quantize stage (stdexec bulk) completes only after
/// every child work unit has finished, so the deliver stage cannot observe
/// in-flight children.
///
/// Errors: validation failures from a stage travel through the sender error
/// channel as `tilecpp::error` (the coroutine task turns them into a failed
/// `batch_outcome` in its value channel, because that is how a task reports a
/// value). Cancellation travels through the distinct stopped channel; a
/// stopped batch never becomes a delivered result. No exception escapes a
/// pipeline: worker exceptions are contained and reported as errors.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

#include <exec/variant_sender.hpp>
#include <stdexec/execution.hpp>

#include "tilecpp/async/batch.hpp"
#include "tilecpp/async/config.hpp"
#include "tilecpp/async/generator.hpp"
#include "tilecpp/async/thread_pool.hpp"
#include "tilecpp/execution/sequential.hpp"
#include "tilecpp/quantization/quantize.hpp"
#include "tilecpp/quantization/scale_policy.hpp"

namespace tilecpp::async {

/// Per-batch execution record produced by the batch runner.
struct batch_run_report {
  /// One outcome per submitted batch, in submission order.
  std::vector<batch_outcome> outcomes;
  /// Time from work start to terminal completion for each batch, in the same
  /// order. Batches waiting for an in-flight slot are not included; wall time
  /// and throughput account for the pipeline as a whole.
  std::vector<std::chrono::nanoseconds> latencies;
  /// Time spent from starting the first batch to completing the last one.
  std::chrono::nanoseconds wall_time{};
  /// Largest number of batch operations started but not yet completed.
  std::size_t peak_in_flight = 0;
};

namespace detail {

/// Shared state of one batch operation.
///
/// The storage pointer keeps the batch alive until the operation's frame or
/// sender op state is destroyed.  Instead of heap-allocating a `unit_count`
/// vector of error slots on every batch, failures are recorded lazily under a
/// cold mutex that is never touched on the happy path; the lowest-index
/// failing unit always wins, keeping error reporting deterministic under
/// concurrency.
struct pipeline_state {
  std::shared_ptr<batch_storage> storage{};
  execution_options options{};
  std::stop_token token{};
  std::size_t unit_count = 0;
  std::atomic<bool> cancelled{false};
  std::atomic<bool> skip_work{false};
  std::optional<error> prepare_failure{};
  std::mutex failure_mutex{};
  std::size_t first_failure_unit = std::numeric_limits<std::size_t>::max();
  std::optional<error> first_failure{};
};

using state_ptr = std::shared_ptr<pipeline_state>;

using delivery_sender = exec::variant_sender<
    decltype(stdexec::just(std::declval<batch_result>())),
    decltype(stdexec::just_error(std::declval<error>())),
    decltype(stdexec::just_stopped())>;

/// Builds shared operation state without allocating per-unit error vectors.
[[nodiscard]] inline state_ptr make_pipeline_state(
    std::shared_ptr<batch_storage> storage, execution_options options,
    std::stop_token token) {
  auto state = std::make_shared<pipeline_state>();
  state->storage = std::move(storage);
  state->options = std::move(options);
  state->token = token;

  if (state->storage && state->storage->rows != 0 &&
      state->storage->columns != 0 && state->options.unit_size != 0) {
    const std::size_t total = state->options.granularity ==
                                      work_granularity::row
                                  ? state->storage->rows
                                  : state->storage->rows * state->storage->blocks;
    state->unit_count = unit_count(total, state->options.unit_size);
  }
  return state;
}

inline void record_unit_failure(pipeline_state& state, std::size_t unit,
                                error failure) noexcept {
  const std::lock_guard<std::mutex> lock(state.failure_mutex);
  if (!state.first_failure.has_value() || unit < state.first_failure_unit) {
    state.first_failure_unit = unit;
    state.first_failure = std::move(failure);
  }
}

[[nodiscard]] inline std::optional<error> take_first_failure(
    pipeline_state& state) {
  return std::move(state.first_failure);
}

inline void notify_stage(pipeline_state& state, stage value) {
  if (state.options.observe) {
    state.options.observe(value);
  }
}

[[nodiscard]] inline bool cancellation_observed(pipeline_state& state) {
  return state.token.stop_requested() ||
         state.cancelled.load(std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Work units
// ---------------------------------------------------------------------------

/// Quantizes `unit_size` complete rows through the synchronous kernel, using a
/// contiguous `std::layout_right` `std::mdspan`-backed view over the batch
/// sub-slice.
template <class Backend, class ScalePolicy>
void run_row_unit(pipeline_state& state, std::size_t unit) {
  batch_storage& storage = *state.storage;
  const std::size_t first = unit * state.options.unit_size;
  const std::size_t count =
      std::min(state.options.unit_size, storage.rows - first);
  const std::size_t offset = first * storage.columns;
  const std::size_t elements = count * storage.columns;

  const auto input = *contiguous_matrix_view<const float>::create(
      storage.input.span().subspan(offset, elements), count, storage.columns);
  auto output = *contiguous_matrix_view<std::uint8_t>::create(
      storage.output.span().subspan(offset, elements), count, storage.columns);
  const auto scale_offset = first * storage.blocks;
  const std::span<float> scales(storage.scales.data() + scale_offset,
                                count * storage.blocks);

  const auto status =
      tilecpp::quantize_rows<e4m3fn, ScalePolicy, sequential_execution<Backend>>(
          input, output, scales);
  if (!status) [[unlikely]] {
    record_unit_failure(state, unit, status.error());
  }
}

/// Quantizes `unit_size` complete scale blocks. Each block is an independent
/// (row, block) cell: its scale and output slice have no overlap with any other
/// unit. The conversion backend calls are the same ones the synchronous kernel
/// uses, including its double-precision rounding points.
template <class Backend, class ScalePolicy>
void run_block_unit(pipeline_state& state, std::size_t unit) {
  batch_storage& storage = *state.storage;
  const std::size_t first = unit * state.options.unit_size;
  const std::size_t total = storage.rows * storage.blocks;
  // `unit_size` is caller-supplied and may exceed the outstanding block count;
  // add only the blocks that remain so the addition cannot overflow size_t.
  const std::size_t remaining = total - first;
  const std::size_t last =
      first + std::min(state.options.unit_size, remaining);
  const std::size_t extent = ScalePolicy::block_extent(storage.columns);

  for (std::size_t index = first; index < last; ++index) {
    const std::size_t row = index / storage.blocks;
    const std::size_t block = index % storage.blocks;
    const std::size_t begin = block * extent;
    const std::size_t length =
        std::min(extent, storage.columns - begin);
    const std::size_t offset = row * storage.columns + begin;
    const std::span<const float> source =
        storage.input.span().subspan(offset, length);
    const std::span<std::uint8_t> destination =
        storage.output.span().subspan(offset, length);

    const float scale =
        Backend::template segment_scale<e4m3fn, ScalePolicy>(source);
    if constexpr (!guaranteed_valid_scale_policy<ScalePolicy, e4m3fn>) {
      if (!tilecpp::detail::is_valid_scale_value(scale)) [[unlikely]] {
        record_unit_failure(
            state, unit,
            tilecpp::detail::make_invalid_scale_error(scale, "quantize_batch"));
        return;
      }
    }
    storage.scales[index] = scale;
    Backend::template quantize_block<e4m3fn>(source, destination, scale);
  }
}

template <class Backend, class ScalePolicy>
void run_work_unit(pipeline_state& state, std::size_t unit) {
  if (state.options.granularity == work_granularity::row) {
    run_row_unit<Backend, ScalePolicy>(state, unit);
  } else {
    run_block_unit<Backend, ScalePolicy>(state, unit);
  }
}

/// Runs one unit, containing any exception it may throw inside the pool worker.
///
/// Backends and custom scale policies are user-supplied types. A throwing
/// policy must not be able to escape `stdexec::bulk` (which would terminate the
/// worker); it is reported through the same error channel as a validation
/// failure instead.
template <class Backend, class ScalePolicy>
void run_unit_guarded(pipeline_state& state, std::size_t unit) noexcept {
  try {
    run_work_unit<Backend, ScalePolicy>(state, unit);
  } catch (const std::exception& failure) {
    record_unit_failure(
        state, unit,
        error{error_code::unsupported_input,
              std::string("quantize_batch: work unit threw an exception: ") +
                  failure.what()});
  } catch (...) {
    record_unit_failure(
        state, unit,
        error{error_code::unsupported_input,
              "quantize_batch: work unit threw a non-standard exception"});
  }
}

// ---------------------------------------------------------------------------
// Single-schedule P2300 stage pipeline
// ---------------------------------------------------------------------------

/// Runs prepare -> parallel bulk quantize -> deliver on a single
/// `stdexec::schedule(scheduler)` entry.
///
/// Keeping `then` -> `bulk` directly attached to `schedule(scheduler)` preserves
/// the thread pool's P2300 completion scheduler across stages, eliminating two
/// redundant thread-pool queue round-trips per batch while preserving the exact
/// stage ordering, join semantics, error channel and distinct stopped outcome.
template <class Backend, class ScalePolicy>
[[nodiscard]] auto fused_batch_pipeline(const auto& scheduler,
                                        state_ptr state) {
  const std::size_t units = state->unit_count;
  return stdexec::schedule(scheduler) |
         stdexec::then([state]() {
           auto valid = validate_options(state->options);
           if (!valid) [[unlikely]] {
             state->prepare_failure = std::move(valid.error());
             state->skip_work.store(true, std::memory_order_relaxed);
             return;
           }
           if (!state->storage) [[unlikely]] {
             state->prepare_failure = error{
                 error_code::unsupported_input,
                 "quantize_batch: the batch has no storage (moved-from)"};
             state->skip_work.store(true, std::memory_order_relaxed);
             return;
           }
           notify_stage(*state, stage::prepare);
           if (state->token.stop_requested()) [[unlikely]] {
             state->cancelled.store(true, std::memory_order_relaxed);
             state->skip_work.store(true, std::memory_order_relaxed);
             return;
           }
           notify_stage(*state, stage::quantize);
           if (state->token.stop_requested()) [[unlikely]] {
             state->cancelled.store(true, std::memory_order_relaxed);
             state->skip_work.store(true, std::memory_order_relaxed);
           }
         }) |
         stdexec::bulk(stdexec::par, units, [state](std::size_t unit) {
           if (state->skip_work.load(std::memory_order_relaxed)) [[unlikely]] {
             return;
           }
           if (state->token.stop_requested()) [[unlikely]] {
             state->cancelled.store(true, std::memory_order_relaxed);
             return;
           }
           run_unit_guarded<Backend, ScalePolicy>(*state, unit);
         }) |
         stdexec::let_value([state]() -> delivery_sender {
           if (state->prepare_failure.has_value()) [[unlikely]] {
             return stdexec::just_error(std::move(*state->prepare_failure));
           }
           if (cancellation_observed(*state)) [[unlikely]] {
             return stdexec::just_stopped();
           }
           if (auto failure = take_first_failure(*state)) [[unlikely]] {
             return stdexec::just_error(std::move(*failure));
           }
           notify_stage(*state, stage::deliver);
           if (cancellation_observed(*state)) [[unlikely]] {
             return stdexec::just_stopped();
           }
           // Release the FP32 input buffer (80% of payload RAM) before
           // delivering the read-only quantized result.
           state->storage->input = owning_buffer<float>{};
           return stdexec::just(batch_access::make_result(state->storage));
         });
}

/// Sequential equivalent of the three stages, using the same unit functions.
template <class Backend, class ScalePolicy>
[[nodiscard]] batch_outcome run_sequential_stages(state_ptr state) {
  auto valid = validate_options(state->options);
  if (!valid) {
    return batch_outcome::failed(std::move(valid.error()));
  }
  if (!state->storage) {
    return batch_outcome::failed(error{
        error_code::unsupported_input,
        "quantize_batch: the batch has no storage (moved-from)"});
  }

  notify_stage(*state, stage::prepare);
  if (state->token.stop_requested()) {
    return batch_outcome::stopped();
  }

  notify_stage(*state, stage::quantize);
  for (std::size_t unit = 0; unit < state->unit_count; ++unit) {
    if (state->token.stop_requested()) {
      state->cancelled.store(true, std::memory_order_relaxed);
      break;
    }
    run_unit_guarded<Backend, ScalePolicy>(*state, unit);
  }
  if (cancellation_observed(*state)) {
    return batch_outcome::stopped();
  }
  if (auto failure = take_first_failure(*state)) {
    return batch_outcome::failed(std::move(*failure));
  }

  notify_stage(*state, stage::deliver);
  if (state->token.stop_requested()) {
    return batch_outcome::stopped();
  }
  state->storage->input = owning_buffer<float>{};
  return batch_outcome::delivered(batch_access::make_result(state->storage));
}

}  // namespace detail

/// Runs one batch sequentially with the configured work-unit granularity.
///
/// This is the reference execution mode for the asynchronous layer: it uses the
/// same unit split, kernels, error slots and cancellation checks, but without a
/// scheduler. Its result is bit-identical to the concurrent modes for the same
/// numerical and scaling policies, and to a whole-matrix `quantize_rows` call.
template <class ScalePolicy = per_row_scale<e4m3fn>,
          class Backend = scalar_backend>
[[nodiscard]] batch_outcome run_batch_sequential(
    batch<ScalePolicy> input, execution_options options = {},
    std::stop_token token = {}) {
  auto state = detail::make_pipeline_state(
      detail::batch_access::take(std::move(input)), std::move(options), token);
  return detail::run_sequential_stages<Backend, ScalePolicy>(state);
}

/// Sender pipeline for one batch.
///
/// Completes with `batch_result` on success, `tilecpp::error` on a validation
/// failure, and stopped when cancellation is observed before delivery. The
/// returned sender owns the batch storage through its operation state.
template <class ScalePolicy = per_row_scale<e4m3fn>,
          class Backend = scalar_backend, class Scheduler>
  requires stdexec::scheduler<Scheduler>
[[nodiscard]] auto quantize_batch_sender(Scheduler scheduler,
                                         batch<ScalePolicy> input,
                                         execution_options options = {},
                                         std::stop_token token = {}) {
  auto state = detail::make_pipeline_state(
      detail::batch_access::take(std::move(input)), std::move(options), token);
  return detail::fused_batch_pipeline<Backend, ScalePolicy>(scheduler,
                                                          std::move(state));
}

/// Coroutine composition of the same P2300 pipeline.
///
/// Errors from the pipeline sender are caught and returned as a failed
/// `batch_outcome`; cancellation propagates as the task's stopped completion.
/// The coroutine frame keeps the batch storage alive until it completes.
template <class ScalePolicy = per_row_scale<e4m3fn>,
          class Backend = scalar_backend, class Scheduler>
  requires stdexec::scheduler<Scheduler>
[[nodiscard]] stdexec::task<batch_outcome> quantize_batch_task(
    Scheduler scheduler, batch<ScalePolicy> input, execution_options options = {},
    std::stop_token token = {}) {
  auto state = detail::make_pipeline_state(
      detail::batch_access::take(std::move(input)), std::move(options), token);
  try {
    co_return batch_outcome::delivered(
        co_await detail::fused_batch_pipeline<Backend, ScalePolicy>(
            scheduler, std::move(state)));
  } catch (const error& failure) {
    co_return batch_outcome::failed(failure);
  }
}

namespace detail {

struct completion_slot {
  std::optional<batch_outcome> outcome{};
  std::chrono::steady_clock::time_point started{};
  std::chrono::steady_clock::time_point finished{};
};

/// Contiguous RAII storage for non-movable P2300 operation states.
///
/// Replaces `N` separate `new operation_type(...)` heap allocations with a
/// single aligned allocation while keeping every operation state pinned at a
/// fixed address for its entire lifetime.
template <class Operation>
class pinned_operation_array {
 public:
  explicit pinned_operation_array(std::size_t capacity)
      : capacity_(capacity),
        raw_(capacity == 0
                 ? nullptr
                 : static_cast<std::byte*>(::operator new[](
                       capacity * sizeof(Operation),
                       std::align_val_t{alignof(Operation)}))) {}

  pinned_operation_array(const pinned_operation_array&) = delete;
  pinned_operation_array& operator=(const pinned_operation_array&) = delete;
  pinned_operation_array(pinned_operation_array&&) = delete;
  pinned_operation_array& operator=(pinned_operation_array&&) = delete;

  ~pinned_operation_array() {
    for (std::size_t index = constructed_; index > 0; --index) {
      slot_ptr(index - 1)->~Operation();
    }
    if (raw_ != nullptr) {
      ::operator delete[](raw_, std::align_val_t{alignof(Operation)});
    }
  }

  template <class Factory>
  void emplace_next(Factory&& factory) {
    ::new (static_cast<void*>(slot_ptr(constructed_)))
        Operation(std::forward<Factory>(factory)());
    ++constructed_;
  }

  [[nodiscard]] Operation& operator[](std::size_t index) noexcept {
    return *slot_ptr(index);
  }

 private:
  [[nodiscard]] Operation* slot_ptr(std::size_t index) noexcept {
    return std::launder(
        reinterpret_cast<Operation*>(raw_ + index * sizeof(Operation)));
  }

  std::size_t capacity_ = 0;
  std::size_t constructed_ = 0;
  std::byte* raw_ = nullptr;
};

/// Terminal receiver for the batch runner.
///
/// It accepts every completion the two pipeline shapes can produce: a
/// `batch_result` from a sender pipeline, a `batch_outcome` from a coroutine
/// task, a `tilecpp::error` from a sender stage, an `exception_ptr` for an
/// unexpected exception, and the stopped completion for cancellation.
struct driver_receiver {
  using receiver_concept = stdexec::receiver_t;
  using scheduler_type = thread_pool::scheduler_type;

  /// The coroutine task type needs a start scheduler from its receiver
  /// environment; the sender pipeline is scheduler-complete on its own.
  /// Providing it for both keeps one terminal receiver for the two modes.
  struct environment {
    scheduler_type scheduler;

    [[nodiscard]] scheduler_type query(
        stdexec::get_scheduler_t /*tag*/) const noexcept {
      return scheduler;
    }

    [[nodiscard]] scheduler_type query(
        stdexec::get_start_scheduler_t /*tag*/) const noexcept {
      return scheduler;
    }
  };

  completion_slot* slot = nullptr;
  std::mutex* mutex = nullptr;
  std::condition_variable* condition = nullptr;
  std::size_t* completed = nullptr;
  scheduler_type scheduler;

  [[nodiscard]] environment get_env() const noexcept {
    return environment{scheduler};
  }

  void set_value(batch_result result) noexcept {
    finish(batch_outcome::delivered(std::move(result)));
  }

  void set_value(batch_outcome outcome) noexcept { finish(std::move(outcome)); }

  void set_error(error failure) noexcept {
    finish(batch_outcome::failed(std::move(failure)));
  }

  void set_error(std::exception_ptr failure) noexcept {
    finish(batch_outcome::failed(describe_exception(failure)));
  }

  void set_stopped() noexcept { finish(batch_outcome::stopped()); }

 private:
  [[nodiscard]] static error describe_exception(
      const std::exception_ptr& failure) noexcept {
    try {
      std::rethrow_exception(failure);
    } catch (const error& tilecpp_error) {
      return tilecpp_error;
    } catch (const std::exception& exception) {
      return error{error_code::unsupported_input,
                   std::string("quantize_batch: asynchronous exception: ") +
                       exception.what()};
    } catch (...) {
      return error{error_code::unsupported_input,
                   "quantize_batch: asynchronous non-standard exception"};
    }
  }

  void finish(batch_outcome outcome) noexcept {
    {
      const std::lock_guard<std::mutex> lock(*mutex);
      slot->outcome = std::move(outcome);
      slot->finished = std::chrono::steady_clock::now();
      ++*completed;
    }
    condition->notify_one();
  }
};

/// Drives a fixed set of batch senders with a window of at most `limit`
/// operations in flight.
///
/// All operation states are emplaced into one contiguous pinned array up front
/// (stdexec operation states are non-movable), and only `limit` of them are
/// started at a time; each completion admits the next batch.
template <class MakeSender>
[[nodiscard]] batch_run_report run_windowed_batches(
    std::size_t count, std::size_t limit, thread_pool::scheduler_type scheduler,
    MakeSender make) {
  batch_run_report report;
  report.outcomes.reserve(count);
  report.latencies.reserve(count);

  if (count == 0) {
    return report;
  }
  limit = std::max<std::size_t>(limit, 1);
  limit = std::min(limit, count);

  using sender_type = decltype(make(std::size_t{0}));
  using operation_type = decltype(stdexec::connect(
      std::declval<sender_type>(), std::declval<driver_receiver>()));
  static_assert(stdexec::sender<sender_type>);

  std::vector<completion_slot> slots(count);
  std::mutex mutex;
  std::condition_variable condition;
  std::size_t completed = 0;

  pinned_operation_array<operation_type> operations(count);
  for (std::size_t index = 0; index < count; ++index) {
    operations.emplace_next([&]() {
      return stdexec::connect(
          make(index),
          driver_receiver{&slots[index], &mutex, &condition, &completed,
                          scheduler});
    });
  }

  const auto run_start = std::chrono::steady_clock::now();
  std::size_t next = 0;
  std::size_t active = 0;
  std::size_t accounted = 0;

  while (accounted < count) {
    while (next < count && active < limit) {
      slots[next].started = std::chrono::steady_clock::now();
      stdexec::start(operations[next]);
      ++next;
      ++active;
      report.peak_in_flight = std::max(report.peak_in_flight, active);
    }

    if (accounted == count) {
      break;
    }

    std::unique_lock<std::mutex> lock(mutex);
    condition.wait(lock, [&completed, accounted]() {
      return completed > accounted;
    });
    const std::size_t newly_completed = completed - accounted;
    accounted = completed;
    lock.unlock();

    active -= newly_completed;
  }

  report.wall_time = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - run_start);

  for (std::size_t index = 0; index < count; ++index) {
    completion_slot& slot = slots[index];
    if (slot.outcome) {
      report.outcomes.push_back(std::move(*slot.outcome));
    } else {
      report.outcomes.push_back(batch_outcome::failed(error{
          error_code::unsupported_input,
          "quantize_batch: batch completed without an outcome"}));
    }
    report.latencies.push_back(
        std::chrono::duration_cast<std::chrono::nanoseconds>(slot.finished -
                                                             slot.started));
  }
  return report;
}

}  // namespace detail

/// Runs a group of batches in the requested execution mode.
///
/// `run_mode::sequential` ignores the pool (but still uses the same work-unit
/// split); the other modes share the pool and the in-flight window. Outcomes and
/// per-batch latencies are returned in submission order. A failed or cancelled
/// batch is withheld from delivery and does not stop the remaining batches.
template <class ScalePolicy = per_row_scale<e4m3fn>,
          class Backend = scalar_backend>
[[nodiscard]] batch_run_report run_batches(
    thread_pool& pool, std::vector<batch<ScalePolicy>> batches,
    execution_options options = {}, run_mode mode = run_mode::sender,
    std::stop_token token = {}) {
  batch_run_report report;
  const std::size_t count = batches.size();
  report.outcomes.reserve(count);
  report.latencies.reserve(count);

  if (auto valid = detail::validate_options(options); !valid) {
    for (std::size_t index = 0; index < count; ++index) {
      report.outcomes.push_back(batch_outcome::failed(valid.error()));
      report.latencies.emplace_back(0);
    }
    return report;
  }

  const auto run_start = std::chrono::steady_clock::now();
  if (mode == run_mode::sequential) {
    for (auto& value : batches) {
      const auto start = std::chrono::steady_clock::now();
      report.outcomes.push_back(run_batch_sequential<ScalePolicy, Backend>(
          std::move(value), options, token));
      const auto finish = std::chrono::steady_clock::now();
      report.latencies.push_back(
          std::chrono::duration_cast<std::chrono::nanoseconds>(finish - start));
    }
    report.peak_in_flight = count == 0 ? 0 : 1;
    report.wall_time = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - run_start);
    return report;
  }

  const auto scheduler = pool.scheduler();
  if (mode == run_mode::sender) {
    auto make = [scheduler, &batches, options, token](std::size_t index) {
      return quantize_batch_sender<ScalePolicy, Backend>(
          scheduler, std::move(batches[index]), options, token);
    };
    return detail::run_windowed_batches(
        count, options.max_batches_in_flight, scheduler, std::move(make));
  }

  auto make = [scheduler, &batches, options, token](std::size_t index) {
    return quantize_batch_task<ScalePolicy, Backend>(
        scheduler, std::move(batches[index]), options, token);
  };
  return detail::run_windowed_batches(count, options.max_batches_in_flight,
                                      scheduler, std::move(make));
}

/// Summary produced by `run_streaming_batches`.
struct streaming_run_summary {
  std::size_t batches_processed = 0;
  std::size_t delivered = 0;
  std::size_t failed = 0;
  std::size_t stopped = 0;
  std::size_t peak_in_flight = 0;
  std::chrono::nanoseconds wall_time{};
};

namespace detail {

/// Reusable slot holding one non-movable P2300 operation state for bounded-
/// memory streaming admission.
template <class Operation>
class reusable_operation_slot {
 public:
  reusable_operation_slot() noexcept = default;
  reusable_operation_slot(const reusable_operation_slot&) = delete;
  reusable_operation_slot& operator=(const reusable_operation_slot&) = delete;
  reusable_operation_slot(reusable_operation_slot&&) = delete;
  reusable_operation_slot& operator=(reusable_operation_slot&&) = delete;

  ~reusable_operation_slot() { destroy(); }

  template <class Factory>
  void emplace(Factory&& factory) {
    destroy();
    ::new (static_cast<void*>(storage_))
        Operation(std::forward<Factory>(factory)());
    constructed_ = true;
  }

  void destroy() noexcept {
    if (constructed_) {
      ptr()->~Operation();
      constructed_ = false;
    }
  }

  [[nodiscard]] Operation& get() noexcept { return *ptr(); }

 private:
  [[nodiscard]] Operation* ptr() noexcept {
    return std::launder(reinterpret_cast<Operation*>(storage_));
  }

  alignas(Operation) std::byte storage_[sizeof(Operation)];
  bool constructed_ = false;
};

struct streaming_slot_meta {
  std::size_t batch_index = 0;
  bool occupied = false;
  bool finished = false;
  completion_slot completion{};
};

struct streaming_receiver {
  using receiver_concept = stdexec::receiver_t;
  using scheduler_type = thread_pool::scheduler_type;
  using environment = driver_receiver::environment;

  streaming_slot_meta* meta = nullptr;
  std::mutex* mutex = nullptr;
  std::condition_variable* condition = nullptr;
  std::size_t* ready_count = nullptr;
  scheduler_type scheduler;

  [[nodiscard]] environment get_env() const noexcept {
    return environment{scheduler};
  }

  void set_value(batch_result result) noexcept {
    finish(batch_outcome::delivered(std::move(result)));
  }
  void set_value(batch_outcome outcome) noexcept { finish(std::move(outcome)); }
  void set_error(error failure) noexcept {
    finish(batch_outcome::failed(std::move(failure)));
  }
  void set_error(std::exception_ptr failure) noexcept {
    try {
      std::rethrow_exception(failure);
    } catch (const error& err) {
      finish(batch_outcome::failed(err));
    } catch (const std::exception& exc) {
      finish(batch_outcome::failed(error{
          error_code::unsupported_input,
          std::string("quantize_batch: asynchronous exception: ") +
              exc.what()}));
    } catch (...) {
      finish(batch_outcome::failed(error{
          error_code::unsupported_input,
          "quantize_batch: asynchronous non-standard exception"}));
    }
  }
  void set_stopped() noexcept { finish(batch_outcome::stopped()); }

 private:
  void finish(batch_outcome outcome) noexcept {
    {
      const std::lock_guard<std::mutex> lock(*mutex);
      meta->completion.outcome = std::move(outcome);
      meta->completion.finished = std::chrono::steady_clock::now();
      meta->finished = true;
      ++*ready_count;
    }
    condition->notify_one();
  }
};

template <class ScalePolicy, class MakeSender, class Consumer>
[[nodiscard]] streaming_run_summary run_streaming_window(
    generator<batch<ScalePolicy>>& stream, std::size_t limit,
    thread_pool::scheduler_type scheduler, MakeSender make_sender,
    Consumer&& on_complete, std::stop_token token) {
  streaming_run_summary summary;
  limit = std::max<std::size_t>(limit, 1);

  using sender_type = decltype(make_sender(std::declval<batch<ScalePolicy>>()));
  using operation_type = decltype(stdexec::connect(
      std::declval<sender_type>(), std::declval<streaming_receiver>()));
  static_assert(stdexec::sender<sender_type>);

  // Only `limit` operation states and batches are ever live simultaneously!
  auto slots = std::make_unique<reusable_operation_slot<operation_type>[]>(limit);
  std::vector<streaming_slot_meta> metas(limit);

  std::mutex mutex;
  std::condition_variable condition;
  std::size_t ready_count = 0;

  const auto run_start = std::chrono::steady_clock::now();
  std::size_t active = 0;
  std::size_t submitted = 0;
  bool exhausted = false;

  while (true) {
    // Admit lazily from the coroutine generator while window capacity remains.
    while (active < limit && !exhausted) {
      if (token.stop_requested()) {
        exhausted = true;
        break;
      }
      auto next_batch = stream.next();
      if (!next_batch.has_value()) {
        exhausted = true;
        break;
      }
      std::size_t slot_index = 0;
      for (; slot_index < limit; ++slot_index) {
        if (!metas[slot_index].occupied) {
          break;
        }
      }
      metas[slot_index].occupied = true;
      metas[slot_index].finished = false;
      metas[slot_index].batch_index = submitted++;
      metas[slot_index].completion = {};
      metas[slot_index].completion.started = std::chrono::steady_clock::now();

      slots[slot_index].emplace([&]() {
        return stdexec::connect(
            make_sender(std::move(*next_batch)),
            streaming_receiver{&metas[slot_index], &mutex, &condition,
                               &ready_count, scheduler});
      });
      stdexec::start(slots[slot_index].get());
      ++active;
      summary.peak_in_flight = std::max(summary.peak_in_flight, active);
    }

    if (active == 0) {
      break;
    }

    std::vector<std::size_t> finished_slots;
    {
      std::unique_lock<std::mutex> lock(mutex);
      condition.wait(lock, [&ready_count]() { return ready_count > 0; });
      for (std::size_t i = 0; i < limit; ++i) {
        if (metas[i].occupied && metas[i].finished) {
          finished_slots.push_back(i);
        }
      }
      ready_count -= finished_slots.size();
    }

    for (const std::size_t idx : finished_slots) {
      const std::size_t batch_idx = metas[idx].batch_index;
      batch_outcome outcome =
          metas[idx].completion.outcome.has_value()
              ? std::move(*metas[idx].completion.outcome)
              : batch_outcome::failed(error{
                    error_code::unsupported_input,
                    "quantize_batch: batch completed without an outcome"});
      // Destroy op state on driver thread -> frees batch buffers immediately!
      slots[idx].destroy();
      metas[idx].completion.outcome.reset();
      metas[idx].occupied = false;
      metas[idx].finished = false;
      --active;

      ++summary.batches_processed;
      if (outcome.is_delivered()) {
        ++summary.delivered;
      } else if (outcome.is_failed()) {
        ++summary.failed;
      } else {
        ++summary.stopped;
      }
      on_complete(batch_idx, std::move(outcome));
    }
  }

  summary.wall_time = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - run_start);
  return summary;
}

}  // namespace detail

/// Lazily streams batches from a C++20/23 coroutine `generator<batch>` through
/// a bounded `max_batches_in_flight` window.
///
/// Unlike eager `run_batches` (which constructs all N batches and operation
/// states up front so peak RAM scales with N), `run_streaming_batches` only
/// resumes the generator when a window slot frees up and destroys each
/// operation state immediately after invoking `on_complete`.  Peak heap memory
/// therefore scales with `max_batches_in_flight`, not total dataset size.
template <class ScalePolicy = per_row_scale<e4m3fn>,
          class Backend = scalar_backend, class Consumer>
[[nodiscard]] streaming_run_summary run_streaming_batches(
    thread_pool& pool, generator<batch<ScalePolicy>> stream,
    Consumer&& on_complete, execution_options options = {},
    run_mode mode = run_mode::sender, std::stop_token token = {}) {
  streaming_run_summary summary;
  if (auto valid = detail::validate_options(options); !valid) {
    while (auto next_batch = stream.next()) {
      (void)next_batch;
      ++summary.batches_processed;
      ++summary.failed;
      on_complete(summary.batches_processed - 1,
                  batch_outcome::failed(valid.error()));
    }
    return summary;
  }

  const auto run_start = std::chrono::steady_clock::now();
  if (mode == run_mode::sequential) {
    while (!token.stop_requested()) {
      auto next_batch = stream.next();
      if (!next_batch.has_value()) {
        break;
      }
      const std::size_t idx = summary.batches_processed++;
      summary.peak_in_flight = 1;
      auto outcome = run_batch_sequential<ScalePolicy, Backend>(
          std::move(*next_batch), options, token);
      if (outcome.is_delivered()) {
        ++summary.delivered;
      } else if (outcome.is_failed()) {
        ++summary.failed;
      } else {
        ++summary.stopped;
      }
      on_complete(idx, std::move(outcome));
    }
    summary.wall_time = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - run_start);
    return summary;
  }

  const auto scheduler = pool.scheduler();
  if (mode == run_mode::sender) {
    auto make = [scheduler, options, token](batch<ScalePolicy> value) {
      return quantize_batch_sender<ScalePolicy, Backend>(
          scheduler, std::move(value), options, token);
    };
    return detail::run_streaming_window(stream, options.max_batches_in_flight,
                                        scheduler, std::move(make),
                                        std::forward<Consumer>(on_complete),
                                        token);
  }

  auto make = [scheduler, options, token](batch<ScalePolicy> value) {
    return quantize_batch_task<ScalePolicy, Backend>(
        scheduler, std::move(value), options, token);
  };
  return detail::run_streaming_window(stream, options.max_batches_in_flight,
                                      scheduler, std::move(make),
                                      std::forward<Consumer>(on_complete),
                                      token);
}

}  // namespace tilecpp::async
