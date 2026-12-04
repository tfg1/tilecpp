/// TileCpp milestone-4 execution matrix.
///
/// Compares three execution policies on identical numerical work, with the
/// same per-row scaling policy and the same synchronous kernels:
///
///  - `sequential`: the reference batch path, work units one after another;
///  - `sender`: one stdexec sender pipeline per batch on a CPU thread pool;
///  - `coroutine`: one `stdexec::task` per batch that `co_await`s the same
///    stage senders.
///
/// The full matrix varies matrix shape, work-unit size (rows per unit), worker
/// count (1, 2, 4, 8) and the number of batches in flight (1, 2, 4, 8). It
/// reports effective throughput, median and p95 batch latency, tracked peak
/// heap memory and heap allocations. All inputs are generated from fixed seeds;
/// batch setup happens before each timed sample, and only the run itself is
/// measured. Build in Release for meaningful numbers.
///
/// The proposal's coroutine-overhead target (coroutine within 10% of the
/// equivalent sender pipeline for sufficiently large tasks) is checked and
/// reported, but a noisy machine does not fail the benchmark: the measured gap
/// is the result.

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "tilecpp/tilecpp.hpp"

#if defined(__APPLE__)
#include <sys/resource.h>
#endif

// ---------------------------------------------------------------------------
// Allocation counting and tracked live memory
// ---------------------------------------------------------------------------
//
// The benchmark executable replaces the global allocation functions so that
// "allocations per batch" includes every heap allocation made by the pipeline,
// stdexec operation states, coroutine frames and the kernels, not just TileCpp's
// own buffers. Each block carries a small header with its size and real base
// pointer, so live and peak memory can be tracked without relying on sized
// delete. Batch construction/filling happens outside the timed region; the
// allocations made there are excluded from the count but included in the peak
// heap footprint (the run owns that storage).

namespace {

std::atomic<std::size_t> allocation_count{0};
std::atomic<std::size_t> live_bytes{0};
std::atomic<std::size_t> peak_bytes{0};

constexpr std::size_t allocation_header_bytes = 16;

struct allocation_header {
  std::size_t size;
  void* base;
};

static_assert(sizeof(allocation_header) <= allocation_header_bytes);

void record_allocation(std::size_t size) noexcept {
  allocation_count.fetch_add(1, std::memory_order_relaxed);
  const std::size_t now =
      live_bytes.fetch_add(size, std::memory_order_relaxed) + size;
  std::size_t peak = peak_bytes.load(std::memory_order_relaxed);
  while (now > peak &&
         !peak_bytes.compare_exchange_weak(peak, now,
                                           std::memory_order_relaxed)) {
  }
}

void record_deallocation(std::size_t size) noexcept {
  live_bytes.fetch_sub(size, std::memory_order_relaxed);
}

[[nodiscard]] std::size_t current_live_bytes() noexcept {
  return live_bytes.load(std::memory_order_relaxed);
}

[[nodiscard]] std::size_t current_peak_bytes() noexcept {
  return peak_bytes.load(std::memory_order_relaxed);
}

void reset_peak_bytes() noexcept {
  peak_bytes.store(current_live_bytes(), std::memory_order_relaxed);
}

[[nodiscard]] void* counted_allocate(std::size_t size,
                                     std::size_t alignment) {
  const std::size_t effective_alignment =
      alignment < allocation_header_bytes ? allocation_header_bytes
                                          : alignment;
  void* base = nullptr;
  if (::posix_memalign(&base, effective_alignment,
                       size + effective_alignment) != 0) {
    throw std::bad_alloc();
  }
  auto* pointer = static_cast<std::byte*>(base) + effective_alignment;
  auto* header = reinterpret_cast<allocation_header*>(
      pointer - allocation_header_bytes);
  header->size = size;
  header->base = base;
  record_allocation(size);
  return pointer;
}

void counted_deallocate(void* pointer) noexcept {
  if (pointer == nullptr) {
    return;
  }
  auto* header = reinterpret_cast<allocation_header*>(
      static_cast<std::byte*>(pointer) - allocation_header_bytes);
  const std::size_t size = header->size;
  void* base = header->base;
  record_deallocation(size);
  std::free(base);
}

}  // namespace

void* operator new(std::size_t size) {
  return counted_allocate(size, allocation_header_bytes);
}
void* operator new[](std::size_t size) {
  return counted_allocate(size, allocation_header_bytes);
}

void* operator new(std::size_t size, std::align_val_t alignment) {
  return counted_allocate(size, static_cast<std::size_t>(alignment));
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
  return counted_allocate(size, static_cast<std::size_t>(alignment));
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  try {
    return ::operator new(size);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
  try {
    return ::operator new[](size);
  } catch (...) {
    return nullptr;
  }
}

void operator delete(void* pointer) noexcept { counted_deallocate(pointer); }
void operator delete[](void* pointer) noexcept { counted_deallocate(pointer); }
void operator delete(void* pointer, std::size_t) noexcept {
  counted_deallocate(pointer);
}
void operator delete[](void* pointer, std::size_t) noexcept {
  counted_deallocate(pointer);
}
void operator delete(void* pointer, std::align_val_t) noexcept {
  counted_deallocate(pointer);
}
void operator delete[](void* pointer, std::align_val_t) noexcept {
  counted_deallocate(pointer);
}
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept {
  counted_deallocate(pointer);
}
void operator delete[](void* pointer, std::size_t,
                       std::align_val_t) noexcept {
  counted_deallocate(pointer);
}

namespace {

namespace async = tilecpp::async;
using tilecpp::e4m3fn;
using tilecpp::per_row_scale;

using batch_type = async::batch<per_row_scale<e4m3fn>>;
// The best conversion backend available on the build machine: NEON on AArch64,
// the scalar reference elsewhere. The execution comparison uses identical
// numerical work in every mode, so the backend choice does not affect the mode
// comparison.
using execution_backend = typename tilecpp::vectorized_sequential::backend;

constexpr int warmup_samples = 3;
constexpr int timed_samples = 15;
constexpr std::size_t batches_per_sample = 8;
constexpr double coroutine_overhead_target = 1.10;

struct shape_case {
  const char* label;
  std::size_t rows;
  std::size_t columns;
};

constexpr shape_case shapes[] = {
    {"128x256", 128, 256},
    {"256x1024", 256, 1024},
    {"512x4096", 512, 4096},
};

constexpr std::size_t unit_sizes[] = {1, 8, 32};
constexpr std::size_t worker_counts[] = {1, 2, 4, 8};
constexpr std::size_t in_flight_counts[] = {1, 2, 4, 8};

[[noreturn]] void fail(const char* message) {
  std::fprintf(stderr, "async benchmark failure: %s\n", message);
  std::exit(EXIT_FAILURE);
}

[[nodiscard]] double now_ns() {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration<double, std::nano>(now).count();
}

[[nodiscard]] const char* mode_label(async::run_mode mode) {
  switch (mode) {
    case async::run_mode::sequential:
      return "sequential";
    case async::run_mode::sender:
      return "sender";
    case async::run_mode::coroutine:
      return "coroutine";
  }
  return "unknown";
}

[[nodiscard]] double percentile(std::vector<double> values, double fraction) {
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const double index =
      std::ceil(fraction * static_cast<double>(values.size())) - 1.0;
  const auto clamped = static_cast<std::size_t>(
      std::max(0.0, std::min(index, static_cast<double>(values.size() - 1))));
  return values[clamped];
}

/// Deterministic finite input with a representative magnitude mix.
[[nodiscard]] std::vector<float> make_input(const shape_case& shape,
                                            std::uint64_t seed) {
  std::mt19937_64 generator(seed);
  std::vector<float> values(shape.rows * shape.columns);
  for (float& value : values) {
    const auto whole = static_cast<std::int32_t>(generator() % 8001U) - 4000;
    const float mixed = static_cast<float>(
        static_cast<double>(whole) / 1000.0 +
        static_cast<double>(generator() % 1000U) / 100000.0);
    switch (generator() % 16U) {
      case 0:
        value = 0.0F;
        break;
      case 1:
        value = whole < 0 ? -448.0F : 448.0F;
        break;
      case 2:
        value = std::numeric_limits<float>::denorm_min();
        break;
      default:
        value = mixed;
        break;
    }
  }
  return values;
}

[[nodiscard]] std::vector<batch_type> make_batches(
    const shape_case& shape, const std::vector<float>& values) {
  std::vector<batch_type> batches;
  batches.reserve(batches_per_sample);
  for (std::size_t index = 0; index < batches_per_sample; ++index) {
    auto created = batch_type::create(shape.rows, shape.columns);
    if (!created) {
      fail("batch::create failed");
    }
    batch_type value = std::move(*created);
    std::copy(values.begin(), values.end(), value.input().data());
    batches.push_back(std::move(value));
  }
  return batches;
}

struct sample_result {
  double wall_ns = 0.0;
  std::vector<double> latencies_ns{};
  std::size_t allocations = 0;
  std::size_t start_heap_bytes = 0;
  std::size_t peak_heap_bytes = 0;
  std::size_t peak_in_flight = 0;
};

[[nodiscard]] sample_result run_sample(async::thread_pool& pool,
                                       const shape_case& shape,
                                       const std::vector<float>& values,
                                       const async::execution_options& options,
                                       async::run_mode mode) {
  auto batches = make_batches(shape, values);
  const std::size_t allocations_before =
      allocation_count.load(std::memory_order_relaxed);
  const std::size_t start_heap = current_live_bytes();
  reset_peak_bytes();
  const double start = now_ns();
  auto report = async::run_batches<per_row_scale<e4m3fn>, execution_backend>(
      pool, std::move(batches), options, mode);
  const double elapsed = now_ns() - start;
  const std::size_t peak_heap = current_peak_bytes();

  sample_result result;
  result.wall_ns = elapsed;
  result.allocations =
      allocation_count.load(std::memory_order_relaxed) - allocations_before;
  result.start_heap_bytes = start_heap;
  result.peak_heap_bytes = peak_heap;
  result.peak_in_flight = report.peak_in_flight;
  if (report.outcomes.size() != batches_per_sample) {
    fail("unexpected outcome count");
  }
  for (const auto& outcome : report.outcomes) {
    if (!outcome.is_delivered()) {
      fail("a benchmark batch was not delivered");
    }
  }
  result.latencies_ns.reserve(report.latencies.size());
  for (const auto latency : report.latencies) {
    result.latencies_ns.push_back(
        std::chrono::duration<double, std::nano>(latency).count());
  }
  return result;
}

/// Warms up the CPU, the thread pool and both asynchronous code paths before
/// any case is recorded. Without this, whichever case happens to run first is
/// measured while the CPU is still ramping up, which is clearly visible in the
/// single-worker baselines.
void warm_up_pipeline(async::thread_pool& pool) {
  constexpr shape_case warmup_shape{"warmup", 256, 1024};
  const auto values = make_input(warmup_shape, 7U);
  async::execution_options options;
  options.workers = pool.worker_count();
  options.unit_size = 8;
  options.max_batches_in_flight = 2;
  const double start = now_ns();
  std::size_t turn = 0;
  while (now_ns() - start < 300.0e6) {
    const auto mode = turn % 2 == 0 ? async::run_mode::sender
                                    : async::run_mode::coroutine;
    (void)run_sample(pool, warmup_shape, values, options, mode);
    ++turn;
  }
}

struct case_result {
  std::string shape;
  std::size_t workers = 0;
  std::size_t unit_size = 0;
  std::size_t in_flight = 0;
  async::run_mode mode = async::run_mode::sequential;
  double throughput_gbps = 0.0;
  double throughput_low_gbps = 0.0;
  double throughput_high_gbps = 0.0;
  double median_ms = 0.0;
  double p95_ms = 0.0;
  double allocations_per_batch = 0.0;
  double peak_heap_mib = 0.0;
  std::size_t peak_in_flight = 0;
};

[[nodiscard]] double batch_bytes(const shape_case& shape) {
  const double elements = static_cast<double>(shape.rows * shape.columns);
  const double scales = static_cast<double>(shape.rows);
  return elements * (static_cast<double>(sizeof(float)) + 1.0) +
         scales * static_cast<double>(sizeof(float));
}

[[nodiscard]] double batches_payload_bytes(const shape_case& shape) {
  return batch_bytes(shape) * static_cast<double>(batches_per_sample);
}

struct case_accumulator {
  std::vector<double> latencies_ns{};
  std::vector<double> throughput_gbps{};
  double total_wall_ns = 0.0;
  std::size_t total_allocations = 0;
  std::size_t peak_heap_bytes = 0;
  std::size_t peak_in_flight = 0;
};

void accumulate(case_accumulator& accumulator,
                const sample_result& measured, double bytes_per_sample) {
  accumulator.total_wall_ns += measured.wall_ns;
  accumulator.total_allocations += measured.allocations;
  accumulator.peak_heap_bytes =
      std::max(accumulator.peak_heap_bytes, measured.peak_heap_bytes);
  accumulator.peak_in_flight =
      std::max(accumulator.peak_in_flight, measured.peak_in_flight);
  accumulator.latencies_ns.insert(accumulator.latencies_ns.end(),
                                  measured.latencies_ns.begin(),
                                  measured.latencies_ns.end());
  accumulator.throughput_gbps.push_back(
      bytes_per_sample / (measured.wall_ns / 1.0e9) / 1.0e9);
}

[[nodiscard]] case_result finalise(const shape_case& shape,
                                   async::thread_pool& pool,
                                   std::size_t unit_size,
                                   async::run_mode mode,
                                   std::size_t in_flight,
                                   const case_accumulator& accumulator) {
  case_result result;
  result.shape = shape.label;
  result.workers = pool.worker_count();
  result.unit_size = unit_size;
  result.in_flight = in_flight;
  result.mode = mode;
  const double total_batches =
      static_cast<double>(timed_samples) *
      static_cast<double>(batches_per_sample);
  const double bytes = batches_payload_bytes(shape);
  result.throughput_gbps = bytes * static_cast<double>(timed_samples) /
                           (accumulator.total_wall_ns / 1.0e9) / 1.0e9;
  result.throughput_low_gbps = percentile(accumulator.throughput_gbps, 0.10);
  result.throughput_high_gbps = percentile(accumulator.throughput_gbps, 0.90);
  result.median_ms = percentile(accumulator.latencies_ns, 0.50) / 1.0e6;
  result.p95_ms = percentile(accumulator.latencies_ns, 0.95) / 1.0e6;
  result.allocations_per_batch =
      static_cast<double>(accumulator.total_allocations) / total_batches;
  result.peak_heap_mib =
      static_cast<double>(accumulator.peak_heap_bytes) / (1024.0 * 1024.0);
  result.peak_in_flight = accumulator.peak_in_flight;
  return result;
}

/// Measures sequential, sender and coroutine execution in one interleaved
/// group. Each timed round runs all three modes; the order rotates so a
/// transient slow period or thermal drift affects every mode rather than
/// biasing whichever case was measured first.
struct case_group {
  case_result sequential;
  case_result sender;
  case_result coroutine;
};

[[nodiscard]] case_group measure_group(async::thread_pool& pool,
                                       const shape_case& shape,
                                       const std::vector<float>& values,
                                       std::size_t unit_size,
                                       std::size_t in_flight) {
  async::execution_options options;
  options.workers = pool.worker_count();
  options.unit_size = unit_size;
  options.granularity = async::work_granularity::row;
  options.max_batches_in_flight = in_flight;

  constexpr async::run_mode modes[] = {async::run_mode::sequential,
                                       async::run_mode::sender,
                                       async::run_mode::coroutine};

  for (int warmup = 0; warmup < warmup_samples; ++warmup) {
    for (const auto mode : modes) {
      (void)run_sample(pool, shape, values, options, mode);
    }
  }

  case_accumulator sequential_accumulator;
  case_accumulator sender_accumulator;
  case_accumulator coroutine_accumulator;
  case_accumulator* accumulators[] = {&sequential_accumulator,
                                      &sender_accumulator,
                                      &coroutine_accumulator};
  const double bytes = batches_payload_bytes(shape);

  for (int sample = 0; sample < timed_samples; ++sample) {
    for (std::size_t offset = 0; offset < std::size(modes); ++offset) {
      const std::size_t index =
          (static_cast<std::size_t>(sample) + offset) % std::size(modes);
      accumulate(*accumulators[index],
                 run_sample(pool, shape, values, options, modes[index]), bytes);
    }
  }

  case_group group;
  group.sequential = finalise(shape, pool, unit_size,
                              async::run_mode::sequential, 1,
                              sequential_accumulator);
  group.sender = finalise(shape, pool, unit_size, async::run_mode::sender,
                          in_flight, sender_accumulator);
  group.coroutine = finalise(shape, pool, unit_size,
                             async::run_mode::coroutine, in_flight,
                             coroutine_accumulator);
  return group;
}

[[nodiscard]] bool same_bytes(const async::batch_result& left,
                              const async::batch_result& right) {
  if (left.rows() != right.rows() || left.columns() != right.columns() ||
      left.scales().size() != right.scales().size()) {
    return false;
  }
  const auto left_bytes = left.quantized();
  const auto right_bytes = right.quantized();
  for (std::size_t row = 0; row < left.rows(); ++row) {
    for (std::size_t column = 0; column < left.columns(); ++column) {
      if (left_bytes(row, column) != right_bytes(row, column)) {
        return false;
      }
    }
  }
  for (std::size_t index = 0; index < left.scales().size(); ++index) {
    if (std::bit_cast<std::uint32_t>(left.scales()[index]) !=
        std::bit_cast<std::uint32_t>(right.scales()[index])) {
      return false;
    }
  }
  return true;
}

/// Verifies that all three execution modes produce bit-identical work before
/// any timing starts.
void verify_modes(async::thread_pool& pool, const shape_case& shape) {
  const auto values = make_input(shape, 20261204U);
  async::execution_options options;
  options.workers = pool.worker_count();
  options.unit_size = 8;
  options.max_batches_in_flight = 2;

  auto run = [&](async::run_mode mode) {
    std::vector<batch_type> batches;
    auto created = batch_type::create(shape.rows, shape.columns);
    if (!created) {
      fail("verification batch::create failed");
    }
    batch_type value = std::move(*created);
    std::copy(values.begin(), values.end(), value.input().data());
    batches.push_back(std::move(value));
    auto report = async::run_batches<per_row_scale<e4m3fn>, execution_backend>(
        pool, std::move(batches), options, mode);
    if (report.outcomes.size() != 1 || !report.outcomes[0].is_delivered()) {
      fail("verification batch was not delivered");
    }
    return report.outcomes[0].result.value();
  };

  const auto sequential_result = run(async::run_mode::sequential);
  const auto sender_result = run(async::run_mode::sender);
  const auto coroutine_result = run(async::run_mode::coroutine);
  if (!same_bytes(sequential_result, sender_result) ||
      !same_bytes(sequential_result, coroutine_result)) {
    fail("execution modes produced different bytes or scales");
  }
}

[[nodiscard]] const case_result* find_case(
    const std::vector<case_result>& results, std::string_view shape,
    std::size_t workers, std::size_t unit_size, std::size_t in_flight,
    async::run_mode mode) {
  for (const auto& result : results) {
    if (result.shape == shape && result.workers == workers &&
        result.unit_size == unit_size && result.in_flight == in_flight &&
        result.mode == mode) {
      return &result;
    }
  }
  return nullptr;
}

void print_summary(const std::vector<case_result>& results) {
  std::printf("\n=== Sequential vs sender vs coroutine (unit=8, in_flight=4) "
              "===\n");
  std::printf("%-10s %10s %10s %10s %10s %10s %10s %10s\n", "shape",
              "seq p95 ms", "send w=1", "send w=4", "send w=8", "coro w=4",
              "speedup w=8", "coro/send");
  for (const auto& shape : shapes) {
    const case_result* sequential = find_case(
        results, shape.label, 1, 8, 1, async::run_mode::sequential);
    const case_result* sender_one = find_case(
        results, shape.label, 1, 8, 4, async::run_mode::sender);
    const case_result* sender_four = find_case(
        results, shape.label, 4, 8, 4, async::run_mode::sender);
    const case_result* sender_eight = find_case(
        results, shape.label, 8, 8, 4, async::run_mode::sender);
    const case_result* coroutine_four = find_case(
        results, shape.label, 4, 8, 4, async::run_mode::coroutine);
    if (sequential == nullptr || sender_one == nullptr ||
        sender_four == nullptr || sender_eight == nullptr ||
        coroutine_four == nullptr) {
      continue;
    }
    const double speedup =
        sender_eight->throughput_gbps / sequential->throughput_gbps;
    const double coroutine_overhead =
        coroutine_four->throughput_gbps / sender_four->throughput_gbps;
    std::printf("%-10s %10.3f %10.3f %10.3f %10.3f %10.3f %10.2f %10.3f\n",
                shape.label, sequential->p95_ms, sender_one->p95_ms,
                sender_four->p95_ms, sender_eight->p95_ms,
                coroutine_four->p95_ms, speedup, coroutine_overhead);
  }

  std::printf("\nSender throughput in GB/s by worker count (unit=8, "
              "in_flight=4):\n");
  std::printf("%-10s %10s %10s %10s %10s %10s\n", "shape", "sequential",
              "w=1", "w=2", "w=4", "w=8");
  for (const auto& shape : shapes) {
    const case_result* sequential = find_case(
        results, shape.label, 1, 8, 1, async::run_mode::sequential);
    if (sequential == nullptr) {
      continue;
    }
    std::printf("%-10s %10.3f", shape.label, sequential->throughput_gbps);
    for (const std::size_t workers : worker_counts) {
      const case_result* sender = find_case(
          results, shape.label, workers, 8, 4, async::run_mode::sender);
      if (sender == nullptr) {
        std::printf(" %10s", "-");
      } else {
        std::printf(" %10.3f", sender->throughput_gbps);
      }
    }
    std::printf("\n");
  }

  std::printf("\nSender throughput in GB/s by batches in flight "
              "(unit=8, workers=4):\n");
  std::printf("%-10s %10s %10s %10s %10s %10s\n", "shape", "sequential",
              "flight=1", "flight=2", "flight=4", "flight=8");
  for (const auto& shape : shapes) {
    const case_result* sequential = find_case(
        results, shape.label, 1, 8, 1, async::run_mode::sequential);
    if (sequential == nullptr) {
      continue;
    }
    std::printf("%-10s %10.3f", shape.label, sequential->throughput_gbps);
    for (const std::size_t in_flight : in_flight_counts) {
      const case_result* sender = find_case(
          results, shape.label, 4, 8, in_flight, async::run_mode::sender);
      if (sender == nullptr) {
        std::printf(" %10s", "-");
      } else {
        std::printf(" %10.3f", sender->throughput_gbps);
      }
    }
    std::printf("\n");
  }

  std::printf("\nParallel speedup (sender / sequential throughput, "
              "in_flight=4):\n");
  std::printf("%-10s %6s %8s %8s %8s %8s\n", "shape", "unit", "w=1",
              "w=2", "w=4", "w=8");
  for (const auto& shape : shapes) {
    const case_result* sequential = find_case(
        results, shape.label, 1, 8, 1, async::run_mode::sequential);
    if (sequential == nullptr) {
      continue;
    }
    for (const std::size_t unit_size : unit_sizes) {
      std::printf("%-10s %6zu", shape.label, unit_size);
      for (const std::size_t workers : worker_counts) {
        const case_result* sender = find_case(
            results, shape.label, workers, unit_size, 4,
            async::run_mode::sender);
        if (sender == nullptr) {
          std::printf(" %8s", "-");
        } else {
          std::printf(" %8.2f",
                      sender->throughput_gbps / sequential->throughput_gbps);
        }
      }
      std::printf("\n");
    }
  }

  std::printf("\nCoroutine-overhead target on the large workload "
              "(coroutine/sender throughput >= %.2f):\n",
              1.0 / coroutine_overhead_target);
  std::vector<double> large_ratios;
  std::size_t large_misses = 0;
  for (const std::size_t unit_size : {std::size_t{8}, std::size_t{32}}) {
    for (const std::size_t workers : worker_counts) {
      for (const std::size_t in_flight : in_flight_counts) {
        const case_result* sender =
            find_case(results, "512x4096", workers, unit_size, in_flight,
                      async::run_mode::sender);
        const case_result* coroutine =
            find_case(results, "512x4096", workers, unit_size, in_flight,
                      async::run_mode::coroutine);
        if (sender == nullptr || coroutine == nullptr) {
          continue;
        }
        const double ratio =
            coroutine->throughput_gbps / sender->throughput_gbps;
        large_ratios.push_back(ratio);
        if (ratio < 1.0 / coroutine_overhead_target) {
          ++large_misses;
          std::printf("  512x4096 unit=%-2zu w=%zu in_flight=%zu: %.3f MISS\n",
                      unit_size, workers, in_flight, ratio);
        }
      }
    }
  }
  if (large_ratios.empty()) {
    std::printf("  (no large cases)\n");
  } else {
    std::printf("  512x4096, %zu large cases: coroutine/sender min = %.3f, "
                "median = %.3f, max = %.3f; %zu below target\n",
                large_ratios.size(), percentile(large_ratios, 0.0),
                percentile(large_ratios, 0.5), percentile(large_ratios, 1.0),
                large_misses);
  }

  std::printf("\nAllocations per batch at unit=8, workers=4, in_flight=4:\n");
  std::printf("%-10s %12s %12s %12s %12s\n", "shape", "seq", "sender w=1",
              "sender w=4", "coroutine w=4");
  for (const auto& shape : shapes) {
    const case_result* sequential = find_case(
        results, shape.label, 1, 8, 1, async::run_mode::sequential);
    const case_result* sender_one = find_case(
        results, shape.label, 1, 8, 4, async::run_mode::sender);
    const case_result* sender_four = find_case(
        results, shape.label, 4, 8, 4, async::run_mode::sender);
    const case_result* coroutine_four = find_case(
        results, shape.label, 4, 8, 4, async::run_mode::coroutine);
    if (sequential == nullptr || sender_one == nullptr ||
        sender_four == nullptr || coroutine_four == nullptr) {
      continue;
    }
    std::printf("%-10s %12.1f %12.1f %12.1f %12.1f\n", shape.label,
                sequential->allocations_per_batch,
                sender_one->allocations_per_batch,
                sender_four->allocations_per_batch,
                coroutine_four->allocations_per_batch);
  }

  std::printf("\nPeak tracked heap (MiB) by shape: payload of the %zu "
              "pre-created batches vs measured peak:\n",
              batches_per_sample);
  std::printf("%-10s %14s %14s %14s\n", "shape", "payload", "min peak",
              "max peak");
  for (const auto& shape : shapes) {
    double low = std::numeric_limits<double>::max();
    double high = 0.0;
    for (const auto& result : results) {
      if (result.shape == shape.label) {
        low = std::min(low, result.peak_heap_mib);
        high = std::max(high, result.peak_heap_mib);
      }
    }
    if (low == std::numeric_limits<double>::max()) {
      continue;
    }
    std::printf("%-10s %14.2f %14.2f %14.2f\n", shape.label,
                batches_payload_bytes(shape) / (1024.0 * 1024.0), low, high);
  }
}

}  // namespace

int main() {
#ifndef NDEBUG
  std::printf("warning: this benchmark is not a Release build; timings are "
              "not representative\n");
#endif
  std::printf("TileCpp milestone-4 execution matrix\n");
  std::printf("hardware threads: %u\n",
              std::thread::hardware_concurrency());
  std::printf("pinned stdexec: fc5937a544db908edbde37c9aa67b8d308e6a788\n");
  std::printf("conversion backend: %.*s (NEON on AArch64)\n",
              static_cast<int>(execution_backend::name.size()),
              execution_backend::name.data());
  std::printf("batches per sample: %zu, warm-up samples: %d, timed samples: "
              "%d\n",
              batches_per_sample, warmup_samples, timed_samples);
  std::printf("throughput counts input (4 B) + output (1 B) + scale (4 B per "
              "row); allocations exclude batch setup; peak heap includes the "
              "pre-created batch storage and excludes thread stacks\n");

  std::vector<case_result> results;
  {
    async::thread_pool warmup_pool(4);
    warm_up_pipeline(warmup_pool);
  }

  {
    async::thread_pool verification_pool(2);
    for (const auto& shape : shapes) {
      verify_modes(verification_pool, shape);
    }
  }

  for (const auto workers : worker_counts) {
    async::thread_pool pool(workers);
    for (const auto& shape : shapes) {
      const auto values = make_input(shape, 20261204U);
      for (const auto unit_size : unit_sizes) {
        for (const auto in_flight : in_flight_counts) {
          case_group group =
              measure_group(pool, shape, values, unit_size, in_flight);
          // Sequential execution does not depend on the in-flight limit; keep
          // one baseline row per (worker count, unit size) instead of
          // duplicating it for every limit.
          if (in_flight == in_flight_counts[0]) {
            results.push_back(std::move(group.sequential));
          }
          results.push_back(std::move(group.sender));
          results.push_back(std::move(group.coroutine));
        }
      }
    }
  }

  std::printf(
      "\n%-10s %7s %5s %9s %-11s %10s %7s %10s %10s %12s %10s %9s\n", "shape",
      "workers", "unit", "in_flight", "mode", "GB/s", "spread%", "median ms",
      "p95 ms", "allocs/batch", "peak MiB", "peak");
  for (const auto& result : results) {
    const double spread =
        result.throughput_gbps == 0.0
            ? 0.0
            : (result.throughput_high_gbps - result.throughput_low_gbps) /
                  result.throughput_gbps * 100.0;
    std::printf("%-10s %7zu %5zu %9zu %-11s %10.3f %7.1f %10.3f %10.3f "
                "%12.1f %10.2f %9zu\n",
                result.shape.c_str(), result.workers, result.unit_size,
                result.in_flight, mode_label(result.mode),
                result.throughput_gbps, spread, result.median_ms,
                result.p95_ms, result.allocations_per_batch,
                result.peak_heap_mib, result.peak_in_flight);
  }

  print_summary(results);
  std::printf("\nallocation counter total: %zu\n",
              allocation_count.load(std::memory_order_relaxed));
  std::printf("tracked live heap after the run: %.2f MiB\n",
              static_cast<double>(current_live_bytes()) / (1024.0 * 1024.0));
#if defined(__APPLE__)
  {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
      std::printf("process peak RSS (getrusage, includes thread stacks and "
                  "the loader): %.2f MiB\n",
                  static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0));
    }
  }
#endif
  return 0;
}
