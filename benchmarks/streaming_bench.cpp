/// TileCpp streaming benchmark: eager `run_batches` vs C++23 coroutine
/// `generator<batch>` + `run_streaming_batches`.
///
/// Measures tracked peak live heap memory (via global `operator new` tracking,
/// matching `async_bench.cpp`) and effective throughput across `in_flight`
/// limits 1, 2, 4 and 8 for 8 and 16 large (512x4096) FP8 quantization batches.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory_resource>
#include <new>
#include <random>
#include <utility>
#include <vector>

#include "tilecpp/tilecpp.hpp"

namespace {

std::atomic<std::size_t> live_bytes{0};
std::atomic<std::size_t> peak_bytes{0};
std::atomic<std::size_t> alloc_count{0};

constexpr std::size_t header_bytes = 16;

struct alloc_header {
  std::size_t size;
  void* base;
};

void record_alloc(std::size_t size) noexcept {
  alloc_count.fetch_add(1, std::memory_order_relaxed);
  const std::size_t now =
      live_bytes.fetch_add(size, std::memory_order_relaxed) + size;
  std::size_t peak = peak_bytes.load(std::memory_order_relaxed);
  while (now > peak &&
         !peak_bytes.compare_exchange_weak(peak, now,
                                           std::memory_order_relaxed)) {
  }
}

void record_free(std::size_t size) noexcept {
  live_bytes.fetch_sub(size, std::memory_order_relaxed);
}

[[nodiscard]] void* tracked_alloc(std::size_t size, std::size_t align) {
  const std::size_t eff = align < header_bytes ? header_bytes : align;
  void* base = nullptr;
  if (::posix_memalign(&base, eff, size + eff) != 0) {
    throw std::bad_alloc();
  }
  auto* ptr = static_cast<std::byte*>(base) + eff;
  auto* hdr = reinterpret_cast<alloc_header*>(ptr - header_bytes);
  hdr->size = size;
  hdr->base = base;
  record_alloc(size);
  return ptr;
}

void tracked_free(void* ptr) noexcept {
  if (ptr == nullptr) {
    return;
  }
  auto* hdr =
      reinterpret_cast<alloc_header*>(static_cast<std::byte*>(ptr) - header_bytes);
  const std::size_t size = hdr->size;
  void* base = hdr->base;
  record_free(size);
  std::free(base);
}

}  // namespace

void* operator new(std::size_t size) {
  return tracked_alloc(size, header_bytes);
}
void* operator new[](std::size_t size) {
  return tracked_alloc(size, header_bytes);
}
void* operator new(std::size_t size, std::align_val_t align) {
  return tracked_alloc(size, static_cast<std::size_t>(align));
}
void* operator new[](std::size_t size, std::align_val_t align) {
  return tracked_alloc(size, static_cast<std::size_t>(align));
}
void operator delete(void* ptr) noexcept { tracked_free(ptr); }
void operator delete[](void* ptr) noexcept { tracked_free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { tracked_free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { tracked_free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept {
  tracked_free(ptr);
}
void operator delete[](void* ptr, std::align_val_t) noexcept {
  tracked_free(ptr);
}
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept {
  tracked_free(ptr);
}
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept {
  tracked_free(ptr);
}

namespace {

namespace async = tilecpp::async;
using policy = tilecpp::per_row_scale<tilecpp::e4m3fn>;
using backend = typename tilecpp::vectorized_sequential::backend;
using batch_t = async::batch<policy>;

constexpr std::size_t kRows = 512;
constexpr std::size_t kCols = 4096;
constexpr std::size_t kWorkers = 4;
constexpr std::size_t kUnitSize = 8;

[[nodiscard]] double now_ns() {
  return std::chrono::duration<double, std::nano>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

[[nodiscard]] batch_t make_filled_batch(
    const std::vector<float>& template_in,
    std::pmr::memory_resource* resource = nullptr,
    bool for_overwrite = false) {
  auto created = for_overwrite
                     ? batch_t::create_for_overwrite(kRows, kCols, resource)
                     : batch_t::create(kRows, kCols, resource);
  if (!created) {
    std::exit(EXIT_FAILURE);
  }
  batch_t b = std::move(*created);
  std::copy(template_in.begin(), template_in.end(), b.input().data());
  return b;
}

[[nodiscard]] std::uint64_t quick_hash(const async::batch_result& res) {
  const auto q = res.quantized();
  return static_cast<std::uint64_t>(q(0, 0)) ^
         (static_cast<std::uint64_t>(q(kRows - 1, kCols - 1)) << 8U);
}

struct metrics {
  double peak_delta_mib = 0.0;
  double gbps = 0.0;
  std::size_t allocs = 0;
  std::uint64_t checksum = 0;
};

[[nodiscard]] metrics measure_eager(async::thread_pool& pool,
                                    const std::vector<float>& template_in,
                                    std::size_t num_batches,
                                    std::size_t in_flight) {
  const std::size_t baseline_live = live_bytes.load(std::memory_order_relaxed);
  const std::size_t baseline_allocs =
      alloc_count.load(std::memory_order_relaxed);
  peak_bytes.store(baseline_live, std::memory_order_relaxed);

  async::execution_options opts;
  opts.workers = kWorkers;
  opts.unit_size = kUnitSize;
  opts.max_batches_in_flight = in_flight;

  const double start = now_ns();
  std::uint64_t hash = 0;
  {
    std::vector<batch_t> batches;
    batches.reserve(num_batches);
    for (std::size_t i = 0; i < num_batches; ++i) {
      batches.push_back(make_filled_batch(template_in));
    }
    auto report = async::run_batches<policy, backend>(
        pool, std::move(batches), opts, async::run_mode::sender);
    for (const auto& outcome : report.outcomes) {
      if (!outcome.is_delivered()) {
        std::exit(EXIT_FAILURE);
      }
      hash ^= quick_hash(*outcome.result);
    }
  }
  const double elapsed_s = (now_ns() - start) / 1.0e9;
  const std::size_t peak = peak_bytes.load(std::memory_order_relaxed);
  const double delta_mib =
      static_cast<double>(peak > baseline_live ? peak - baseline_live : 0) /
      (1024.0 * 1024.0);
  const double bytes =
      static_cast<double>(num_batches) *
      (static_cast<double>(kRows * kCols) * 5.0 + static_cast<double>(kRows) * 4.0);
  const std::size_t delta_allocs =
      alloc_count.load(std::memory_order_relaxed) - baseline_allocs;
  return {delta_mib, bytes / elapsed_s / 1.0e9, delta_allocs, hash};
}

async::generator<batch_t> yield_batches(
    const std::vector<float>& template_in, std::size_t num_batches,
    std::pmr::memory_resource* resource = nullptr,
    bool for_overwrite = false) {
  for (std::size_t i = 0; i < num_batches; ++i) {
    co_yield make_filled_batch(template_in, resource, for_overwrite);
  }
}

[[nodiscard]] metrics measure_streaming(
    async::thread_pool& pool, const std::vector<float>& template_in,
    std::size_t num_batches, std::size_t in_flight,
    std::pmr::memory_resource* resource = nullptr,
    bool for_overwrite = false) {
  const std::size_t baseline_live = live_bytes.load(std::memory_order_relaxed);
  const std::size_t baseline_allocs =
      alloc_count.load(std::memory_order_relaxed);
  peak_bytes.store(baseline_live, std::memory_order_relaxed);

  async::execution_options opts;
  opts.workers = kWorkers;
  opts.unit_size = kUnitSize;
  opts.max_batches_in_flight = in_flight;

  const double start = now_ns();
  std::uint64_t hash = 0;
  {
    auto stream =
        yield_batches(template_in, num_batches, resource, for_overwrite);
    const auto summary = async::run_streaming_batches<policy, backend>(
        pool, std::move(stream),
        [&](std::size_t, async::batch_outcome outcome) {
          if (!outcome.is_delivered()) {
            std::exit(EXIT_FAILURE);
          }
          hash ^= quick_hash(*outcome.result);
        },
        opts, async::run_mode::sender);
    if (summary.delivered != num_batches) {
      std::exit(EXIT_FAILURE);
    }
  }
  const double elapsed_s = (now_ns() - start) / 1.0e9;
  const std::size_t peak = peak_bytes.load(std::memory_order_relaxed);
  const double delta_mib =
      static_cast<double>(peak > baseline_live ? peak - baseline_live : 0) /
      (1024.0 * 1024.0);
  const double bytes =
      static_cast<double>(num_batches) *
      (static_cast<double>(kRows * kCols) * 5.0 + static_cast<double>(kRows) * 4.0);
  const std::size_t delta_allocs =
      alloc_count.load(std::memory_order_relaxed) - baseline_allocs;
  return {delta_mib, bytes / elapsed_s / 1.0e9, delta_allocs, hash};
}

}  // namespace

int main() {
  std::mt19937_64 rng(20261205ULL);
  std::vector<float> template_in(kRows * kCols);
  for (float& v : template_in) {
    v = static_cast<float>(static_cast<int>(rng() % 8001U) - 4000) / 1000.0F;
  }

  async::thread_pool pool(kWorkers);
  tilecpp::tensor_pool_resource pmr_pool;

  // Warm up (also primes pmr_pool steady-state slabs)
  (void)measure_eager(pool, template_in, 4, 2);
  (void)measure_streaming(pool, template_in, 4, 2);
  (void)measure_streaming(pool, template_in, 8, 8, &pmr_pool, true);

  std::printf(
      "TileCpp streaming benchmark: eager vs coroutine stream vs stream+pmr "
      "(512x4096, %zu workers, unit=%zu)\n",
      kWorkers, kUnitSize);
  std::printf(
      "%-7s %-6s %9s %9s %8s %9s %9s %9s %9s %11s\n", "batches", "flight",
      "eager MiB", "strm MiB", "RAM save", "eag GB/s", "stm GB/s",
      "pmr GB/s", "pmr/eag", "allocs(e/p)");

  for (const std::size_t n : {std::size_t{8}, std::size_t{16}}) {
    for (const std::size_t flight :
         {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{8}}) {
      std::vector<double> eager_gbps, stream_gbps, pmr_gbps;
      double eager_peak = 0.0, stream_peak = 0.0;
      std::size_t eager_allocs = 0, pmr_allocs = 0;
      for (int r = 0; r < 5; ++r) {
        const auto e = measure_eager(pool, template_in, n, flight);
        const auto s = measure_streaming(pool, template_in, n, flight);
        const auto p =
            measure_streaming(pool, template_in, n, flight, &pmr_pool, true);
        if (e.checksum != s.checksum || e.checksum != p.checksum) {
          std::fprintf(stderr, "checksum mismatch!\n");
          return 1;
        }
        eager_peak = std::max(eager_peak, e.peak_delta_mib);
        stream_peak = std::max(stream_peak, s.peak_delta_mib);
        eager_allocs = e.allocs;
        pmr_allocs = p.allocs;
        eager_gbps.push_back(e.gbps);
        stream_gbps.push_back(s.gbps);
        pmr_gbps.push_back(p.gbps);
      }
      std::sort(eager_gbps.begin(), eager_gbps.end());
      std::sort(stream_gbps.begin(), stream_gbps.end());
      std::sort(pmr_gbps.begin(), pmr_gbps.end());
      std::printf(
          "%-7zu %-6zu %9.2f %9.2f %7.2fx %9.2f %9.2f %9.2f %8.2fx %5zu/%-5zu\n",
          n, flight, eager_peak, stream_peak,
          eager_peak / std::max(stream_peak, 0.01), eager_gbps[2],
          stream_gbps[2], pmr_gbps[2], pmr_gbps[2] / eager_gbps[2],
          eager_allocs, pmr_allocs);
    }
  }
  return 0;
}
