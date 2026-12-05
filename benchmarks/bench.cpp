/// TileCpp milestone-4 kernel matrix: generic SIMD versus specialized SIMD.
///
/// Compares, for identical numerical work:
///  - the scalar reference backend (`sequential`), as a baseline;
///  - the policy-parameterized generic SIMD backend (`sequential_neon`);
///  - a hand-specialized NEON implementation used only as a benchmark baseline
///    (`benchmarks/specialized_neon.hpp`, not part of the public API).
///
/// The matrix covers the three representative shapes, both scaling policies
/// (per-row and per-block with extents 32, 128 and 512) and both operations
/// (quantize and dequantize).  Each case uses deterministic seeded inputs,
/// warm-up calls and repeated timed samples; it reports median and p95
/// per-element cost, the p10..p90 spread and effective throughput.
/// Implementations within a case are sampled round-robin, so a transient slow
/// period or thermal drift affects all of them similarly instead of biasing
/// whichever implementation ran last.  Every generic/specialized pair is
/// checked against the proposal target (generic execution time within 1.10x of
/// specialized).
///
/// Build in Release for meaningful numbers:
///   cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
///   cmake --build build-release --target tilecpp_bench
///   ./build-release/benchmarks/tilecpp_bench
///
/// The executable is deterministic: no timing-dependent input, fixed sample
/// and warm-up counts, fixed seeds.

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "tilecpp/tilecpp.hpp"

#if defined(__aarch64__)
#include "specialized_neon.hpp"
#endif

namespace {

using tilecpp::e4m3fn;
using tilecpp::owning_buffer;
using tilecpp::per_block_scale;
using tilecpp::per_row_scale;
using tilecpp::sequential;

constexpr int warmup_calls = 5;
constexpr int timed_samples = 21;
constexpr double minimum_sample_ns = 30.0e6;
constexpr double proposal_ratio_target = 1.10;
constexpr std::uint64_t input_seed = 20261204;

struct Shape {
  const char* label;
  std::size_t rows;
  std::size_t columns;
};

constexpr Shape shapes[] = {
    {"small", 128, 256},
    {"medium", 256, 1024},
    {"large", 512, 4096},
};

struct TimedOperation {
  const char* implementation;
  std::function<void()> run;
};

struct Measurement {
  double median_ns_per_element = 0.0;
  double p95_ns_per_element = 0.0;
  double low_ns_per_element = 0.0;
  double high_ns_per_element = 0.0;
  double throughput_gbps = 0.0;
};

struct Ratio {
  const char* operation;
  const char* shape;
  const char* policy;
  double generic_over_specialized;
};

[[noreturn]] void fail(const char* message) {
  std::fprintf(stderr, "benchmark failure: %s\n", message);
  std::exit(EXIT_FAILURE);
}

[[nodiscard]] double now_ns() {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration<double, std::nano>(now).count();
}

[[nodiscard]] double sample_once(const TimedOperation& operation,
                                 std::size_t iterations) {
  const double start = now_ns();
  for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
    operation.run();
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
  return now_ns() - start;
}

/// Deterministic finite input with a representative magnitude mix.
void fill_input(owning_buffer<float>& buffer, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  for (auto& value : buffer.span()) {
    const auto whole = static_cast<std::int32_t>(rng() % 8001U) - 4000;
    const float mixed = static_cast<float>(
        static_cast<double>(whole) / 1000.0 +
        static_cast<double>(rng() % 1000U) / 100000.0);
    switch (rng() % 16U) {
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
}

template <class T>
[[nodiscard]] tilecpp::contiguous_matrix_view<T> make_view(std::span<T> storage,
                                                           std::size_t rows,
                                                           std::size_t columns) {
  const auto view =
      tilecpp::contiguous_matrix_view<T>::create(storage, rows, columns);
  if (!view) {
    fail("contiguous_matrix_view::create failed");
  }
  return *view;
}

/// Nearest-rank percentile of a sample vector.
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

/// Warms up every operation, then samples them round-robin.
///
/// All operations in a group process the same element count and move the same
/// bytes.  Each sample runs one operation enough times to reach roughly
/// `minimum_sample_ns`; `timed_samples` rounds are taken, rotating the starting
/// operation so ordering does not systematically favour one implementation.
[[nodiscard]] std::vector<Measurement> measure_group(
    std::vector<TimedOperation>& operations, double elements,
    double bytes_per_call) {
  for (const TimedOperation& operation : operations) {
    for (int call = 0; call < warmup_calls; ++call) {
      operation.run();
      std::atomic_signal_fence(std::memory_order_seq_cst);
    }
  }

  std::vector<std::size_t> iterations(operations.size(), 1);
  for (std::size_t index = 0; index < operations.size(); ++index) {
    const double single_start = now_ns();
    operations[index].run();
    std::atomic_signal_fence(std::memory_order_seq_cst);
    const double single_ns = now_ns() - single_start;
    iterations[index] = static_cast<std::size_t>(
        std::max(1.0, std::ceil(minimum_sample_ns / std::max(single_ns, 1.0))));
  }

  std::vector<std::vector<double>> samples(operations.size());
  for (auto& operation_samples : samples) {
    operation_samples.reserve(static_cast<std::size_t>(timed_samples));
  }
  for (int round = 0; round < timed_samples; ++round) {
    for (std::size_t offset = 0; offset < operations.size(); ++offset) {
      const std::size_t index =
          (static_cast<std::size_t>(round) + offset) % operations.size();
      const double elapsed = sample_once(operations[index], iterations[index]);
      samples[index].push_back(
          elapsed / (elements * static_cast<double>(iterations[index])));
    }
  }

  std::vector<Measurement> measurements;
  measurements.reserve(operations.size());
  for (auto& operation_samples : samples) {
    std::sort(operation_samples.begin(), operation_samples.end());
    Measurement measurement;
    measurement.median_ns_per_element = percentile(operation_samples, 0.50);
    measurement.p95_ns_per_element = percentile(operation_samples, 0.95);
    measurement.low_ns_per_element = percentile(operation_samples, 0.10);
    measurement.high_ns_per_element = percentile(operation_samples, 0.90);
    measurement.throughput_gbps =
        bytes_per_call /
        (measurement.median_ns_per_element * elements);
    measurements.push_back(measurement);
  }
  return measurements;
}

void print_measurement(const char* operation, const Shape& shape,
                       const TimedOperation& timed,
                       std::string_view policy_label,
                       const Measurement& measurement) {
  const double spread_percent =
      (measurement.high_ns_per_element - measurement.low_ns_per_element) /
      measurement.median_ns_per_element * 100.0;
  std::printf("%-2s %-6s %5zux%-5zu %-18s %-13.*s %8.3f %8.3f %8.1f %8.2f\n",
              operation, shape.label, shape.rows, shape.columns,
              timed.implementation, static_cast<int>(policy_label.size()),
              policy_label.data(), measurement.median_ns_per_element,
              measurement.p95_ns_per_element, spread_percent,
              measurement.throughput_gbps);
}

template <class ScalePolicy, class ExecutionPolicy>
[[nodiscard]] auto quantize_operation(
    tilecpp::contiguous_matrix_view<const float> input,
    tilecpp::contiguous_matrix_view<std::uint8_t> output,
    std::span<float> scales) {
  return [input, output, scales]() {
    const auto result =
        tilecpp::quantize_rows<e4m3fn, ScalePolicy, ExecutionPolicy>(
            input, output, scales);
    if (!result) {
      fail("quantize_rows failed");
    }
  };
}

template <class ScalePolicy, class ExecutionPolicy>
[[nodiscard]] auto dequantize_operation(
    tilecpp::contiguous_matrix_view<const std::uint8_t> input,
    std::span<const float> scales,
    tilecpp::contiguous_matrix_view<float> output) {
  return [input, scales, output]() {
    const auto result =
        tilecpp::dequantize_rows<e4m3fn, ScalePolicy, ExecutionPolicy>(
            input, scales, output);
    if (!result) {
      fail("dequantize_rows failed");
    }
  };
}

#if defined(__aarch64__)
/// Extent passed to the specialized baseline: 0 means one segment per row.
template <class ScalePolicy>
struct specialized_extent_for;

template <>
struct specialized_extent_for<per_row_scale<e4m3fn>> {
  static constexpr std::size_t value = 0;
};

template <std::size_t Extent>
struct specialized_extent_for<per_block_scale<e4m3fn, Extent>> {
  static constexpr std::size_t value = Extent;
};

template <class ScalePolicy>
constexpr std::size_t specialized_extent =
    specialized_extent_for<ScalePolicy>::value;

/// Verifies that the benchmark-only specialized implementation produces
/// bit-identical quantized bytes, scales and dequantized floats.
template <class ScalePolicy>
void validate_specialized(const Shape& shape) {
  const std::size_t rows = shape.rows;
  const std::size_t columns = shape.columns;
  const std::size_t elements = rows * columns;
  const std::size_t blocks = ScalePolicy::block_count(columns);
  owning_buffer<float> input(elements);
  fill_input(input, input_seed);
  const auto input_view = make_view<const float>(input.span(), rows, columns);

  owning_buffer<std::uint8_t> generic_bytes(elements);
  owning_buffer<std::uint8_t> specialized_bytes(elements);
  owning_buffer<float> generic_scales(rows * blocks);
  owning_buffer<float> specialized_scales(rows * blocks);
  owning_buffer<float> generic_floats(elements);
  owning_buffer<float> specialized_floats(elements);
  const auto generic_output =
      make_view<std::uint8_t>(generic_bytes.span(), rows, columns);
  const auto generic_dequantized =
      make_view<float>(generic_floats.span(), rows, columns);

  tilecpp_bench::specialized::quantize_per_block<specialized_extent<ScalePolicy>>(
      input.span().data(), specialized_bytes.data(), specialized_scales.data(),
      rows, columns);
  const auto quantized =
      tilecpp::quantize_rows<e4m3fn, ScalePolicy,
                             tilecpp::vectorized_sequential>(
          input_view, generic_output, generic_scales.span());
  if (!quantized) {
    fail("generic quantization failed during specialized validation");
  }
  for (std::size_t index = 0; index < elements; ++index) {
    if (generic_bytes[index] != specialized_bytes[index]) {
      fail("specialized quantizer differs from generic SIMD");
    }
  }
  for (std::size_t index = 0; index < rows * blocks; ++index) {
    if (std::bit_cast<std::uint32_t>(generic_scales[index]) !=
        std::bit_cast<std::uint32_t>(specialized_scales[index])) {
      fail("specialized scale differs from generic SIMD");
    }
  }

  tilecpp_bench::specialized::dequantize_per_block<
      specialized_extent<ScalePolicy>>(
      specialized_bytes.data(), specialized_scales.data(),
      specialized_floats.data(), rows, columns);
  const auto dequantized =
      tilecpp::dequantize_rows<e4m3fn, ScalePolicy,
                               tilecpp::vectorized_sequential>(
          generic_output, generic_scales.span(), generic_dequantized);
  if (!dequantized) {
    fail("generic dequantization failed during specialized validation");
  }
  for (std::size_t index = 0; index < elements; ++index) {
    const float generic = generic_floats[index];
    const float specialized = specialized_floats[index];
    const bool both_nan = std::isnan(generic) && std::isnan(specialized);
    if (!both_nan &&
        std::bit_cast<std::uint32_t>(generic) !=
            std::bit_cast<std::uint32_t>(specialized)) {
      fail("specialized dequantizer differs from generic SIMD");
    }
  }
}
#endif  // defined(__aarch64__)

/// Benchmarks one scaling policy over every available implementation.
template <class ScalePolicy>
void benchmark_policy(const Shape& shape, std::string_view policy_label,
                      std::vector<Ratio>& ratios) {
  const std::size_t rows = shape.rows;
  const std::size_t columns = shape.columns;
  const std::size_t elements = rows * columns;
  const std::size_t blocks = ScalePolicy::block_count(columns);

  owning_buffer<float> input(elements);
  fill_input(input, input_seed);
  owning_buffer<std::uint8_t> quantized_bytes(elements);
  owning_buffer<float> scales(rows * blocks);
  owning_buffer<float> dequantized(elements);

  const auto input_view = make_view<const float>(input.span(), rows, columns);
  const auto quantized_view =
      make_view<std::uint8_t>(quantized_bytes.span(), rows, columns);
  const auto dequantized_view =
      make_view<float>(dequantized.span(), rows, columns);
  const auto quantized_input =
      make_view<const std::uint8_t>(quantized_bytes.span(), rows, columns);
  const auto element_count = static_cast<double>(elements);
  const auto quantize_bytes = element_count * 4.0 + element_count +
                              static_cast<double>(rows * blocks) * 4.0;
  const auto dequantize_bytes = element_count + element_count * 4.0 +
                                static_cast<double>(rows * blocks) * 4.0;

  std::vector<TimedOperation> quantize_operations;
  quantize_operations.push_back(
      {"scalar", quantize_operation<ScalePolicy, sequential>(
                     input_view, quantized_view, scales.span())});
  std::vector<TimedOperation> dequantize_operations;
  dequantize_operations.push_back(
      {"scalar", dequantize_operation<ScalePolicy, sequential>(
                     quantized_input, scales.span(), dequantized_view)});
  if (tilecpp::native_simd_available) {
    quantize_operations.push_back(
        {"generic-simd",
         quantize_operation<ScalePolicy, tilecpp::vectorized_sequential>(
             input_view, quantized_view, scales.span())});
    dequantize_operations.push_back(
        {"generic-simd",
         dequantize_operation<ScalePolicy, tilecpp::vectorized_sequential>(
             quantized_input, scales.span(), dequantized_view)});
  }
#if defined(__aarch64__)
  quantize_operations.push_back(
      {"specialized-simd",
       [&input, &quantized_bytes, &scales, rows, columns]() {
         tilecpp_bench::specialized::quantize_per_block<
             specialized_extent<ScalePolicy>>(
             input.span().data(), quantized_bytes.data(), scales.data(), rows,
             columns);
       }});
  dequantize_operations.push_back(
      {"specialized-simd",
       [&quantized_bytes, &scales, &dequantized, rows, columns]() {
         tilecpp_bench::specialized::dequantize_per_block<
             specialized_extent<ScalePolicy>>(
             quantized_bytes.data(), scales.data(), dequantized.data(), rows,
             columns);
       }});
#else
  (void)ratios;
#endif

  const auto quantize_measurements =
      measure_group(quantize_operations, element_count, quantize_bytes);
  for (std::size_t index = 0; index < quantize_operations.size(); ++index) {
    print_measurement("q", shape, quantize_operations[index], policy_label,
                      quantize_measurements[index]);
  }
  const auto dequantize_measurements =
      measure_group(dequantize_operations, element_count, dequantize_bytes);
  for (std::size_t index = 0; index < dequantize_operations.size(); ++index) {
    print_measurement("d", shape, dequantize_operations[index], policy_label,
                      dequantize_measurements[index]);
  }

#if defined(__aarch64__)
  if (tilecpp::native_simd_available) {
    constexpr std::size_t generic_index = 1;
    const std::size_t specialized_index = quantize_operations.size() - 1;
    ratios.push_back(
        {"quantize", shape.label, policy_label.data(),
         quantize_measurements[generic_index].median_ns_per_element /
             quantize_measurements[specialized_index].median_ns_per_element});
    ratios.push_back(
        {"dequantize", shape.label, policy_label.data(),
         dequantize_measurements[generic_index].median_ns_per_element /
             dequantize_measurements[specialized_index].median_ns_per_element});
  }
#else
  (void)policy_label;
#endif
}

/// Measures the cost of unaligned (4-byte-shifted) row pointers for the generic
/// SIMD path; the library deliberately uses unaligned loads instead of adding an
/// aligned owning buffer.
void alignment_experiment() {
#if defined(__aarch64__)
  constexpr Shape shape = {"medium", 256, 1024};
  const std::size_t rows = shape.rows;
  const std::size_t columns = shape.columns;
  const std::size_t elements = rows * columns;
  owning_buffer<float> input(elements + 4);
  fill_input(input, input_seed ^ 0x9E3779B97F4A7C15ULL);
  owning_buffer<std::uint8_t> quantized(elements);
  owning_buffer<float> scales(rows);
  const auto quantized_view =
      make_view<std::uint8_t>(quantized.span(), rows, columns);
  const auto element_count = static_cast<double>(elements);
  const auto bytes = element_count * 4.0 + element_count +
                     static_cast<double>(rows) * 4.0;

  std::printf("\nalignment effect (generic SIMD quantization, %s %zux%zu)\n",
              shape.label, rows, columns);
  static constexpr const char* labels[] = {"offset-0", "offset-1",
                                           "offset-2", "offset-3"};
  std::vector<TimedOperation> operations;
  for (std::size_t offset = 0; offset < 4; ++offset) {
    const auto input_view = make_view<const float>(
        input.span().subspan(offset, elements), rows, columns);
    operations.push_back(
        {labels[offset],
         quantize_operation<per_row_scale<e4m3fn>,
                             tilecpp::vectorized_sequential>(
             input_view, quantized_view, scales.span())});
  }
  const auto measurements = measure_group(operations, element_count, bytes);
  double aligned_ns = 0.0;
  double worst_ns = 0.0;
  for (std::size_t offset = 0; offset < operations.size(); ++offset) {
    print_measurement("q", shape, operations[offset], "per-row",
                      measurements[offset]);
    std::printf("   input float offset: %zu (%zu-byte misalignment)\n", offset,
                offset * 4);
    if (offset == 0) {
      aligned_ns = measurements[offset].median_ns_per_element;
    } else {
      worst_ns = std::max(worst_ns, measurements[offset].median_ns_per_element);
    }
  }
  std::printf("unaligned/aligned worst-case ratio: %.3f\n",
              worst_ns / aligned_ns);
#else
  std::printf("\nalignment experiment skipped: NEON backend unavailable\n");
#endif
}

}  // namespace

int main() {
  std::printf(
      "TileCpp milestone-4 kernel matrix: generic SIMD vs specialized SIMD\n");
#if defined(NDEBUG)
  std::printf("build: optimized (NDEBUG defined)\n");
#else
  std::printf(
      "build: DEBUG -- timings are not representative; use "
      "-DCMAKE_BUILD_TYPE=Release\n");
#endif
#if defined(__clang__)
  std::printf("compiler: Apple/clang %d.%d.%d\n", __clang_major__,
              __clang_minor__, __clang_patchlevel__);
#elif defined(__GNUC__)
  std::printf("compiler: gcc %d.%d.%d\n", __GNUC__, __GNUC_MINOR__,
              __GNUC_PATCHLEVEL__);
#endif
  std::printf(
      "method: %d warm-up calls, %d interleaved samples, ~%.0f ms per sample; "
      "p95 is the nearest-rank 95th percentile of the per-element samples\n\n",
      warmup_calls, timed_samples, minimum_sample_ns / 1.0e6);
  std::printf(
      "%-2s %-6s %11s %-18s %-13s %8s %8s %8s %8s\n", "op", "shape", "size",
      "implementation", "scaling", "median", "p95", "spread%", "GB/s");

  std::vector<Ratio> ratios;
  for (const Shape& shape : shapes) {
    benchmark_policy<per_row_scale<e4m3fn>>(shape, "per-row", ratios);
    benchmark_policy<per_block_scale<e4m3fn, 32>>(shape, "per-block-32",
                                                  ratios);
    benchmark_policy<per_block_scale<e4m3fn, 128>>(shape, "per-block-128",
                                                   ratios);
    benchmark_policy<per_block_scale<e4m3fn, 512>>(shape, "per-block-512",
                                                   ratios);
#if defined(__aarch64__)
    validate_specialized<per_row_scale<e4m3fn>>(shape);
    validate_specialized<per_block_scale<e4m3fn, 32>>(shape);
    validate_specialized<per_block_scale<e4m3fn, 128>>(shape);
    validate_specialized<per_block_scale<e4m3fn, 512>>(shape);
    std::printf("validation: specialized and generic SIMD outputs are "
                "bit-identical (%s, all scaling policies)\n",
                shape.label);
#endif
  }

  alignment_experiment();

  std::printf(
      "\ngeneric-SIMD / specialized-SIMD execution-time ratios "
      "(proposal target: <= %.2f)\n",
      proposal_ratio_target);
  if (ratios.empty()) {
    std::printf("  unavailable: specialized SIMD baseline requires AArch64\n");
  }
  bool all_within_target = true;
  for (const Ratio& ratio : ratios) {
    const bool within = ratio.generic_over_specialized <= proposal_ratio_target;
    all_within_target = all_within_target && within;
    std::printf("  %-10s %-6s %-13s %6.3f  %s\n", ratio.operation,
                ratio.shape, ratio.policy, ratio.generic_over_specialized,
                within ? "OK" : "MISS");
  }
  if (!ratios.empty()) {
    std::printf("target check: %s\n",
                all_within_target
                    ? "all generic/specialized cases within 1.10x"
                    : "MISSED for at least one generic/specialized case");
  }
  return 0;
}
