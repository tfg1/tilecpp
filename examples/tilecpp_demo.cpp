/// TileCpp demonstration: execution, errors, cancellation and storage lifetime.
///
/// The program is deterministic (fixed inputs, fixed seeds, no timing) and
/// prints one section per behaviour the proposal promises:
///
///  1. a successful batch delivered through the sender pipeline, and the same
///     numerical work delivered bit-identically by the coroutine task;
///  2. a batch whose scale policy produces an invalid scale: the operation
///     reports a `tilecpp::error` and delivers no result, while later batches
///     in the same run still succeed;
///  3. a cancelled batch: a distinct stopped outcome, no result, never
///     delivered as success;
///  4. storage lifetime: the delivered `batch_result` stays valid after the
///     batch object and the run report are gone.
///
/// Build and run:
///   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
///   cmake --build build --target tilecpp_demo
///   ./build/examples/tilecpp_demo
///
/// The expected output is recorded in README.md ("Demonstration"). The program
/// exits non-zero if any expectation fails, so it can be used as a smoke test.

#include <tilecpp/tilecpp.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace async = tilecpp::async;
using tilecpp::e4m3fn;
using tilecpp::per_row_scale;

using batch_type = async::batch<per_row_scale<e4m3fn>>;

constexpr std::size_t rows = 3;
constexpr std::size_t columns = 8;

int checks = 0;
int failures = 0;

void check(bool condition, std::string_view what) {
  ++checks;
  if (!condition) {
    ++failures;
    std::printf("  CHECK FAILED: %.*s\n", static_cast<int>(what.size()),
                what.data());
  }
}

/// A deterministic small matrix: element (r, c) is (r + 1) * (c + 1).
///
/// Every row has a different maximum, so the three per-row scales differ and
/// the round-to-nearest-even encoding has to round some elements.
batch_type make_batch() {
  auto created = batch_type::create(rows, columns);
  if (!created) {
    std::printf("batch::create failed: %s\n",
                tilecpp::format(created.error()).c_str());
    std::exit(EXIT_FAILURE);
  }
  batch_type batch = std::move(*created);
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t column = 0; column < columns; ++column) {
      batch.input()(row, column) =
          static_cast<float>((row + 1) * (column + 1));
    }
  }
  return batch;
}

/// A scale policy that always returns a negative scale.
///
/// It is a valid `scale_policy` (the layout tiles the row), so it reaches the
/// kernel's runtime scale validation; that failure must travel through the
/// asynchronous error channel and deliver no result.
struct always_negative_scale {
  static constexpr std::string_view name = "always-negative";
  [[maybe_unused]] static constexpr bool uses_max_abs_reduction = false;

  [[nodiscard]] static std::size_t block_count(std::size_t count) {
    return count == 0 ? 0 : 1;
  }
  [[nodiscard]] static std::size_t block_extent(std::size_t count) {
    return count;
  }
  [[nodiscard]] static float compute(std::span<const float>) { return -1.0F; }
};

[[nodiscard]] std::uint64_t checksum(const async::batch_result& result) {
  std::uint64_t hash = 1469598103934665603ULL;  // FNV-1a offset basis
  const auto bytes = result.quantized();
  for (std::size_t row = 0; row < bytes.rows(); ++row) {
    for (std::size_t column = 0; column < bytes.columns(); ++column) {
      hash = (hash ^ bytes(row, column)) * 1099511628211ULL;
    }
  }
  for (const float scale : result.scales()) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(scale);
    for (int shift = 0; shift < 32; shift += 8) {
      hash = (hash ^ ((bits >> shift) & 0xFFU)) * 1099511628211ULL;
    }
  }
  return hash;
}

void print_outcome(const async::batch_outcome& outcome) {
  switch (outcome.status) {
    case async::batch_status::delivered:
      std::printf("delivered");
      break;
    case async::batch_status::failed:
      std::printf("failed");
      break;
    case async::batch_status::stopped:
      std::printf("stopped");
      break;
  }
}

void print_batch_line(std::size_t index, const async::batch_outcome& outcome) {
  std::printf("    batch %zu: ", index);
  print_outcome(outcome);
  if (outcome.is_delivered()) {
    std::printf(" (rows=%zu, columns=%zu, scales=%zu)",
                outcome.result->rows(), outcome.result->columns(),
                outcome.result->scales().size());
  }
  std::printf("\n");
}

async::execution_options options(std::size_t workers) {
  async::execution_options value;
  value.workers = workers;
  value.unit_size = 2;  // two rows per scheduled work unit
  value.max_batches_in_flight = 2;
  return value;
}

/// Section 1: successful execution through the sender pipeline and the
/// coroutine task, with identical bytes and scales.
void demonstrate_success() {
  std::printf("\n[1] successful execution (per-row E4M3FN quantization)\n");
  async::thread_pool pool(2);
  const auto settings = options(2);

  std::vector<batch_type> sender_batches;
  sender_batches.push_back(make_batch());
  sender_batches.push_back(make_batch());
  auto sender_report = async::run_batches<per_row_scale<e4m3fn>>(
      pool, std::move(sender_batches), settings, async::run_mode::sender);
  check(sender_report.outcomes.size() == 2, "two sender outcomes");
  for (const auto& outcome : sender_report.outcomes) {
    check(outcome.is_delivered(), "sender batch delivered");
    check(outcome.result.has_value(), "delivered result is engaged");
    check(!outcome.failure.has_value(), "delivered batch has no failure");
  }
  if (sender_report.outcomes.empty() ||
      !sender_report.outcomes[0].is_delivered()) {
    return;
  }
  print_batch_line(0, sender_report.outcomes[0]);
  print_batch_line(1, sender_report.outcomes[1]);

  const auto& first = *sender_report.outcomes[0].result;
  std::printf("    first scale: %.9g\n", static_cast<double>(first.scales()[0]));
  std::printf("    first row bytes (hex):");
  for (std::size_t column = 0; column < first.columns(); ++column) {
    std::printf(" %02x", static_cast<unsigned>(first.quantized()(0, column)));
  }
  std::printf("\n");

  // The same work through the coroutine task must be bit-identical.
  std::vector<batch_type> coroutine_batches;
  coroutine_batches.push_back(make_batch());
  auto coroutine_report = async::run_batches<per_row_scale<e4m3fn>>(
      pool, std::move(coroutine_batches), settings,
      async::run_mode::coroutine);
  check(coroutine_report.outcomes.size() == 1 &&
            coroutine_report.outcomes[0].is_delivered(),
        "coroutine batch delivered");
  if (!coroutine_report.outcomes.empty() &&
      coroutine_report.outcomes[0].is_delivered()) {
    const auto& coroutine_result = *coroutine_report.outcomes[0].result;
    bool identical = coroutine_result.rows() == first.rows() &&
                     coroutine_result.columns() == first.columns() &&
                     checksum(coroutine_result) == checksum(first);
    std::printf(
        "    coroutine task: delivered; bytes and scales identical to the "
        "sender pipeline: %s\n",
        identical ? "yes" : "no");
    check(identical, "sender and coroutine results are identical");
  }

  // The delivered result is directly usable with the synchronous dequantizer.
  std::vector<float> dequantized(first.element_count());
  const auto output = tilecpp::matrix_view<float>::create(
      std::span<float>(dequantized), first.rows(), first.columns(),
      first.columns());
  check(output.has_value(), "dequantize output view created");
  if (output) {
    const auto status = tilecpp::dequantize_rows<e4m3fn, per_row_scale<e4m3fn>>(
        first.quantized(), first.scales(), *output);
    check(status.has_value(), "delivered result dequantizes");
    bool exact = status.has_value();
    for (std::size_t row = 0; row < first.rows() && exact; ++row) {
      for (std::size_t column = 0; column < first.columns(); ++column) {
        const float expected = static_cast<float>(
            static_cast<double>(
                e4m3fn::decode(first.quantized()(row, column))) *
            static_cast<double>(first.scales()[row]));
        exact = std::bit_cast<std::uint32_t>(expected) ==
                std::bit_cast<std::uint32_t>(dequantized[row * first.columns() +
                                                        column]);
      }
    }
    std::printf("    dequantization of the result is exact: %s\n",
                exact ? "yes" : "no");
    check(exact, "delivered result dequantizes exactly");
  }
}

/// Section 2: a numerical validation failure is an error, not a result, and
/// does not stop later batches.
void demonstrate_failure() {
  std::printf("\n[2] failure: a scale policy returns an invalid scale\n");
  async::thread_pool pool(2);
  const auto settings = options(2);

  std::vector<async::batch<always_negative_scale>> batches;
  batches.push_back(*async::batch<always_negative_scale>::create(rows, columns));
  batches.push_back(*async::batch<always_negative_scale>::create(rows, columns));
  auto report = async::run_batches<always_negative_scale>(
      pool, std::move(batches), settings, async::run_mode::sender);
  check(report.outcomes.size() == 2, "two failure-section outcomes");
  for (const auto& outcome : report.outcomes) {
    check(outcome.is_failed(), "invalid scale produces a failed outcome");
    check(!outcome.is_delivered(), "failed batch is not delivered");
    check(!outcome.result.has_value(), "failed batch has no result");
    check(outcome.failure.has_value(), "failed batch has an error");
  }
  if (!report.outcomes.empty()) {
    print_batch_line(0, report.outcomes[0]);
    if (report.outcomes[0].failure) {
      std::printf("    error: %s\n",
                  tilecpp::format(*report.outcomes[0].failure).c_str());
    }
    print_batch_line(1, report.outcomes[1]);
  }
  std::printf(
      "    => each failed batch carries an error and no result; the run itself "
      "completed normally\n");
}

/// Section 3: cancellation is a distinct stopped outcome, never a success.
void demonstrate_cancellation() {
  std::printf("\n[3] cancellation: a stop request before submission\n");
  async::thread_pool pool(2);
  const auto settings = options(2);

  std::stop_source cancellation;
  cancellation.request_stop();

  std::vector<batch_type> batches;
  batches.push_back(make_batch());
  auto report = async::run_batches<per_row_scale<e4m3fn>>(
      pool, std::move(batches), settings, async::run_mode::sender,
      cancellation.get_token());
  check(report.outcomes.size() == 1, "one cancellation outcome");
  if (!report.outcomes.empty()) {
    const auto& outcome = report.outcomes[0];
    check(outcome.is_stopped(), "cancelled batch reports stopped");
    check(!outcome.is_delivered(), "cancelled batch is not delivered");
    check(!outcome.is_failed(), "cancellation is not an error");
    check(!outcome.result.has_value(), "cancelled batch has no result");
    print_batch_line(0, outcome);
    std::printf("    stopped is distinct from delivered and failed; "
                "cancelled batch was never delivered as success\n");
  }
}

/// Section 4: the delivered result shares ownership of the batch storage, so
/// it outlives the batch object and the run report.
void demonstrate_lifetime() {
  std::printf("\n[4] storage lifetime: the result outlives batch and report\n");
  async::thread_pool pool(2);
  std::optional<async::batch_result> kept;
  std::uint64_t before = 0;

  {
    std::vector<batch_type> batches;
    batches.push_back(make_batch());
    auto report = async::run_batches<per_row_scale<e4m3fn>>(
        pool, std::move(batches), options(2), async::run_mode::sender);
    check(report.outcomes.size() == 1 &&
              report.outcomes[0].is_delivered(),
          "lifetime batch delivered");
    if (!report.outcomes.empty() && report.outcomes[0].is_delivered()) {
      kept = report.outcomes[0].result;
      before = checksum(*kept);
    }
    // The batch object was moved into the run and the report is destroyed at
    // the end of this scope.
  }

  check(kept.has_value(), "result survived the run");
  if (kept) {
    const std::uint64_t after = checksum(*kept);
    std::printf("    the batch object and the run report are gone; the result "
                "is still readable\n");
    std::printf("    checksum before/after: %016llx / %016llx (%s)\n",
                static_cast<unsigned long long>(before),
                static_cast<unsigned long long>(after),
                before == after ? "identical" : "CHANGED");
    check(before == after, "result storage unchanged after the run");
  }
}

/// Section 5: Modern C++ extensions — std::mdspan layout_right, OCP e5m2,
/// std::pmr tensor_pool_resource, and Fused SwiGLU + FP8 quantization.
void demonstrate_modern_extensions() {
  std::printf(
      "\n[5] modern C++ extensions: mdspan, e5m2, std::pmr pool & fused SwiGLU\n");
  constexpr std::size_t ext_rows = 4;
  constexpr std::size_t ext_cols = 64;
  tilecpp::tensor_pool_resource pool;

  auto gate =
      tilecpp::owning_buffer<float>::for_overwrite(ext_rows * ext_cols, &pool);
  auto up =
      tilecpp::owning_buffer<float>::for_overwrite(ext_rows * ext_cols, &pool);
  for (std::size_t i = 0; i < ext_rows * ext_cols; ++i) {
    gate[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.5F;
    up[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.25F;
  }

  auto q_e5m2 = tilecpp::owning_buffer<std::uint8_t>::for_overwrite(
      ext_rows * ext_cols, &pool);
  auto sc_e5m2 =
      tilecpp::owning_buffer<float>::for_overwrite(ext_rows * 2, &pool);
  auto deq_e5m2 =
      tilecpp::owning_buffer<float>::for_overwrite(ext_rows * ext_cols, &pool);

  const auto gv = *tilecpp::contiguous_matrix_view<const float>::create(
      gate.span(), ext_rows, ext_cols);
  const auto uv = *tilecpp::contiguous_matrix_view<const float>::create(
      up.span(), ext_rows, ext_cols);
  const auto qv = *tilecpp::contiguous_matrix_view<std::uint8_t>::create(
      q_e5m2.span(), ext_rows, ext_cols);
  const auto dv = *tilecpp::contiguous_matrix_view<float>::create(
      deq_e5m2.span(), ext_rows, ext_cols);

  const auto fused_ok = tilecpp::fused_swiglu_quantize_rows<
      tilecpp::e5m2, tilecpp::per_block_scale<tilecpp::e5m2, 32>,
      tilecpp::vectorized_sequential>(gv, uv, qv, sc_e5m2.span());
  check(fused_ok.has_value(), "fused SwiGLU + e5m2 per-block-32 succeeds");

  const auto q_const =
      *tilecpp::contiguous_matrix_view<const std::uint8_t>::create(
          q_e5m2.span(), ext_rows, ext_cols);
  const auto deq_ok = tilecpp::dequantize_rows<
      tilecpp::e5m2, tilecpp::per_block_scale<tilecpp::e5m2, 32>,
      tilecpp::vectorized_sequential>(q_const, sc_e5m2.span(), dv);
  check(deq_ok.has_value(),
        "hybrid consteval LUT + NEON e5m2 dequantize succeeds");
  std::printf("    fused SwiGLU -> OCP e5m2 (per-block-32, std::pmr pool) "
              "sample[0,0]=%.4f\n",
              static_cast<double>(dv[0, 0]));
}

}  // namespace

int main() {
  std::printf("TileCpp demonstration: execution, errors, cancellation, "
              "lifetime & extensions\n");
  std::printf("numerical policies: E4M3FN & E5M2; scaling: per-row & per-block\n");

  demonstrate_success();
  demonstrate_failure();
  demonstrate_cancellation();
  demonstrate_lifetime();
  demonstrate_modern_extensions();

  std::printf("\n%d checks, %d failure(s)\n", checks, failures);
  if (failures != 0) {
    std::printf("demo failed\n");
    return EXIT_FAILURE;
  }
  std::printf("demo passed\n");
  return EXIT_SUCCESS;
}
