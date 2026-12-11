/// TileCpp polymorphism benchmark: Static Concepts vs. Hoisted `std::variant`
/// vs. OOP `virtual` Dispatch (per-block and per-element).
///
/// Compares four C++ polymorphism mechanisms performing bit-identical
/// quantization and dequantization across both `e4m3fn` and `e5m2` on a
/// 512x4096 matrix (2.1M elements, per-block-32):
///  1. Static Concepts (compile-time template policy — TileCpp's design);
///  2. Hoisted `std::variant<e4m3fn, e5m2>` + `std::visit` (runtime choice
///     resolved once at kernel entry, zero inner-loop overhead);
///  3. OOP `virtual` per-block (virtual call once per 32-element block);
///  4. OOP `virtual` per-element (classic naive OOP `virtual encode/decode`
///     called inside the hot loop, blocking inlining & LUT hoisting).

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
#include <memory>
#include <random>
#include <span>
#include <variant>
#include <vector>

#include "tilecpp/tilecpp.hpp"

namespace {

using tilecpp::contiguous_matrix_view;
using tilecpp::e4m3fn;
using tilecpp::e5m2;
using tilecpp::owning_buffer;
using tilecpp::per_block_scale;
using tilecpp::sequential;

constexpr std::size_t kRows = 512;
constexpr std::size_t kCols = 4096;
constexpr std::size_t kExtent = 32;
constexpr int kWarmup = 3;
constexpr int kSamples = 15;

[[nodiscard]] double now_ns() {
  return std::chrono::duration<double, std::nano>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// ---------------------------------------------------------------------------
// 2. Hoisted std::variant + std::visit (runtime format, static inner loop)
// ---------------------------------------------------------------------------
using FormatVariant = std::variant<e4m3fn, e5m2>;

template <class ExecPolicy>
void quantize_variant(const FormatVariant& fmt,
                      contiguous_matrix_view<const float> in,
                      contiguous_matrix_view<std::uint8_t> out,
                      std::span<float> scales) {
  std::visit(
      [&](auto tag) {
        using Policy = decltype(tag);
        const auto res =
            tilecpp::quantize_rows<Policy, per_block_scale<Policy, kExtent>,
                                   ExecPolicy>(in, out, scales);
        if (!res) {
          std::exit(EXIT_FAILURE);
        }
      },
      fmt);
}

template <class ExecPolicy>
void dequantize_variant(const FormatVariant& fmt,
                        contiguous_matrix_view<const std::uint8_t> in,
                        std::span<const float> scales,
                        contiguous_matrix_view<float> out) {
  std::visit(
      [&](auto tag) {
        using Policy = decltype(tag);
        const auto res =
            tilecpp::dequantize_rows<Policy, per_block_scale<Policy, kExtent>,
                                     ExecPolicy>(in, scales, out);
        if (!res) {
          std::exit(EXIT_FAILURE);
        }
      },
      fmt);
}

// ---------------------------------------------------------------------------
// 3 & 4. Classic OOP virtual interface (per-block vs per-element)
// ---------------------------------------------------------------------------
struct INumericalFormat {
  virtual ~INumericalFormat() = default;
  [[nodiscard]] virtual float max_finite() const noexcept = 0;
  [[nodiscard]] virtual std::uint8_t encode_elem(float v) const noexcept = 0;
  [[nodiscard]] virtual float decode_elem(std::uint8_t c) const noexcept = 0;
  [[nodiscard]] virtual float quantize_block(
      std::span<const float> src,
      std::span<std::uint8_t> dst) const noexcept = 0;
  virtual void dequantize_block(std::span<const std::uint8_t> src,
                                std::span<float> dst,
                                float scale) const noexcept = 0;
};

template <class Policy, class Backend>
struct VirtualFormat final : INumericalFormat {
  [[nodiscard]] float max_finite() const noexcept override {
    return Policy::max_finite;
  }
  [[nodiscard]] std::uint8_t encode_elem(float v) const noexcept override {
    return Policy::encode(v);
  }
  [[nodiscard]] float decode_elem(std::uint8_t c) const noexcept override {
    return Policy::decode(c);
  }
  [[nodiscard]] float quantize_block(
      std::span<const float> src, std::span<std::uint8_t> dst) const noexcept
      override {
    const float scale =
        Backend::template segment_scale<Policy,
                                        per_block_scale<Policy, kExtent>>(src);
    Backend::template quantize_block<Policy>(src, dst, scale);
    return scale;
  }
  void dequantize_block(std::span<const std::uint8_t> src,
                        std::span<float> dst,
                        float scale) const noexcept override {
    Backend::template dequantize_block<Policy>(src, dst, scale);
  }
};

// Prevent devirtualization across the benchmark call boundary.
#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
void quantize_virtual_per_block(const INumericalFormat& fmt,
                                const float* src, std::uint8_t* dst,
                                float* scales, std::size_t total_blocks) {
  for (std::size_t b = 0; b < total_blocks; ++b) {
    scales[b] = fmt.quantize_block({src + b * kExtent, kExtent},
                                   {dst + b * kExtent, kExtent});
  }
}

#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
void dequantize_virtual_per_block(const INumericalFormat& fmt,
                                  const std::uint8_t* src, const float* scales,
                                  float* dst, std::size_t total_blocks) {
  for (std::size_t b = 0; b < total_blocks; ++b) {
    fmt.dequantize_block({src + b * kExtent, kExtent},
                         {dst + b * kExtent, kExtent}, scales[b]);
  }
}

#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
void quantize_virtual_per_elem(const INumericalFormat& fmt,
                               const float* src, std::uint8_t* dst,
                               float* scales, std::size_t total_blocks) {
  const double inv_denom = static_cast<double>(fmt.max_finite());
  for (std::size_t b = 0; b < total_blocks; ++b) {
    const float* s = src + b * kExtent;
    std::uint8_t* d = dst + b * kExtent;
    const float max_abs = tilecpp::detail::max_abs_finite({s, kExtent});
    const float sc =
        max_abs == 0.0F ? 1.0F
                        : static_cast<float>(static_cast<double>(max_abs) /
                                             inv_denom);
    scales[b] = sc;
    for (std::size_t i = 0; i < kExtent; ++i) {
      const float norm = static_cast<float>(static_cast<double>(s[i]) /
                                            static_cast<double>(sc));
      d[i] = fmt.encode_elem(norm);
    }
  }
}

#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
void dequantize_virtual_per_elem(const INumericalFormat& fmt,
                                 const std::uint8_t* src, const float* scales,
                                 float* dst, std::size_t total_blocks) {
  for (std::size_t b = 0; b < total_blocks; ++b) {
    const std::uint8_t* s = src + b * kExtent;
    float* d = dst + b * kExtent;
    const double sc = static_cast<double>(scales[b]);
    for (std::size_t i = 0; i < kExtent; ++i) {
      d[i] = static_cast<float>(static_cast<double>(fmt.decode_elem(s[i])) * sc);
    }
  }
}

struct TimedCase {
  const char* label;
  std::function<void()> fn;
};

void run_group(const char* title, const std::vector<TimedCase>& cases,
               std::size_t elements) {
  for (const auto& c : cases) {
    for (int w = 0; w < kWarmup; ++w) {
      c.fn();
      std::atomic_signal_fence(std::memory_order_seq_cst);
    }
  }
  std::vector<std::vector<double>> samples(cases.size());
  for (int r = 0; r < kSamples; ++r) {
    for (std::size_t off = 0; off < cases.size(); ++off) {
      const std::size_t idx = (static_cast<std::size_t>(r) + off) % cases.size();
      const double t0 = now_ns();
      cases[idx].fn();
      std::atomic_signal_fence(std::memory_order_seq_cst);
      const double elapsed = now_ns() - t0;
      samples[idx].push_back(elapsed / static_cast<double>(elements));
    }
  }

  std::printf("\n=== %s (512x4096, per-block-32) ===\n", title);
  std::printf("%-28s %10s %10s %10s\n", "mechanism", "median ns", "GB/s",
              "vs concepts");
  double base_ns = 0.0;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    auto& v = samples[i];
    std::sort(v.begin(), v.end());
    const double med = v[v.size() / 2];
    if (i == 0) {
      base_ns = med;
    }
    const double gbps = 5.0 / med;
    std::printf("%-28s %10.3f %10.2f %9.2fx\n", cases[i].label, med, gbps,
                med / base_ns);
  }
}

template <class Format, class ExecPolicy>
void bench_format(const char* fmt_name, const char* backend_name,
                  const owning_buffer<float>& input, FormatVariant runtime_fmt,
                  const INumericalFormat& virt_fmt) {
  constexpr std::size_t elements = kRows * kCols;
  constexpr std::size_t blocks = kCols / kExtent;
  constexpr std::size_t total_blocks = kRows * blocks;

  owning_buffer<std::uint8_t> out_concepts(elements);
  owning_buffer<std::uint8_t> out_variant(elements);
  owning_buffer<std::uint8_t> out_vblock(elements);
  owning_buffer<std::uint8_t> out_velem(elements);
  owning_buffer<float> scales(total_blocks);
  owning_buffer<float> deq_a(elements);
  owning_buffer<float> deq_b(elements);

  const auto in_v = *contiguous_matrix_view<const float>::create(
      input.span(), kRows, kCols);
  const auto out_v_c = *contiguous_matrix_view<std::uint8_t>::create(
      out_concepts.span(), kRows, kCols);
  const auto out_v_var = *contiguous_matrix_view<std::uint8_t>::create(
      out_variant.span(), kRows, kCols);
  const auto deq_v_a = *contiguous_matrix_view<float>::create(
      deq_a.span(), kRows, kCols);
  const auto deq_v_b = *contiguous_matrix_view<float>::create(
      deq_b.span(), kRows, kCols);

  // Bit-exact verification across all 4 dispatch styles
  (void)tilecpp::quantize_rows<Format, per_block_scale<Format, kExtent>,
                               ExecPolicy>(in_v, out_v_c, scales.span());
  quantize_variant<ExecPolicy>(runtime_fmt, in_v, out_v_var, scales.span());
  quantize_virtual_per_block(virt_fmt, input.data(), out_vblock.data(),
                             scales.data(), total_blocks);
  quantize_virtual_per_elem(virt_fmt, input.data(), out_velem.data(),
                            scales.data(), total_blocks);
  for (std::size_t i = 0; i < elements; ++i) {
    if (out_concepts[i] != out_variant[i] ||
        out_concepts[i] != out_vblock[i] || out_concepts[i] != out_velem[i]) {
      std::fprintf(stderr, "quantize mismatch at %zu!\n", i);
      std::exit(EXIT_FAILURE);
    }
  }

  const auto q_in = *contiguous_matrix_view<const std::uint8_t>::create(
      out_concepts.span(), kRows, kCols);
  (void)tilecpp::dequantize_rows<Format, per_block_scale<Format, kExtent>,
                                 ExecPolicy>(q_in, scales.span(), deq_v_a);
  dequantize_virtual_per_elem(virt_fmt, out_concepts.data(), scales.data(),
                              deq_b.data(), total_blocks);
  for (std::size_t i = 0; i < elements; ++i) {
    if (std::bit_cast<std::uint32_t>(deq_a[i]) !=
        std::bit_cast<std::uint32_t>(deq_b[i])) {
      std::fprintf(stderr, "dequantize mismatch at %zu!\n", i);
      std::exit(EXIT_FAILURE);
    }
  }

  char title_q[128];
  std::snprintf(title_q, sizeof(title_q), "%s (%s) — Quantize", fmt_name,
                backend_name);
  run_group(
      title_q,
      {
          {"1. Static Concepts",
           [&]() {
             (void)tilecpp::quantize_rows<Format,
                                          per_block_scale<Format, kExtent>,
                                          ExecPolicy>(in_v, out_v_c,
                                                      scales.span());
           }},
          {"2. Hoisted std::variant",
           [&]() {
             quantize_variant<ExecPolicy>(runtime_fmt, in_v, out_v_var,
                                          scales.span());
           }},
          {"3. OOP virtual (per-block)",
           [&]() {
             quantize_virtual_per_block(virt_fmt, input.data(),
                                        out_vblock.data(), scales.data(),
                                        total_blocks);
           }},
          {"4. OOP virtual (per-elem)",
           [&]() {
             quantize_virtual_per_elem(virt_fmt, input.data(), out_velem.data(),
                                       scales.data(), total_blocks);
           }},
      },
      elements);

  char title_d[128];
  std::snprintf(title_d, sizeof(title_d), "%s (%s) — Dequantize", fmt_name,
                backend_name);
  run_group(
      title_d,
      {
          {"1. Static Concepts",
           [&]() {
             (void)tilecpp::dequantize_rows<Format,
                                            per_block_scale<Format, kExtent>,
                                            ExecPolicy>(q_in, scales.span(),
                                                        deq_v_a);
           }},
          {"2. Hoisted std::variant",
           [&]() {
             dequantize_variant<ExecPolicy>(runtime_fmt, q_in, scales.span(),
                                            deq_v_b);
           }},
          {"3. OOP virtual (per-block)",
           [&]() {
             dequantize_virtual_per_block(virt_fmt, out_concepts.data(),
                                          scales.data(), deq_a.data(),
                                          total_blocks);
           }},
          {"4. OOP virtual (per-elem)",
           [&]() {
             dequantize_virtual_per_elem(virt_fmt, out_concepts.data(),
                                         scales.data(), deq_b.data(),
                                         total_blocks);
           }},
      },
      elements);
}

}  // namespace

int main() {
  std::mt19937_64 rng(20261205ULL);
  owning_buffer<float> input(kRows * kCols);
  for (float& v : input.span()) {
    v = static_cast<float>(static_cast<int>(rng() % 8001U) - 4000) / 1000.0F;
  }

  using neon_exec = tilecpp::vectorized_sequential;
  using neon_back = typename neon_exec::backend;

  std::unique_ptr<INumericalFormat> v_e4m3_neon =
      std::make_unique<VirtualFormat<e4m3fn, neon_back>>();
  std::unique_ptr<INumericalFormat> v_e4m3_scalar =
      std::make_unique<VirtualFormat<e4m3fn, tilecpp::scalar_backend>>();
  std::unique_ptr<INumericalFormat> v_e5m2_scalar =
      std::make_unique<VirtualFormat<e5m2, tilecpp::scalar_backend>>();

  std::printf("TileCpp Polymorphism Benchmark: Static Concepts vs "
              "std::variant vs OOP virtual\n");
  bench_format<e4m3fn, neon_exec>("E4M3FN", "NEON", input, FormatVariant{e4m3fn{}},
                                  *v_e4m3_neon);
  bench_format<e4m3fn, sequential>("E4M3FN", "Scalar+consteval LUT", input,
                                   FormatVariant{e4m3fn{}}, *v_e4m3_scalar);
  bench_format<e5m2, sequential>("E5M2", "Scalar+consteval LUT", input,
                                 FormatVariant{e5m2{}}, *v_e5m2_scalar);
  return 0;
}
