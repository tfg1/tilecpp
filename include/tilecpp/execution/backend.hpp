#pragma once

/// \file
/// Conversion backends: the arithmetic applied to one contiguous segment.
///
/// The kernels own validation, row/block tiling and scale storage; they hand
/// each logical segment to the execution policy's `backend` type, which maps
/// the segment's values to encoded bytes (quantization) or back
/// (dequantization).  The scalar backend below is the reference implementation
/// and is used by every portable build; `sequential_neon` installs a NEON
/// backend on AArch64 (see `tilecpp/execution/neon.hpp`).
///
/// Backend contract (`conversion_backend` concept):
///  - `segment_scale<NumericalPolicy, ScalePolicy>(values)` returns the scale
///    for one segment.  It must return exactly `ScalePolicy::compute(values)`
///    for the built-in numerical rules; a backend may vectorize the built-in
///    max-abs reduction.  Custom scale policies always use their own `compute`.
///  - `quantize_block<NumericalPolicy>(source, destination, scale)` writes
///    `encode(float32(float64(source[i]) / float64(scale)))` for every `i`.
///  - `dequantize_block<NumericalPolicy>(source, destination, scale)` writes
///    `float32(float64(decode(source[i])) * float64(scale))` for every `i`.
///
/// The source and destination spans of a block have the same length.  A
/// backend must produce bit-identical results to `scalar_backend`: the scalar
/// rounding rules are part of the library's documented numerical behavior, not
/// an implementation detail a faster backend may relax.

#include <concepts>
#include <cstddef>
#include <span>
#include <string_view>
#include <type_traits>

namespace tilecpp {

/// Compile-time contract implemented by conversion backends.
template <class Backend, class NumericalPolicy, class ScalePolicy>
concept conversion_backend = requires(
    std::span<const float> values, std::span<float> mutable_values,
    std::span<typename NumericalPolicy::storage_type> mutable_encoded,
    std::span<const typename NumericalPolicy::storage_type> encoded,
    float scale) {
  {
    Backend::template segment_scale<NumericalPolicy, ScalePolicy>(values)
  } -> std::convertible_to<float>;
  Backend::template quantize_block<NumericalPolicy>(values, mutable_encoded,
                                                    scale);
  Backend::template dequantize_block<NumericalPolicy>(encoded, mutable_values,
                                                      scale);
};

/// Reference conversion backend: straightforward scalar loops.
///
/// Every conversion uses a double-precision intermediate and a single explicit
/// float rounding point, mirroring the Python reference model.  This backend is
/// always available and is not gated by any architecture macro.
struct scalar_backend {
  static constexpr std::string_view name = "scalar";

  /// Delegates to the scale policy: no vectorization, exact reference rule.
  template <class NumericalPolicy, class ScalePolicy,
            std::size_t Extent = std::dynamic_extent>
  [[nodiscard]] static float segment_scale(
      std::type_identity_t<std::span<const float, Extent>> values) {
    return ScalePolicy::compute(values);
  }

  template <class NumericalPolicy, std::size_t Extent = std::dynamic_extent>
  static void quantize_block(
      std::type_identity_t<std::span<const float, Extent>> source,
      std::type_identity_t<
          std::span<typename NumericalPolicy::storage_type, Extent>>
          destination,
      float scale) {
    for (std::size_t index = 0; index < source.size(); ++index) {
      // Double division mirrors the Python reference; the cast to float makes
      // the single-precision rounding point explicit before E4M3 rounding.
      const float normalized = static_cast<float>(
          static_cast<double>(source[index]) / static_cast<double>(scale));
      destination[index] = NumericalPolicy::encode(normalized);
    }
  }

  template <class NumericalPolicy, std::size_t Extent = std::dynamic_extent>
  static void dequantize_block(
      std::type_identity_t<
          std::span<const typename NumericalPolicy::storage_type, Extent>>
          source,
      std::type_identity_t<std::span<float, Extent>> destination, float scale) {
    for (std::size_t index = 0; index < source.size(); ++index) {
      const float decoded = NumericalPolicy::decode(source[index]);
      destination[index] = static_cast<float>(
          static_cast<double>(decoded) * static_cast<double>(scale));
    }
  }
};

}  // namespace tilecpp
