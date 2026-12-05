#pragma once

/// \file
/// NEON execution policy and conversion backend.
///
/// SIMD selection uses the existing execution-policy axis: the kernel is
/// parameterized on an execution policy that names a `backend` type, and
/// `sequential_neon` names the NEON backend while `sequential` keeps the scalar
/// reference backend.  No kernel code changes between the two configurations.
///
/// The NEON backend is available only when `__aarch64__` is defined.  Portable
/// code can use `vectorized_sequential`, which aliases `sequential_neon` on
/// AArch64 and falls back to `sequential` elsewhere; `native_simd_available`
/// exposes the same fact as a constant.

#include "tilecpp/execution/sequential.hpp"

#if defined(__aarch64__)

#include <concepts>
#include <span>
#include <string_view>
#include <type_traits>

#include "tilecpp/execution/backend.hpp"
#include "tilecpp/fp8/e4m3.hpp"
#include "tilecpp/fp8/e4m3_neon.hpp"
#include "tilecpp/quantization/scale_policy.hpp"

namespace tilecpp {

/// Concept satisfied by any 8-bit numerical policy exposing a compile-time
/// 256-entry `float` decode lookup table (e.g. `e4m3fn` and `e5m2`).
template <class Policy>
concept lookup_decodable_policy =
    std::same_as<typename Policy::storage_type, std::uint8_t> && requires {
      { Policy::decode_table } -> std::convertible_to<std::span<const float, 256>>;
    };

/// NEON conversion backend for FP8 policies.
///
/// Quantization is vectorized for `e4m3fn` (other numerical policies fall back
/// to `scalar_backend`).  Dequantization automatically uses the hybrid
/// `consteval` LUT + NEON `vmulq_f32` kernel for any policy satisfying
/// `lookup_decodable_policy` (both `e4m3fn` and `e5m2`!).  Scale reductions
/// for built-in max-abs policies are vectorized bit-identically.
struct neon_backend {
  static constexpr std::string_view name = "neon";

  template <class NumericalPolicy, class ScalePolicy,
            std::size_t Extent = std::dynamic_extent>
  [[nodiscard]] static float segment_scale(
      std::type_identity_t<std::span<const float, Extent>> values) {
    if constexpr (max_abs_scale_policy<ScalePolicy>) {
      return detail::scale_from_max_abs<NumericalPolicy>(
          detail::neon::max_abs_finite<Extent>(values));
    } else {
      return ScalePolicy::compute(values);
    }
  }

  template <class NumericalPolicy, std::size_t Extent = std::dynamic_extent>
  static void quantize_block(
      std::type_identity_t<std::span<const float, Extent>> source,
      std::type_identity_t<
          std::span<typename NumericalPolicy::storage_type, Extent>>
          destination,
      float scale) {
    if constexpr (std::same_as<NumericalPolicy, e4m3fn>) {
      detail::neon::quantize_e4m3_block<Extent>(source, destination, scale);
    } else {
      scalar_backend::template quantize_block<NumericalPolicy, Extent>(
          source, destination, scale);
    }
  }

  template <class NumericalPolicy, std::size_t Extent = std::dynamic_extent>
  static void dequantize_block(
      std::type_identity_t<
          std::span<const typename NumericalPolicy::storage_type, Extent>>
          source,
      std::type_identity_t<std::span<float, Extent>> destination, float scale) {
    if constexpr (lookup_decodable_policy<NumericalPolicy>) {
      detail::neon::dequantize_lut_neon_block<NumericalPolicy, Extent>(
          source, destination, scale);
    } else {
      scalar_backend::template dequantize_block<NumericalPolicy, Extent>(
          source, destination, scale);
    }
  }
};

/// Sequential row dispatch with the NEON conversion backend.
using sequential_neon = sequential_execution<neon_backend>;

/// `sequential_neon` on AArch64, scalar `sequential` elsewhere.
using vectorized_sequential = sequential_neon;

/// True when `vectorized_sequential` really uses NEON.
inline constexpr bool native_simd_available = true;

}  // namespace tilecpp

#else

namespace tilecpp {

/// Scalar fallback where the NEON backend is not compiled in.
using vectorized_sequential = sequential;

/// False when `vectorized_sequential` falls back to the scalar backend.
inline constexpr bool native_simd_available = false;

}  // namespace tilecpp

#endif  // defined(__aarch64__)
