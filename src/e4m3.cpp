#include "tilecpp/fp8/e4m3.hpp"

// `e4m3fn::encode`, `e4m3fn::decode`, and the `consteval` 256-entry decode
// table are header-inline `constexpr` in `tilecpp/fp8/e4m3.hpp`.
// Keep this translation unit to anchor compile-time sanity assertions in the
// compiled library target.

namespace tilecpp {

static_assert(e4m3fn::decode(0x00) == 0.0F);
static_assert(std::bit_cast<std::uint32_t>(e4m3fn::decode(0x80)) == 0x80000000U);
static_assert(e4m3fn::decode(0x01) == 0.001953125F);
static_assert(e4m3fn::decode(0x08) == 0.015625F);
static_assert(e4m3fn::decode(0x38) == 1.0F);
static_assert(e4m3fn::decode(0x7E) == 448.0F);
static_assert(e4m3fn::decode(0xFE) == -448.0F);

static_assert(e4m3fn::encode(0.0F) == 0x00U);
static_assert(e4m3fn::encode(-0.0F) == 0x80U);
static_assert(e4m3fn::encode(1.0F) == 0x38U);
static_assert(e4m3fn::encode(1.0625F) == 0x38U);  // tie to even (1.0 vs 1.125)
static_assert(e4m3fn::encode(1.1875F) == 0x3AU);  // tie to even (1.125 vs 1.25)
static_assert(e4m3fn::encode(448.0F) == 0x7EU);
static_assert(e4m3fn::encode(1000.0F) == 0x7EU);  // saturates to +448
static_assert(e4m3fn::encode(-1000.0F) == 0xFEU); // saturates to -448
static_assert(e4m3fn::encode(std::numeric_limits<float>::infinity()) ==
              e4m3fn::canonical_nan);
static_assert(e4m3fn::encode(std::numeric_limits<float>::quiet_NaN()) ==
              e4m3fn::canonical_nan);

}  // namespace tilecpp
