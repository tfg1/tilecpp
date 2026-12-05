#pragma once

/// \file
/// Umbrella header for the TileCpp public interface.

#include "tilecpp/async.hpp"
#include "tilecpp/buffer.hpp"
#include "tilecpp/error.hpp"
#include "tilecpp/execution/backend.hpp"
#include "tilecpp/execution/neon.hpp"
#include "tilecpp/execution/scheduler.hpp"
#include "tilecpp/execution/sequential.hpp"
#include "tilecpp/fp8/e4m3.hpp"
#include "tilecpp/fp8/e4m3_neon.hpp"
#include "tilecpp/fp8/e5m2.hpp"
#include "tilecpp/matrix_view.hpp"
#include "tilecpp/quantization/fused_swiglu.hpp"
#include "tilecpp/quantization/quantize.hpp"
#include "tilecpp/quantization/scale_policy.hpp"
