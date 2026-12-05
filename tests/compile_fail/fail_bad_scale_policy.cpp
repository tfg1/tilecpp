// Compile-failure test: invalid scale_policy (missing block_count/block_extent/compute).
#include "tilecpp/tilecpp.hpp"

struct bad_scale {};

int main() {
  tilecpp::owning_buffer<float> in(4);
  tilecpp::owning_buffer<std::uint8_t> out(4);
  tilecpp::owning_buffer<float> scales(2);
  auto iv = *tilecpp::contiguous_matrix_view<const float>::create(in.span(), 2, 2);
  auto ov = *tilecpp::contiguous_matrix_view<std::uint8_t>::create(out.span(), 2, 2);
  (void)tilecpp::quantize_rows<tilecpp::e4m3fn, bad_scale>(iv, ov, scales.span());
}
