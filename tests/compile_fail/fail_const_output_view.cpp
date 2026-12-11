// Compile-failure test: const output view must be rejected at compile time.
#include "tilecpp/tilecpp.hpp"

int main() {
  tilecpp::owning_buffer<float> in(4);
  tilecpp::owning_buffer<std::uint8_t> out(4);
  tilecpp::owning_buffer<float> scales(2);
  auto iv = *tilecpp::contiguous_matrix_view<const float>::create(in.span(), 2, 2);
  auto const_ov =
      *tilecpp::contiguous_matrix_view<const std::uint8_t>::create(out.span(), 2, 2);
  (void)tilecpp::quantize_rows<tilecpp::e4m3fn>(iv, const_ov, scales.span());
}
